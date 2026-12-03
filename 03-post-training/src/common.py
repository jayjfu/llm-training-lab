import argparse
from contextlib import contextmanager
import json
from pathlib import Path

import torch
import yaml
from transformers import AutoModelForImageTextToText

ROOT = Path(__file__).resolve().parents[2]
CKPTS_DIR = ROOT / "03-post-training/ckpts"
DATA_DIR = ROOT / "03-post-training/data"


def merge(base, override):
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def read_yaml(path):
    config = yaml.safe_load(path.read_text())
    parent = config.pop("defaults", None)
    return merge(read_yaml(path.parent / parent), config) if parent else config


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--configs", nargs="+", required=True)
    parser.add_argument("--resume", action="store_true", help="resume from the latest checkpoint-* of each run")
    parser.add_argument("--max_steps", type=int, default=None, help="override train.max_steps (to extend a keep_checkpoint run)")
    args = parser.parse_args()
    configs, config_paths = [], []
    for config_path in map(Path, args.configs):
        if config_path.name.startswith("_"):
            continue
        config = read_yaml(config_path)
        config.setdefault("run_name", config_path.stem)
        if args.max_steps is not None:
            config["train"]["max_steps"] = args.max_steps
        if config["model"].startswith("ckpts/"):
            model_path = CKPTS_DIR.parent / config["model"]
            if not model_path.exists():
                raise SystemExit(f"{model_path} not found; train that run first")
            config["model"] = str(model_path)
        configs.append(config)
        config_paths.append(str(config_path))
    args.configs = configs
    args.config_paths = config_paths
    return args


def make_run_dir(config):
    run_dir = CKPTS_DIR / config["run_name"]
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "run.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    return run_dir


def pairs_path(config):
    return DATA_DIR / f"{config['pairs']['name']}.jsonl"


def load_model(name, dtype=torch.float32):
    return AutoModelForImageTextToText.from_pretrained(name, dtype=dtype)


def is_peft(model):
    return hasattr(model, "peft_config") and hasattr(model, "merge_adapter")


class MergedLoraWeights:
    """Merged LoRA weights computed one layer at a time, without changing the model. For base weights below float32:
    merging in place and unmerging again would round the base weights a little at every sync."""

    def __init__(self, model):
        self.base = model.get_base_model()
        self.adapter = model.active_adapter
        self.lora_layers = {name: module for name, module in self.base.named_modules()
                            if hasattr(module, "get_delta_weight") and self.adapter in getattr(module, "lora_A", {})}

    def items(self):
        for name, value in self.base.state_dict().items():
            if ".lora_" in name:
                continue
            layer = self.lora_layers.get(name[:-len(".base_layer.weight")]) if name.endswith(".base_layer.weight") else None
            if layer is not None:
                value = (value.float() + layer.get_delta_weight(self.adapter).float()).to(value.dtype)
            yield name.replace(".base_layer", ""), value


@contextmanager
def plain_weights(model):
    """The model's weights under the original architecture's names. A LoRA model is merged for the duration (and
    unmerged afterwards), so vLLM and saved checkpoints always see ordinary full weights."""
    if not is_peft(model):
        yield model.state_dict()
        return
    if next(model.get_base_model().parameters()).dtype != torch.float32:
        yield MergedLoraWeights(model)
        return
    model.merge_adapter()
    try:
        yield {name.replace(".base_layer", ""): value for name, value in model.get_base_model().state_dict().items()
               if ".lora_" not in name}
    finally:
        model.unmerge_adapter()


def save_snapshot(model, processor, directory):
    """bf16 copy of the current (merged) weights, loadable by vLLM and from_pretrained; the training weights are untouched."""
    with plain_weights(model) as weights:
        inner = model.get_base_model() if is_peft(model) else model
        state_dict, seen = {}, set()
        lazy = isinstance(weights, MergedLoraWeights)
        own_names = set(inner.state_dict()) if lazy else ()  # weights yielded as the model's own storage, not as merged copies
        for name, value in weights.items():
            if value.data_ptr() in seen:  # tied weights (lm_head = embed_tokens) are saved once, as save_pretrained does
                continue
            # lazily merged copies are moved to the CPU, or they would fill the GPU. They are not tracked as seen:
            # a freed copy's address is reused by the next one, which would then be dropped as a tied weight
            state_dict[name] = value.to(torch.bfloat16).cpu() if lazy else value.to(torch.bfloat16)
            if not lazy or name in own_names:
                seen.add(value.data_ptr())
        inner.save_pretrained(directory, state_dict=state_dict)
    processor.save_pretrained(directory)


def save_final(model, processor, run_dir):
    final_dir = run_dir / "final"
    if is_peft(model):
        model = model.merge_and_unload()
    model.to(torch.bfloat16).save_pretrained(final_dir)
    processor.save_pretrained(final_dir)


def save_checkpoint(run_dir, model, optimizer, scheduler, step, name="checkpoint.pt"):
    """Full training state. name: checkpoint.pt (the resumable one, overwritten) or a kept file such as
    trunk_checkpoints/step-<N>.pt, from which branch runs start."""
    state = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "step": step,
        "rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    path = run_dir / name
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(path.name + ".tmp")
    torch.save(state, temporary_path)
    temporary_path.replace(path)


def load_branch_start(path, model, optimizer):
    """Weights, optimizer state and RNG of another run's kept checkpoint, without its schedule. Returns its step."""
    state = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["rng"])
    if state["cuda_rng"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda_rng"])
    return state["step"]


def last_logged_step(run_dir):
    """The last step in a run's metrics.jsonl, or 0."""
    path = run_dir / "metrics.jsonl"
    lines = path.read_text().splitlines() if path.exists() else []
    return json.loads(lines[-1])["step"] if lines else 0


def load_checkpoint(run_dir, model, optimizer, scheduler):
    state = torch.load(run_dir / "checkpoint.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    torch.set_rng_state(state["rng"])
    if state["cuda_rng"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda_rng"])
    return state["step"]


def truncate_log(path, step):
    if not path.exists():
        return
    lines = [line for line in path.read_text().splitlines() if json.loads(line)["step"] <= step]
    path.write_text("".join(line + "\n" for line in lines))


def completion_logprobs(model, sequences, attention_mask, completion_length, **model_inputs):
    """model_inputs: extra forward inputs for image prompts, either pixel_values / image_grid_thw / mm_token_type_ids or
    prebuilt inputs_embeds / position_ids (then input_ids are not passed: the model takes one or the other)."""
    token_inputs = {} if "inputs_embeds" in model_inputs else {"input_ids": sequences}
    with torch.autocast(sequences.device.type, dtype=torch.bfloat16):
        logits = model(**token_inputs, attention_mask=attention_mask, logits_to_keep=completion_length + 1, **model_inputs).logits
    targets = sequences[:, -completion_length:]
    return torch.stack([
        row_logits[:-1].float().log_softmax(dim=-1).gather(-1, row_targets.unsqueeze(-1)).squeeze(-1)
        for row_logits, row_targets in zip(logits, targets)
    ])