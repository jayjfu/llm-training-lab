"""Dev curve of a finished run: greedy Acc@0.5 for the start model, every saved step-<N> and final, on a fixed dev subset
(1,500 expressions per val split by default) or on full dev (--per_dataset 0).

One vLLM engine is started once and each checkpoint's weights are loaded into it, so a checkpoint costs only its
generation time. Results go to ckpts/<run>/dev_subset4500_curve.jsonl (dev_curve.jsonl for full dev); rerunning skips the steps already there.
"""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("VLLM_CACHE_ROOT", str(Path.home() / ".cache/vllm_multimodal"))  # see grounding_eval.py
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"  # in-process engine, so weights can be loaded into it directly
from vllm import LLM, SamplingParams  # noqa: E402  (before numpy/torch, see grounding_eval.py)
import yaml  # noqa: E402
from PIL import Image  # noqa: E402
from safetensors.torch import load_file  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from grounding_data import COCO_DIR, completion_iou, user_message, val_subset  # noqa: E402


def checkpoint_weights(directory):
    """Weights as vLLM's loader expects them; lm_head is tied to the embeddings and saved only once."""
    weights = {}
    for file in sorted(Path(directory).glob("*.safetensors")):
        weights.update({name: value for name, value in load_file(file).items() if not name.startswith("mtp.")})  # hub-only extras
    if "lm_head.weight" not in weights:
        weights["lm_head.weight"] = next(value for name, value in weights.items() if name.endswith("embed_tokens.weight"))
    return weights


def dev_scores(llm, inputs, samples, max_tokens):
    outputs = llm.generate(inputs, SamplingParams(temperature=0.0, max_tokens=max_tokens), use_tqdm=False)
    ious = [completion_iou(output.outputs[0].text, sample) or 0.0 for output, sample in zip(outputs, samples)]
    per_dataset = {}
    for iou, sample in zip(ious, samples):
        per_dataset.setdefault(sample["dataset"], []).append(iou)
    accuracy = {dataset: sum(iou >= 0.5 for iou in values) / len(values) for dataset, values in per_dataset.items()}
    return {
        "dev_acc@0.5": sum(accuracy.values()) / len(accuracy),  # mean of the per-dataset accuracies, as in grounding_eval.py
        **{f"acc@0.5_{dataset}": value for dataset, value in accuracy.items()},
        "dev_acc@0.9": sum(sum(iou >= 0.9 for iou in values) / len(values) for values in per_dataset.values()) / len(per_dataset),
        "mean_iou": sum(ious) / len(ious),
        "wrong_object_rate": sum(iou < 0.1 for iou in ious) / len(ious),  # the box is on something else (or did not parse)
    }


def sampled_scores(llm, inputs, samples, max_tokens, num_samples):
    """T=1 accuracy (mean over the samples) and pass@n (any sample hits), each averaged over the datasets."""
    outputs = llm.generate(inputs, SamplingParams(n=num_samples, temperature=1.0, max_tokens=max_tokens, seed=0), use_tqdm=False)
    per_dataset = {}
    for output, sample in zip(outputs, samples):
        hits = [(completion_iou(completion.text, sample) or 0.0) >= 0.5 for completion in output.outputs]
        per_dataset.setdefault(sample["dataset"], []).append((sum(hits) / len(hits), float(any(hits))))
    mean = lambda index: sum(sum(row[index] for row in rows) / len(rows) for rows in per_dataset.values()) / len(per_dataset)
    return {"sampled_acc@0.5": mean(0), f"pass@{num_samples}": mean(1)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", required=True)  # run names under ckpts/
    parser.add_argument("--per_dataset", type=int, default=1500)  # fixed expressions per val split (4,500 in all); 0 = full dev
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.6)
    parser.add_argument("--skip_start_model", action="store_true")  # do not score step 0 (a branch run starts from another run's checkpoint)
    parser.add_argument("--sample_best", type=int, default=0)  # N > 0: draw N samples at T=1 from each run's best checkpoint (by greedy Acc@0.5 in its curve file)
    args = parser.parse_args()

    samples = val_subset(args.per_dataset, seed=0)
    images = {file: Image.open(COCO_DIR / file).convert("RGB") for file in {sample["image_file"] for sample in samples}}
    llm = None
    for run in args.runs:
        run_dir = ROOT / "ckpts" / run
        config = yaml.safe_load((run_dir / "run.yaml").read_text())
        start_model = config["model"]
        checkpoints = [] if args.skip_start_model else [(0, start_model)]
        checkpoints += sorted((int(path.name.removeprefix("step-")), str(path)) for path in run_dir.glob("step-*"))
        if (run_dir / "final").exists():
            final_step = max([json.loads(line)["step"] for line in open(run_dir / "metrics.jsonl")], default=None)
            checkpoints.append((final_step, str(run_dir / "final")))
        curve_path = run_dir / ("dev_curve.jsonl" if args.per_dataset == 0 else f"dev_subset{len(samples)}_curve.jsonl")
        done = {json.loads(line)["step"] for line in open(curve_path)} if curve_path.exists() else set()

        if llm is None:
            llm = LLM(model=start_model, dtype="bfloat16", gpu_memory_utilization=args.gpu_memory_utilization,
                      limit_mm_per_prompt={"image": 1}, seed=0)
        tokenizer = llm.get_tokenizer()
        thinking = config.get("enable_thinking", False)
        inputs = [{
            "prompt": tokenizer.apply_chat_template(user_message(sample["expression"]), tokenize=False, add_generation_prompt=True,
                                                    enable_thinking=thinking),
            "multi_modal_data": {"image": images[sample["image_file"]]},
        } for sample in samples]
        max_tokens = config["train"].get("max_completion_length", 128)
        if args.sample_best:
            best = max((json.loads(line) for line in open(curve_path)), key=lambda record: record["dev_acc@0.5"])
            directory = next(directory for step, directory in checkpoints if step == best["step"])
            if not Path(directory).exists():
                from huggingface_hub import snapshot_download
                directory = snapshot_download(directory)
            weights = checkpoint_weights(directory)
            llm.apply_model(lambda model: model.load_weights(weights.items()))
            llm.reset_prefix_cache()
            record = {"step": best["step"], **dev_scores(llm, inputs, samples, max_tokens),  # greedy again: older curve files lack some measures
                      **sampled_scores(llm, inputs, samples, max_tokens, args.sample_best)}
            curve_path.with_name(curve_path.stem.replace("_curve", "_best") + ".json").write_text(json.dumps(record, indent=2))
            print(run, json.dumps(record), flush=True)
            continue
        for step, directory in checkpoints:
            if step in done:
                continue
            if not Path(directory).exists():  # a hub model id: resolve to its local snapshot
                from huggingface_hub import snapshot_download
                directory = snapshot_download(directory)
            weights = checkpoint_weights(directory)
            llm.apply_model(lambda model: model.load_weights(weights.items()))
            llm.reset_prefix_cache()
            record = {"step": step, **dev_scores(llm, inputs, samples, max_tokens)}
            with open(curve_path, "a") as curve_file:
                curve_file.write(json.dumps(record) + "\n")
            print(run, json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
