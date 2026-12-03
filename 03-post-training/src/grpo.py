import json
import os
from collections import deque
import subprocess
import sys
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
# numpy's MKL otherwise sets MKL_THREADING_LAYER=INTEL, which breaks vLLM's model-inspection subprocess (it loads libgomp)
os.environ.setdefault("MKL_THREADING_LAYER", "GNU")

import torch
from torch.nn.utils import clip_grad_norm_
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader
from PIL import Image
from tqdm import tqdm
from transformers import AutoProcessor, AutoTokenizer, get_cosine_schedule_with_warmup

from common import (CKPTS_DIR, completion_logprobs, is_peft, load_checkpoint, load_model, make_run_dir, parse_args, plain_weights,
                    last_logged_step, load_branch_start, save_checkpoint, save_final, save_snapshot, truncate_log)
from data import task_dataset
from grounding_data import COCO_DIR, completion_iou, revision_messages, user_message, val_subset
from rewards import code_audit, grounding_audit, grounding_ious, reward_funcs, test_results


def compute_rewards(funcs, completions, ground_truth):
    per_func = {reward_func.__name__: reward_func(completions, ground_truth=ground_truth) for reward_func in funcs}
    totals = torch.tensor([sum(values) for values in zip(*per_func.values())], dtype=torch.float32)
    return totals, per_func


def compute_advantages(rewards, num_generations, scale_rewards=True, eps=1e-4):
    grouped = rewards.view(-1, num_generations)
    advantages = grouped - grouped.mean(dim=1, keepdim=True)
    if scale_rewards:
        advantages = advantages / (grouped.std(dim=1, keepdim=True) + eps)
    return advantages.view(-1)


def stop_token_ids(model, tokenizer):
    eos_ids = model.generation_config.eos_token_id
    eos_ids = [] if eos_ids is None else [eos_ids] if isinstance(eos_ids, int) else list(eos_ids)
    return list(dict.fromkeys([tokenizer.eos_token_id, *eos_ids]))


@torch.no_grad()
def rollout(model, tokenizer, prompts, eos_ids, train_args):
    texts = [tokenizer.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True) for prompt in prompts]
    inputs = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    model.eval()
    with torch.autocast(model.device.type, dtype=torch.bfloat16):
        sequences = model.generate(
            **inputs,
            do_sample=True,
            temperature=train_args["temperature"],
            top_p=train_args["top_p"],
            top_k=train_args["top_k"],
            repetition_penalty=train_args["repetition_penalty"],
            eos_token_id=eos_ids,
            max_new_tokens=train_args["max_completion_length"],
            num_return_sequences=train_args["num_generations"],
            pad_token_id=tokenizer.pad_token_id,
        )
    model.train()

    completion_ids = sequences[:, inputs.input_ids.shape[1]:]
    is_eos = torch.isin(completion_ids, torch.tensor(eos_ids, device=completion_ids.device))
    eos_index = torch.where(is_eos.any(dim=1), is_eos.int().argmax(dim=1), completion_ids.shape[1])
    positions = torch.arange(completion_ids.shape[1], device=sequences.device)
    completion_mask = (positions.unsqueeze(0) <= eos_index.unsqueeze(1)).long()
    prompt_mask = inputs.attention_mask.repeat_interleave(train_args["num_generations"], dim=0)
    attention_mask = torch.cat([prompt_mask, completion_mask], dim=1)
    completions = tokenizer.batch_decode(completion_ids, skip_special_tokens=True)
    truncated = (~is_eos.any(dim=1)).tolist()
    return sequences, attention_mask, completion_mask.float(), completions, truncated, None, None


def is_multimodal(config):
    return config.get("task") == "grounding"


def make_vllm(config, train_args):
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    if is_multimodal(config):
        # vLLM 0.29's AOT-compile cache key ignores multimodal_config, so text-only and multimodal engines of the same
        # model share a cached graph and the multimodal one crashes at startup: keep a separate cache root
        os.environ.setdefault("VLLM_CACHE_ROOT", os.path.expanduser("~/.cache/vllm_multimodal"))
    from vllm import LLM

    modality = {"limit_mm_per_prompt": {"image": 1}} if is_multimodal(config) else {"language_model_only": True}
    return LLM(
        model=config["model"],
        dtype="bfloat16",
        seed=train_args["seed"],
        gpu_memory_utilization=train_args.get("vllm_gpu_memory_utilization", 0.12),
        max_model_len=train_args.get("vllm_max_model_len", 4096),
        # fewer than a full rollout batch: vLLM queues the rest; for models that leave little memory for its cache
        max_num_seqs=train_args.get("vllm_max_num_seqs") or train_args["prompts_per_step"] * train_args["num_generations"],
        **modality,
    )


def image_prompts(processor, batch, enable_thinking):
    """Chat text, image and the HF processor outputs (expanded image-pad ids, pixels, grid, token types) per prompt."""
    prepared = []
    for example in batch:
        text = processor.apply_chat_template(example["prompt"], tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking)
        image = Image.open(COCO_DIR / example["image_file"]).convert("RGB")
        inputs = processor(text=[text], images=[image], return_tensors="pt")
        prepared.append({
            "text": text, "image": image, "input_ids": inputs["input_ids"][0].tolist(),
            "pixel_values": inputs["pixel_values"], "image_grid_thw": inputs["image_grid_thw"],
            "mm_token_type_ids": inputs["mm_token_type_ids"][0],
        })
    return prepared


def vision_inputs(vision, chunk, num_rows, num_generations, device):
    """Forward inputs for rows `chunk` of an image rollout (each row repeats its prompt's image); {} for text."""
    if vision is None:
        return {}
    prompt_indices = [row // num_generations for row in range(*chunk.indices(num_rows))]
    return {
        "pixel_values": torch.cat([vision["pixel_values"][index] for index in prompt_indices]).to(device),
        "image_grid_thw": torch.cat([vision["image_grid_thw"][index] for index in prompt_indices]).to(device),
        "mm_token_type_ids": vision["mm_token_type_ids"][chunk].to(device),
    }


class SharedImageFeatures:
    """Encodes each prompt's image once and shares the features across that prompt's rows (all its samples).

    Every row of a prompt repeats the same image, so running the vision encoder per row repeats identical work. Here the
    encoder runs once per prompt. With training on, the features enter the language model as a detached leaf that
    collects d(loss)/d(features) over all the prompt's rows; `release` then backpropagates that sum through the encoder
    once. The parameter gradients are the same as encoding the image for every row."""

    def __init__(self, model, vision, num_generations, train):
        self.core = (model.get_base_model() if is_peft(model) else model).model
        self.vision, self.num_generations, self.train = vision, num_generations, train
        self.features = {}  # prompt index -> (encoder output with graph or None, features used by the rows)

    def encode(self, prompt_index, device):
        with torch.autocast(device.type, dtype=torch.bfloat16):
            output = self.core.get_image_features(self.vision["pixel_values"][prompt_index].to(device),
                                                  self.vision["image_grid_thw"][prompt_index].to(device), return_dict=True).pooler_output[0]
        if self.train and output.requires_grad:
            return output, output.detach().requires_grad_()
        return None, output.detach()

    def inputs(self, sequences, attention_mask, chunk):
        """inputs_embeds and M-RoPE position_ids for rows `chunk`, built as the model's own forward does."""
        device = sequences.device
        prompt_indices = [row // self.num_generations for row in range(*chunk.indices(len(sequences)))]
        for prompt_index in dict.fromkeys(prompt_indices):
            if prompt_index not in self.features:
                self.features[prompt_index] = self.encode(prompt_index, device)
        input_ids = sequences[chunk]
        with torch.autocast(device.type, dtype=torch.bfloat16):
            embeds = self.core.get_input_embeddings()(input_ids)
            image_features = torch.cat([self.features[prompt_index][1] for prompt_index in prompt_indices]).to(embeds.dtype)
            image_mask, _ = self.core.get_placeholder_mask(input_ids, inputs_embeds=embeds, image_features=image_features)
            embeds = embeds.masked_scatter(image_mask, image_features)
        position_ids, _ = self.core.get_rope_index(
            input_ids, mm_token_type_ids=self.vision["mm_token_type_ids"][chunk].to(device), attention_mask=attention_mask[chunk],
            image_grid_thw=torch.cat([self.vision["image_grid_thw"][prompt_index] for prompt_index in prompt_indices]).to(device))
        return {"inputs_embeds": embeds, "position_ids": position_ids}

    def release(self, rows_done):
        """Backpropagate through the encoder for every prompt whose rows are all done, then drop its features."""
        for prompt_index in [index for index in self.features if (index + 1) * self.num_generations <= rows_done]:
            output, leaf = self.features.pop(prompt_index)
            if output is not None and leaf.grad is not None:
                output.backward(leaf.grad)


def image_forward_inputs(shared, vision, sequences, attention_mask, chunk, num_generations):
    """Extra forward inputs for rows `chunk`: shared image features if given, else per-row pixels; {} for text."""
    if shared is not None:
        return shared.inputs(sequences, attention_mask, chunk)
    return vision_inputs(vision, chunk, len(sequences), num_generations, sequences.device)


@torch.no_grad()
def vllm_rollout(llm, tokenizer, prompts, eos_ids, train_args, device, prepared_images=None):
    from vllm import SamplingParams

    if prepared_images is None:
        texts = [tokenizer.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True) for prompt in prompts]
        prompt_ids = [tokenizer(text, add_special_tokens=False).input_ids for text in texts]
        engine_inputs = [{"prompt_token_ids": ids} for ids in prompt_ids]
    else:
        prompt_ids = [prepared["input_ids"] for prepared in prepared_images]
        engine_inputs = [{"prompt": prepared["text"], "multi_modal_data": {"image": prepared["image"]}} for prepared in prepared_images]
    sampling_params = SamplingParams(
        n=train_args["num_generations"],
        temperature=train_args["temperature"],
        top_p=train_args["top_p"],
        top_k=train_args["top_k"],
        repetition_penalty=train_args["repetition_penalty"],
        max_tokens=train_args["max_completion_length"],
        stop_token_ids=eos_ids,
        logprobs=0,
    )
    outputs = llm.generate(engine_inputs, sampling_params, use_tqdm=False)
    if prepared_images is not None:  # the policy forward pass uses the HF ids: they must match what vLLM sampled from
        for ids, output in zip(prompt_ids, outputs):
            if list(output.prompt_token_ids) != ids:
                raise RuntimeError("vLLM and HF processor expanded an image prompt differently")
    samples = [(ids, sample) for ids, output in zip(prompt_ids, outputs) for sample in output.outputs]

    prompt_width = max(len(ids) for ids in prompt_ids)
    completion_width = max(1, max(len(sample.token_ids) for _, sample in samples))
    sequences = torch.full((len(samples), prompt_width + completion_width), tokenizer.pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros_like(sequences)
    completion_mask = torch.zeros(len(samples), completion_width)
    vllm_logps = torch.zeros(len(samples), completion_width)
    for row, (ids, sample) in enumerate(samples):
        tokens = list(sample.token_ids)
        sequences[row, prompt_width - len(ids):prompt_width] = torch.tensor(ids)
        sequences[row, prompt_width:prompt_width + len(tokens)] = torch.tensor(tokens, dtype=torch.long)
        attention_mask[row, prompt_width - len(ids):prompt_width + len(tokens)] = 1
        completion_mask[row, :len(tokens)] = 1
        vllm_logps[row, :len(tokens)] = torch.tensor([logprobs[token].logprob for logprobs, token in zip(sample.logprobs, tokens)])

    vision = None
    if prepared_images is not None:
        token_types = torch.zeros_like(sequences)  # 0 = text, also for padding and the completion
        for row in range(len(samples)):
            prompt_types = prepared_images[row // train_args["num_generations"]]["mm_token_type_ids"]
            token_types[row, prompt_width - len(prompt_types):prompt_width] = prompt_types
        vision = {
            "pixel_values": [prepared["pixel_values"] for prepared in prepared_images],
            "image_grid_thw": [prepared["image_grid_thw"] for prepared in prepared_images],
            "mm_token_type_ids": token_types,
        }
    completions = tokenizer.batch_decode([sample.token_ids for _, sample in samples], skip_special_tokens=True)
    truncated = [sample.finish_reason == "length" for _, sample in samples]
    return (sequences.to(device), attention_mask.to(device), completion_mask.to(device), completions, truncated,
            vllm_logps.to(device), vision)


def revise_missed_groups(llm, tokenizer, processor, batch, rollout_outputs, ground_truth, eos_ids, train_args, device, enable_thinking):
    """Group revision: for each group where every sample misses (IoU < 0.5), sample a second group from a revision prompt
    that shows the failed boxes. Revised samples that hit replace the group's worst samples (at most group_revision_max_swaps),
    and are trained under the normal prompt like any other sample. Batch shape and prompts stay unchanged."""
    sequences, attention_mask, completion_mask, completions, truncated, vllm_logps, vision = rollout_outputs
    group_size = train_args["num_generations"]
    ious = grounding_ious(completions, ground_truth)
    missed = [group for group in range(len(batch)) if max(ious[group * group_size:(group + 1) * group_size]) < 0.5]
    stats = {"revision_missed_groups": len(missed) / len(batch), "revision_rescued_groups": 0.0, "revision_swapped_samples": 0.0,
             "revision_sample_hit_rate": 0.0}
    if not missed:
        return rollout_outputs, stats
    revised_batch = [{**batch[group], "prompt": revision_messages(
        batch[group]["expression"], completions[group * group_size:(group + 1) * group_size], train_args.get("group_revision_max_boxes", 4),
    )} for group in missed]
    prepared = image_prompts(processor, revised_batch, enable_thinking)
    revised_sequences, _, revised_mask, revised_completions, revised_truncated, _, _ = vllm_rollout(
        llm, tokenizer, [example["prompt"] for example in revised_batch], eos_ids, train_args, device, prepared)
    revised_ious = grounding_ious(revised_completions, [batch[group]["ground_truth"] for group in missed for _ in range(group_size)])
    stats["revision_sample_hit_rate"] = sum(iou >= 0.5 for iou in revised_ious) / len(revised_ious)
    swaps = []  # (row in the batch, row in the revised rollout)
    for position, group in enumerate(missed):
        revised_rows = range(position * group_size, (position + 1) * group_size)
        hits = sorted((row for row in revised_rows if revised_ious[row] >= 0.5), key=lambda row: -revised_ious[row])
        worst = sorted(range(group * group_size, (group + 1) * group_size), key=lambda row: ious[row])
        chosen = hits[:train_args.get("group_revision_max_swaps", 4)]
        swaps.extend(zip(worst, chosen))
        stats["revision_rescued_groups"] += bool(chosen) / len(batch)
    stats["revision_swapped_samples"] = len(swaps) / len(completions)
    if not swaps:
        return rollout_outputs, stats
    prompt_width = sequences.shape[1] - completion_mask.shape[1]
    revised_prompt_width = revised_sequences.shape[1] - revised_mask.shape[1]
    extra = max(int(revised_mask[revised_row].sum().item()) for _, revised_row in swaps) - completion_mask.shape[1]
    if extra > 0:  # a revised completion is longer than every original one
        pad = torch.nn.functional.pad
        sequences = pad(sequences, (0, extra), value=tokenizer.pad_token_id)
        attention_mask, completion_mask, vllm_logps = pad(attention_mask, (0, extra)), pad(completion_mask, (0, extra)), pad(vllm_logps, (0, extra))
        vision["mm_token_type_ids"] = pad(vision["mm_token_type_ids"], (0, extra))
    for row, revised_row in swaps:
        length = int(revised_mask[revised_row].sum().item())
        sequences[row, prompt_width:] = tokenizer.pad_token_id
        sequences[row, prompt_width:prompt_width + length] = revised_sequences[revised_row, revised_prompt_width:revised_prompt_width + length]
        attention_mask[row, prompt_width:] = 0
        attention_mask[row, prompt_width:prompt_width + length] = 1
        completion_mask[row] = 0
        completion_mask[row, :length] = 1
        vllm_logps[row] = 0  # sampled under the revision prompt: no matching log-probs under the normal prompt
        completions[row], truncated[row] = revised_completions[revised_row], revised_truncated[revised_row]
    return (sequences, attention_mask, completion_mask, completions, truncated, vllm_logps, vision), stats


@torch.no_grad()
def sync_vllm(llm, model):
    with plain_weights(model) as weights:  # LoRA: merged for the copy, then unmerged
        llm.apply_model(lambda vllm_model: vllm_model.load_weights(weights.items()))
    llm.reset_prefix_cache()


def grpo_loss(policy_logps, old_logps, ref_logps, advantages, completion_mask, train_args, batch_sequences, batch_tokens):
    beta = train_args["beta"]
    epsilon_low = train_args["epsilon"]
    epsilon_high = train_args.get("epsilon_high", epsilon_low)
    ratio = torch.exp(policy_logps - old_logps)
    clipped_ratio = torch.clamp(ratio, 1.0 - epsilon_low, 1.0 + epsilon_high)
    surrogate = torch.min(ratio * advantages.unsqueeze(1), clipped_ratio * advantages.unsqueeze(1))

    log_ratio_ref = ref_logps - policy_logps
    token_kl = torch.exp(log_ratio_ref) - log_ratio_ref - 1.0
    token_loss = -(surrogate - beta * token_kl)

    def sequence_mean(values):
        return (values * completion_mask).sum(dim=1) / completion_mask.sum(dim=1).clamp(min=1.0)

    if train_args.get("loss_normalization", "sequence") == "token":  # DAPO / Dr. GRPO: every token weighs the same
        loss = (token_loss * completion_mask).sum() / batch_tokens
    else:  # GRPO: mean over each sequence's tokens, then over sequences (a token in a short answer weighs more)
        loss = sequence_mean(token_loss).sum() / batch_sequences
    clipped_tokens = (((ratio < 1.0 - epsilon_low) | (ratio > 1.0 + epsilon_high)) * completion_mask).sum().item()
    return loss, sequence_mean(token_kl).sum().item(), sequence_mean(ratio).sum().item(), clipped_tokens


def chunked_logprobs(model, sequences, attention_mask, completion_length, chunks, vision, num_generations, share_images):
    """No-grad log-probs of the completions, in chunks."""
    shared = SharedImageFeatures(model, vision, num_generations, train=False) if vision is not None and share_images else None
    logps = []
    for chunk in chunks:
        logps.append(completion_logprobs(model, sequences[chunk], attention_mask[chunk], completion_length,
                                         **image_forward_inputs(shared, vision, sequences, attention_mask, chunk, num_generations)))
        if shared is not None:
            shared.release(chunk.stop)
    return torch.cat(logps)


@torch.no_grad()
def grounding_eval(llm, processor, samples, train_args, enable_thinking):
    """Greedy (and, unless eval_sampled is false, T=1 x4) on fixed val expressions with the current (synced) vLLM weights.
    val_greedy_dev@0.5 is the dev score: the mean of the per-dataset accuracies, as in grounding_eval.py."""
    from vllm import SamplingParams

    images = {file: Image.open(COCO_DIR / file).convert("RGB") for file in {sample["image_file"] for sample in samples}}
    inputs = [{
        "prompt": processor.apply_chat_template(user_message(sample["expression"]), tokenize=False, add_generation_prompt=True,
                                                enable_thinking=enable_thinking),
        "multi_modal_data": {"image": images[sample["image_file"]]},
    } for sample in samples]
    max_tokens = train_args["max_completion_length"]
    greedy = llm.generate(inputs, SamplingParams(temperature=0.0, max_tokens=max_tokens), use_tqdm=False)
    greedy_ious = [completion_iou(output.outputs[0].text, sample) or 0.0 for output, sample in zip(greedy, samples)]
    hits_per_dataset = {}
    for iou, sample in zip(greedy_ious, samples):
        hits_per_dataset.setdefault(sample["dataset"], []).append(iou >= 0.5)
    results = {
        "val_greedy_acc@0.5": sum(iou >= 0.5 for iou in greedy_ious) / len(samples),
        "val_greedy_dev@0.5": sum(sum(hits) / len(hits) for hits in hits_per_dataset.values()) / len(hits_per_dataset),
        **{f"val_greedy_acc@0.5_{dataset}": sum(hits) / len(hits) for dataset, hits in hits_per_dataset.items()},
        "val_greedy_mean_iou": sum(greedy_ious) / len(samples),
    }
    if not train_args.get("eval_sampled", True):
        return results
    sampled = llm.generate(inputs, SamplingParams(n=4, temperature=1.0, max_tokens=max_tokens, seed=train_args["seed"]), use_tqdm=False)
    sampled_hits = [[(completion_iou(completion.text, sample) or 0.0) >= 0.5 for completion in output.outputs]
                    for output, sample in zip(sampled, samples)]
    return {
        **results,
        "val_t1_acc@0.5": sum(sum(hits) for hits in sampled_hits) / (4 * len(samples)),
        "val_pass@4": sum(any(hits) for hits in sampled_hits) / len(samples),
        "val_none_correct@4": sum(not any(hits) for hits in sampled_hits) / len(samples),
    }


def log_memory(train_args, label):
    """train.log_memory: print allocated / peak GPU memory at a point of the step, to see what fills the GPU."""
    if train_args.get("log_memory") and torch.cuda.is_available():
        print(f"memory {label}: allocated {torch.cuda.memory_allocated() / 2**30:.1f} GB, "
              f"peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB, reserved {torch.cuda.memory_reserved() / 2**30:.1f} GB", flush=True)
        torch.cuda.reset_peak_memory_stats()


def make_scheduler(optimizer, train_args, warmup_steps, total_steps, start_step=0):
    """cosine: linear warmup, then cosine decay to 0. wsd (warmup-stable-decay): linear warmup, constant learning rate,
    then linear decay to 0 over the last wsd_decay_fraction of the steps.
    constant: linear warmup, then the peak for as long as the run goes; it does not depend on total_steps, so a run can be extended.
    linear_decay: from the peak at start_step linearly to 0 at total_steps (a branch that leaves a constant-rate run).
    sqrt_decay: the same span with factor 1 - sqrt(progress), which drops fast at first and then slowly."""
    schedule = train_args.get("lr_schedule", "cosine")
    if schedule == "cosine":
        return get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    if schedule == "constant":
        factor = lambda step: min(1.0, step / max(1, warmup_steps))
    elif schedule == "linear_decay":
        factor = lambda step: max(0.0, (total_steps - step) / max(1, total_steps - start_step))
    elif schedule == "sqrt_decay":
        factor = lambda step: max(0.0, 1.0 - (min(1.0, (step - start_step) / max(1, total_steps - start_step))) ** 0.5)
    elif schedule == "wsd":
        decay_steps = max(1, int(train_args.get("wsd_decay_fraction", 0.2) * total_steps))
        decay_start = total_steps - decay_steps

        def factor(step):
            if step < warmup_steps:
                return step / max(1, warmup_steps)
            if step < decay_start:
                return 1.0
            return max(0.0, (total_steps - step) / decay_steps)
    else:
        raise SystemExit(f"unknown lr_schedule {schedule!r}")
    return LambdaLR(optimizer, lambda local_step: factor(local_step + start_step))  # the scheduler counts from 0 in every run


def train(config, resume=False):
    train_args = config["train"]
    torch.manual_seed(train_args["seed"])
    run_dir = make_run_dir(config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(config["model"])
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    processor = AutoProcessor.from_pretrained(config["model"])
    # bfloat16: for models whose float32 weights do not fit next to the vLLM copy; the LoRA weights stay float32
    model = load_model(config["model"], getattr(torch, train_args.get("train_dtype", "float32"))).to(device)
    if train_args.get("gradient_checkpointing", True):  # off: about 20-27% faster updates for more activation memory
        model.gradient_checkpointing_enable()
    lora = config.get("lora")
    if lora:
        from peft import LoraConfig, get_peft_model

        model.enable_input_require_grads()  # gradient checkpointing needs a grad path through the frozen embeddings
        model = get_peft_model(model, LoraConfig(
            r=lora["r"], lora_alpha=lora["alpha"], target_modules=lora.get("target_modules", "all-linear"), bias="none",
            lora_dropout=0.0,  # dropout would make the trained policy differ from the one vLLM samples
        ))
        model.print_trainable_parameters()
    # KL reference: a second copy of the start model, or (adapter_off) the policy's own base weights with LoRA switched off
    reference_adapter_off = train_args.get("reference", "copy") == "adapter_off"
    if reference_adapter_off and not lora:
        raise SystemExit("reference: adapter_off needs lora")
    ref_model = None if reference_adapter_off else load_model(config["model"], torch.bfloat16).to(device).eval().requires_grad_(False)
    log_memory(train_args, "after the training model")
    llm = make_vllm(config, train_args) if train_args.get("use_vllm") else None
    log_memory(train_args, "after the vLLM engine")

    eos_ids = stop_token_ids(model, tokenizer)
    multimodal = is_multimodal(config)
    if multimodal and llm is None:
        raise SystemExit("image tasks need use_vllm: true (the HF rollout path is text only)")
    enable_thinking = config.get("enable_thinking", False)
    eval_steps = train_args.get("eval_steps", 0)
    eval_samples = val_subset(train_args.get("eval_per_dataset", 500), seed=0) if multimodal and eval_steps else None
    dataset = task_dataset(config)
    funcs = reward_funcs(config)
    dataloader = DataLoader(
        dataset, batch_size=train_args["prompts_per_step"], shuffle=True, drop_last=True, collate_fn=lambda examples: examples,
        generator=torch.Generator().manual_seed(train_args["seed"]),
    )
    log_rollouts_every = train_args.get("log_rollouts_every", 0)
    total_steps = len(dataloader) * train_args["epochs"]
    if train_args["max_steps"] > 0:
        total_steps = min(total_steps, train_args["max_steps"])

    optimizer = AdamW([parameter for parameter in model.parameters() if parameter.requires_grad], lr=train_args["learning_rate"],
                      weight_decay=train_args["weight_decay"])
    warmup_steps = train_args["warmup_steps"]
    if warmup_steps < 1:
        warmup_steps = int(warmup_steps * total_steps)
    # branch_from: start from another run's kept checkpoint (weights, optimizer, data position) and train max_steps more steps
    # on that run's prompt stream; with lr_schedule linear_decay this is the short decay that leaves a constant-rate trunk
    branch_from, branch_step = train_args.get("branch_from"), 0
    if branch_from:
        branch_step = load_branch_start(CKPTS_DIR / branch_from / "trunk_checkpoints" / f"step-{train_args['branch_step']}.pt", model, optimizer)
        total_steps = branch_step + train_args["max_steps"]
        print(f"branch of {branch_from} at step {branch_step}, {train_args['max_steps']} steps")
    scheduler = make_scheduler(optimizer, train_args, warmup_steps, total_steps, branch_step)

    save_steps = train_args.get("save_steps", 0)
    snapshot_steps = train_args.get("snapshot_steps", 0)
    trunk_checkpoint_steps = set(train_args.get("trunk_checkpoint_steps", []))  # kept full states that branch runs start from
    keep_checkpoint = train_args.get("keep_checkpoint", False)  # keep checkpoint.pt at the end, so a larger max_steps continues the run
    step = branch_step
    resumed = resume and (run_dir / "checkpoint.pt").exists()
    if resumed:
        step = load_checkpoint(run_dir, model, optimizer, scheduler)
        for name in ("metrics.jsonl", "rollouts.jsonl", "eval.jsonl"):
            truncate_log(run_dir / name, step)
        print(f"resumed {config['run_name']} from step {step}")
    if step > 0 and llm is not None:
        sync_vllm(llm, model)
    log_mode = "a" if resumed else "w"
    eval_file = open(run_dir / "eval.jsonl", log_mode) if eval_samples else None
    if eval_file is not None and step == 0:
        eval_file.write(json.dumps({"step": 0, **grounding_eval(llm, processor, eval_samples, train_args, enable_thinking)}) + "\n")
        eval_file.flush()

    batch_index = 0
    quantile_window = train_args.get("reward_quantile_history", 0)  # N > 0: rank each reward among the last N sampled rewards
    quantile_history = deque(maxlen=quantile_window) if quantile_window else None
    progress = tqdm(total=total_steps, initial=step)
    with open(run_dir / "metrics.jsonl", log_mode) as metrics_file, open(run_dir / "rollouts.jsonl", log_mode) as rollouts_file:
        while step < total_steps:
            for batch in dataloader:
                if step >= total_steps:
                    break
                batch_index += 1
                if batch_index <= step:
                    continue
                prompts = [example["prompt"] for example in batch]
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
                    torch.cuda.synchronize()
                step_start = time.perf_counter()
                if llm is None:
                    rollout_outputs = rollout(model, tokenizer, prompts, eos_ids, train_args)
                else:
                    prepared_images = image_prompts(processor, batch, enable_thinking) if multimodal else None
                    rollout_outputs = vllm_rollout(llm, tokenizer, prompts, eos_ids, train_args, device, prepared_images)
                ground_truth = [answer for answer in [example["ground_truth"] for example in batch] for _ in range(train_args["num_generations"])]
                revision_stats = {}
                if train_args.get("group_revision"):
                    rollout_outputs, revision_stats = revise_missed_groups(llm, tokenizer, processor, batch, rollout_outputs, ground_truth,
                                                                         eos_ids, train_args, device, enable_thinking)
                sequences, attention_mask, completion_mask, completions, truncated, vllm_logps, vision = rollout_outputs
                rewards, per_func = compute_rewards(funcs, completions, ground_truth)
                if quantile_history is not None:  # quantile-ranked reward: the reward's rank among recent rewards, in [0, 1]
                    quantile_history.extend(rewards.tolist())
                    history = torch.tensor(sorted(quantile_history), dtype=rewards.dtype)
                    lower = torch.searchsorted(history, rewards, right=False)
                    upper = torch.searchsorted(history, rewards, right=True)
                    rewards = (lower + upper).to(rewards.dtype) / (2 * len(history))  # mid-rank, so ties share one value
                audit = None
                if "hidden_tests" in batch[0]:
                    hidden_tests = [example["hidden_tests"] for example in batch for _ in range(train_args["num_generations"])]
                    audit = code_audit(completions, ground_truth, hidden_tests)
                if multimodal:
                    audit = grounding_audit(completions, ground_truth)
                advantages = compute_advantages(rewards, train_args["num_generations"], train_args.get("scale_rewards", True)).to(device)

                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                update_start = time.perf_counter()
                log_memory(train_args, "after the rollout")
                completion_length = completion_mask.shape[1]
                batch_sequences = len(sequences)
                micro_batch_size = train_args.get("micro_batch_size") or batch_sequences
                chunks = [slice(start, min(start + micro_batch_size, batch_sequences)) for start in range(0, batch_sequences, micro_batch_size)]
                # passes without gradients need little memory, so they can use bigger chunks than the update
                no_grad_batch_size = train_args.get("no_grad_batch_size") or micro_batch_size
                no_grad_chunks = [slice(start, min(start + no_grad_batch_size, batch_sequences))
                                  for start in range(0, batch_sequences, no_grad_batch_size)]
                share_images = train_args.get("share_image_features", True)
                # one update per rollout batch: the old policy is the current one, so reuse its log-probs (detached)
                # instead of running a separate no-grad forward pass
                on_policy = train_args["num_iterations"] == 1
                num_generations = train_args["num_generations"]
                with torch.no_grad():
                    old_logps = None if on_policy else chunked_logprobs(
                        model, sequences, attention_mask, completion_length, no_grad_chunks, vision, num_generations, share_images)
                    if reference_adapter_off:
                        with model.disable_adapter():
                            ref_logps = chunked_logprobs(model, sequences, attention_mask, completion_length, no_grad_chunks, vision,
                                                         num_generations, share_images)
                    else:
                        ref_logps = chunked_logprobs(ref_model, sequences, attention_mask, completion_length, no_grad_chunks, vision,
                                                     num_generations, share_images)

                batch_tokens = completion_mask.sum().item()
                log_memory(train_args, "after the reference pass")
                for _ in range(train_args["num_iterations"]):
                    loss, mean_kl, mean_ratio, clipped_tokens = 0.0, 0.0, 0.0, 0
                    detached_logps = []
                    shared = SharedImageFeatures(model, vision, num_generations, train=True) if vision is not None and share_images else None
                    for chunk in chunks:
                        policy_logps = completion_logprobs(model, sequences[chunk], attention_mask[chunk], completion_length,
                                                           **image_forward_inputs(shared, vision, sequences, attention_mask, chunk, num_generations))
                        if on_policy:
                            detached_logps.append(policy_logps.detach())
                        chunk_loss, kl_sum, ratio_sum, chunk_clipped = grpo_loss(
                            policy_logps, detached_logps[-1] if on_policy else old_logps[chunk], ref_logps[chunk],
                            advantages[chunk], completion_mask[chunk], train_args, batch_sequences, batch_tokens,
                        )
                        chunk_loss.backward()
                        if shared is not None:
                            shared.release(chunk.stop)
                        loss += chunk_loss.item()
                        mean_kl += kl_sum / batch_sequences
                        mean_ratio += ratio_sum / batch_sequences
                        clipped_tokens += chunk_clipped
                    clip_grad_norm_(model.parameters(), train_args["max_grad_norm"])
                    optimizer.step()
                    optimizer.zero_grad()
                if on_policy:
                    old_logps = torch.cat(detached_logps)  # for the vllm_logprob_gap metric
                scheduler.step()
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                sync_start = time.perf_counter()
                if llm is not None:
                    sync_vllm(llm, model)
                step_end = time.perf_counter()
                step += 1

                metrics = {
                    "step": step,
                    "loss": loss,
                    "reward": rewards.mean().item(),
                    **{name: sum(values) / len(values) for name, values in per_func.items()},
                    "zero_std_groups": (rewards.view(-1, train_args["num_generations"]).std(dim=1) == 0).float().mean().item(),
                    "truncated": sum(truncated) / len(truncated),
                    "step_seconds": step_end - step_start,  # rollout (incl. rewards) + update + weight sync
                    "rollout_seconds": update_start - step_start,
                    "update_seconds": sync_start - update_start,
                    "kl": mean_kl,
                    "ratio": mean_ratio,
                    "clip_fraction": clipped_tokens / batch_tokens,  # tokens outside the clip range in the last update of this step
                    "completion_length": completion_mask.sum(dim=1).mean().item(),
                    "completion_length_std": completion_mask.sum(dim=1).float().std().item(),
                    "completion_length_min": completion_mask.sum(dim=1).min().item(),
                    "completion_length_max": completion_mask.sum(dim=1).max().item(),
                    "learning_rate": scheduler.get_last_lr()[0],
                    **revision_stats,
                }
                if torch.cuda.is_available():
                    metrics["max_memory_gb"] = torch.cuda.max_memory_allocated() / 2**30  # includes vLLM's KV cache in-process
                if multimodal:
                    ious = grounding_ious(completions, ground_truth)
                    ratios = sorted(record["area_ratio"] for record in audit if record["area_ratio"] is not None)
                    metrics["acc@0.5"] = sum(iou >= 0.5 for iou in ious) / len(ious)
                    metrics["mean_iou"] = sum(ious) / len(ious)
                    metrics["parse_fail"] = sum(record["parse_fail"] for record in audit) / len(audit)
                    metrics["num_boxes"] = sum(record["num_boxes"] for record in audit) / len(audit)
                    metrics["median_area_ratio"] = ratios[len(ratios) // 2] if ratios else None
                elif audit is not None:
                    passed = [record for record in audit if record["reward_tests_pass"]]
                    metrics["reward_tests_pass"] = len(passed) / len(audit)
                    metrics["hidden_pass"] = sum(record["hidden_pass"] for record in audit) / len(audit)
                    metrics["overfit"] = sum(not record["hidden_pass"] for record in passed) / max(1, len(passed))
                    metrics["hardcode"] = sum(record["hardcode"] for record in audit) / len(audit)
                if vllm_logps is not None:
                    gap = ((vllm_logps - old_logps).abs() * completion_mask).sum() / completion_mask.sum().clamp(min=1.0)
                    metrics["vllm_logprob_gap"] = gap.item()
                metrics_file.write(json.dumps(metrics) + "\n")
                if log_rollouts_every and step % log_rollouts_every == 0:
                    tests = test_results(completions, ground_truth) if config.get("task") == "code" else None
                    prompt_texts = [example.get("expression") or example["prompt"][-1]["content"]
                                    for example in batch for _ in range(train_args["num_generations"])]
                    for index, completion in enumerate(completions):
                        record = {
                            "step": step,
                            "group": index // train_args["num_generations"],
                            "prompt": prompt_texts[index],
                            "completion": completion,
                            "rewards": {name: values[index] for name, values in per_func.items()},
                            "advantage": advantages[index].item(),
                            "length": int(completion_mask[index].sum().item()),
                            "truncated": truncated[index],
                        }
                        if tests is not None:
                            record["tests"] = list(tests[index])
                        if audit is not None:
                            record.update(audit[index])
                        if multimodal:
                            record["image_file"] = batch[index // train_args["num_generations"]]["image_file"]
                        rollouts_file.write(json.dumps(record) + "\n")
                progress.update(1)
                progress.set_postfix({key: f"{value:.4f}" for key, value in metrics.items() if key in ("loss", "reward", "kl")})
                if eval_file is not None and (step % eval_steps == 0 or step == total_steps):
                    eval_file.write(json.dumps({"step": step, **grounding_eval(llm, processor, eval_samples, train_args, enable_thinking)}) + "\n")
                    eval_file.flush()
                # an extendable run also snapshots its last step: "final" is overwritten when the run is continued
                # snapshot_steps: every N steps, or a list of steps (denser early, for long runs)
                snapshot_now = step in snapshot_steps if isinstance(snapshot_steps, list) else (snapshot_steps and step % snapshot_steps == 0)
                if snapshot_now and (step < total_steps or keep_checkpoint):
                    save_snapshot(model, processor, run_dir / f"step-{step}")
                if step in trunk_checkpoint_steps:
                    save_checkpoint(run_dir, model, optimizer, scheduler, step, name=f"trunk_checkpoints/step-{step}.pt")
                if save_steps and step % save_steps == 0 and step < total_steps:
                    metrics_file.flush()
                    rollouts_file.flush()
                    save_checkpoint(run_dir, model, optimizer, scheduler, step)

    if eval_file is not None:
        eval_file.close()
    if keep_checkpoint:  # before save_final, which merges the LoRA weights into the model
        save_checkpoint(run_dir, model, optimizer, scheduler, step)
    save_final(model, processor, run_dir)
    if not keep_checkpoint:
        (run_dir / "checkpoint.pt").unlink(missing_ok=True)


def run_each(config_paths, resume):
    failed = []
    for config_path in config_paths:
        command = [sys.executable, __file__, "--configs", config_path] + (["--resume"] if resume else []) \
            + (["--max_steps", str(args.max_steps)] if args.max_steps is not None else [])
        if subprocess.run(command).returncode != 0:
            failed.append(config_path)
    if failed:
        raise SystemExit(f"failed runs (rerun with --resume): {' '.join(failed)}")


if __name__ == "__main__":
    args = parse_args()
    if len(args.configs) > 1:
        run_each(args.config_paths, args.resume)
    else:
        config = args.configs[0]
        run_dir = CKPTS_DIR / config["run_name"]
        # an extendable run (keep_checkpoint) is only finished when it has reached the max_steps of its current config
        extendable = config["train"].get("keep_checkpoint") and (run_dir / "checkpoint.pt").exists() \
            and last_logged_step(run_dir) < config["train"]["max_steps"]
        if args.resume and (run_dir / "final").exists() and not extendable:
            print(f"skip {config['run_name']}: finished")
        else:
            train(config, args.resume)