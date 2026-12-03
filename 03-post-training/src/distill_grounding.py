"""Distillation for RefCOCO grounding, in rounds, for a teacher that does not fit on the GPU next to training.

One round covers round_steps training steps and runs as separate processes (see studies/grounding/src/run_distill.sh).

On-policy (train.answer_source: student, the default):
  sample: the current student samples one answer per prompt of the round (vLLM, temperature 1)
  score:  the teacher scores every sampled answer: its top token log-probs at each answer position (vLLM prompt_logprobs)
  train:  the student trains round_steps steps on those answers with a per-token reverse KL to the teacher

Off-policy (train.answer_source: teacher):
  sample: the teacher writes its own greedy answer per prompt and reports its top token log-probs at each position
  train:  the student trains on the teacher's answers with a per-token forward KL to the teacher (soft-label SFT)

The teacher only reports its top tokens, so the KL is taken over those tokens plus one bucket for all other tokens.
"""
import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("VLLM_CACHE_ROOT", str(Path.home() / ".cache/vllm_multimodal"))  # see studies/grounding/src/grounding_eval.py
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("MKL_THREADING_LAYER", "GNU")

ROOT = Path(__file__).resolve().parents[1]


def load_config(path):
    from common import read_yaml

    config = read_yaml(Path(path))
    config.setdefault("run_name", Path(path).stem)
    return config


def round_examples(config, round_index):
    """The round's prompts: a fixed slice of the shuffled train pool, so all three stages see the same ones."""
    from data import task_dataset

    train_args = config["train"]
    per_round = train_args["round_steps"] * train_args["prompts_per_step"]
    dataset = task_dataset(config)
    return dataset[round_index * per_round:(round_index + 1) * per_round]


def round_paths(config, round_index):
    directory = ROOT / "ckpts" / config["run_name"] / "rounds"
    directory.mkdir(parents=True, exist_ok=True)
    return directory / f"round{round_index}_samples.jsonl", directory / f"round{round_index}_teacher.pt"


def student_weights(config, round_index):
    """Round 0 samples from the start model; later rounds from the snapshot the previous round saved."""
    if round_index == 0:
        return config["model"]
    return str(ROOT / "ckpts" / config["run_name"] / f"step-{round_index * config['train']['round_steps']}")


def sample_stage(config, round_index):
    from vllm import LLM, SamplingParams  # before torch, see grounding_eval.py
    from PIL import Image

    from grounding_data import COCO_DIR, completion_iou

    train_args = config["train"]
    examples = round_examples(config, round_index)
    llm = LLM(model=student_weights(config, round_index), dtype="bfloat16", seed=train_args["seed"], gpu_memory_utilization=0.5,
              limit_mm_per_prompt={"image": 1}, max_model_len=4096)
    tokenizer = llm.get_tokenizer()
    end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    images = {file: Image.open(COCO_DIR / file).convert("RGB") for file in {example["image_file"] for example in examples}}
    prompts = [{"prompt": tokenizer.apply_chat_template(example["prompt"], tokenize=False, add_generation_prompt=True, enable_thinking=False),
                "multi_modal_data": {"image": images[example["image_file"]]}} for example in examples]
    sampling = SamplingParams(n=1, temperature=train_args["temperature"], max_tokens=train_args["max_completion_length"],
                              seed=train_args["seed"] + round_index)
    outputs = llm.generate(prompts, sampling, use_tqdm=False)
    samples_path, _ = round_paths(config, round_index)
    hits = 0
    with open(samples_path, "w") as samples_file:
        for position, output in enumerate(outputs):
            completion = output.outputs[0]
            token_ids = list(completion.token_ids)
            if completion.finish_reason == "stop" and (not token_ids or token_ids[-1] != end_id):
                token_ids.append(end_id)  # the student is also trained to stop
            iou = completion_iou(completion.text, examples[position]["ground_truth"]) or 0.0
            hits += iou >= 0.5
            samples_file.write(json.dumps({"position": position, "token_ids": token_ids, "text": completion.text, "iou": iou}) + "\n")
    print(f"round {round_index}: sampled {len(outputs)} answers, acc@0.5 {hits / len(outputs):.4f}", flush=True)


def teacher_answer_stage(config, round_index):
    """Off-policy: the teacher answers the round's prompts greedily. Writes the answers and the teacher's top token log-probs."""
    from vllm import LLM, SamplingParams  # before torch, see grounding_eval.py
    import torch
    from PIL import Image

    from grounding_data import COCO_DIR, completion_iou

    train_args = config["train"]
    top_logprobs = train_args["teacher_top_logprobs"]
    examples = round_examples(config, round_index)
    samples_path, teacher_path = round_paths(config, round_index)
    llm = LLM(model=config["teacher"], dtype="bfloat16", seed=0, gpu_memory_utilization=config.get("teacher_gpu_memory_utilization", 0.88),
              limit_mm_per_prompt={"image": 1}, max_model_len=4096, max_num_seqs=config.get("teacher_max_num_seqs", 128),
              max_logprobs=top_logprobs)
    tokenizer = llm.get_tokenizer()
    end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    sampling = SamplingParams(temperature=0.0, max_tokens=train_args["max_completion_length"], logprobs=top_logprobs)
    top_ids, top_logps, sampled_logps, records = {}, {}, {}, []
    start = time.perf_counter()
    for chunk_start in range(0, len(examples), 200):  # bounds the per-token log-prob objects held in memory
        chunk = examples[chunk_start:chunk_start + 200]
        images = {file: Image.open(COCO_DIR / file).convert("RGB") for file in {example["image_file"] for example in chunk}}
        prompts = [{"prompt": tokenizer.apply_chat_template(example["prompt"], tokenize=False, add_generation_prompt=True, enable_thinking=False),
                    "multi_modal_data": {"image": images[example["image_file"]]}} for example in chunk]
        for offset, output in enumerate(llm.generate(prompts, sampling, use_tqdm=False)):
            position = chunk_start + offset
            completion = output.outputs[0]
            token_ids = list(completion.token_ids)
            length = len(token_ids)
            append_end = completion.finish_reason == "stop" and (not token_ids or token_ids[-1] != end_id)
            ids = torch.full((length + append_end, top_logprobs + 1), -1, dtype=torch.long)
            logps = torch.full((length + append_end, top_logprobs + 1), float("-inf"))
            chosen = torch.zeros(length + append_end)
            for row, (token, candidates) in enumerate(zip(token_ids, completion.logprobs)):
                ranked = sorted(candidates.items(), key=lambda item: -item[1].logprob)[:top_logprobs + 1]
                ids[row, :len(ranked)] = torch.tensor([token_id for token_id, _ in ranked])
                logps[row, :len(ranked)] = torch.tensor([entry.logprob for _, entry in ranked])
                chosen[row] = candidates[token].logprob
            if append_end:  # the stop token was cut from the output: the student is trained to stop there, with all mass on it
                token_ids.append(end_id)
                ids[length, 0], logps[length, 0] = end_id, 0.0
            top_ids[position], top_logps[position], sampled_logps[position] = ids, logps, chosen
            records.append({"position": position, "token_ids": token_ids, "text": completion.text,
                            "iou": completion_iou(completion.text, examples[position]["ground_truth"]) or 0.0})
    torch.save({"top_ids": top_ids, "top_logps": top_logps, "sampled_logps": sampled_logps}, teacher_path)
    with open(samples_path, "w") as samples_file:  # written last: its presence marks the stage as finished
        for record in records:
            samples_file.write(json.dumps(record) + "\n")
    print(f"round {round_index}: teacher answered {len(records)} prompts in {time.perf_counter() - start:.0f}s, "
          f"acc@0.5 {sum(record['iou'] >= 0.5 for record in records) / len(records):.4f}", flush=True)


def score_stage(config, round_index):
    from vllm import LLM, SamplingParams  # before torch, see grounding_eval.py
    import torch
    from PIL import Image

    from grounding_data import COCO_DIR

    train_args = config["train"]
    top_logprobs = train_args["teacher_top_logprobs"]
    examples = round_examples(config, round_index)
    samples_path, teacher_path = round_paths(config, round_index)
    samples = [json.loads(line) for line in open(samples_path)]
    llm = LLM(model=config["teacher"], dtype="bfloat16", seed=0, gpu_memory_utilization=config.get("teacher_gpu_memory_utilization", 0.88),
              limit_mm_per_prompt={"image": 1}, max_model_len=4096, max_num_seqs=config.get("teacher_max_num_seqs", 128),
              max_logprobs=top_logprobs)
    tokenizer = llm.get_tokenizer()
    sampling = SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=top_logprobs)
    top_ids, top_logps, sampled_logps, mismatched = {}, {}, {}, 0
    start = time.perf_counter()
    for chunk_start in range(0, len(samples), 200):  # bounds the per-token log-prob objects held in memory
        chunk = samples[chunk_start:chunk_start + 200]
        images = {examples[sample["position"]]["image_file"] for sample in chunk}
        images = {file: Image.open(COCO_DIR / file).convert("RGB") for file in images}
        prompts = []
        for sample in chunk:
            example = examples[sample["position"]]
            text = tokenizer.apply_chat_template(example["prompt"], tokenize=False, add_generation_prompt=True, enable_thinking=False)
            prompts.append({"prompt": text + tokenizer.decode(sample["token_ids"], skip_special_tokens=False),
                            "multi_modal_data": {"image": images[example["image_file"]]}})
        for sample, output in zip(chunk, llm.generate(prompts, sampling, use_tqdm=False)):
            length = len(sample["token_ids"])
            if list(output.prompt_token_ids[-length:]) != sample["token_ids"]:
                mismatched += 1  # the joined text tokenized differently: this answer is skipped in training
                continue
            ids = torch.full((length, top_logprobs + 1), -1, dtype=torch.long)
            logps = torch.full((length, top_logprobs + 1), float("-inf"))
            chosen = torch.zeros(length)
            for row, (token, candidates) in enumerate(zip(sample["token_ids"], output.prompt_logprobs[-length:])):
                ranked = sorted(candidates.items(), key=lambda item: -item[1].logprob)[:top_logprobs + 1]
                ids[row, :len(ranked)] = torch.tensor([token_id for token_id, _ in ranked])
                logps[row, :len(ranked)] = torch.tensor([entry.logprob for _, entry in ranked])
                chosen[row] = candidates[token].logprob
            top_ids[sample["position"]], top_logps[sample["position"]], sampled_logps[sample["position"]] = ids, logps, chosen
    torch.save({"top_ids": top_ids, "top_logps": top_logps, "sampled_logps": sampled_logps}, teacher_path)
    hit_scores = [sampled_logps[sample["position"]].mean().item() for sample in samples if sample["position"] in sampled_logps and sample["iou"] >= 0.5]
    miss_scores = [sampled_logps[sample["position"]].mean().item() for sample in samples if sample["position"] in sampled_logps and sample["iou"] < 0.5]
    mean = lambda values: sum(values) / max(len(values), 1)
    print(f"round {round_index}: teacher scored {len(top_ids)} answers in {time.perf_counter() - start:.0f}s, {mismatched} skipped; "
          f"teacher log-prob per token: hits {mean(hit_scores):.3f}, misses {mean(miss_scores):.3f}", flush=True)


def teacher_kl(student_logps, top_ids, top_logps, direction="reverse"):
    """KL per answer token over the teacher's top tokens plus one bucket for all others.
    reverse: KL(student || teacher), for the student's own samples. forward: KL(teacher || student), for the teacher's answers.
    student_logps: [tokens, vocab]; top_ids / top_logps: [tokens, top] with -1 / -inf where the teacher gave fewer."""
    valid = top_ids >= 0
    student_top = student_logps.gather(-1, top_ids.clamp(min=0)).masked_fill(~valid, float("-inf"))
    teacher_top = top_logps.masked_fill(~valid, 0.0)
    student_probs = student_top.exp()
    teacher_probs = top_logps.exp()
    student_rest = (1.0 - student_probs.sum(dim=-1)).clamp(min=1e-8)
    teacher_rest = (1.0 - teacher_probs.sum(dim=-1)).clamp(min=1e-6)
    if direction == "forward":
        kl_top = (teacher_probs * (teacher_top - student_top.masked_fill(~valid, 0.0))).sum(dim=-1)
        return kl_top + teacher_rest * (teacher_rest.log() - student_rest.log())
    kl_top = (student_probs * (student_top.masked_fill(~valid, 0.0) - teacher_top)).sum(dim=-1)
    return kl_top + student_rest * (student_rest.log() - teacher_rest.log())


def train_stage(config, round_index):
    import torch
    from PIL import Image
    from torch.nn.utils import clip_grad_norm_
    from torch.optim import AdamW
    from transformers import AutoProcessor

    from common import load_checkpoint, load_model, make_run_dir, save_checkpoint, save_final, save_snapshot
    from grounding_data import COCO_DIR
    from grpo import make_scheduler

    train_args = config["train"]
    torch.manual_seed(train_args["seed"])
    run_dir = make_run_dir(config)
    device = torch.device("cuda")
    processor = AutoProcessor.from_pretrained(config["model"])
    tokenizer = processor.tokenizer
    model = load_model(config["model"], torch.float32).to(device)
    model.gradient_checkpointing_enable()
    lora = config["lora"]
    from peft import LoraConfig, get_peft_model

    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=lora["r"], lora_alpha=lora["alpha"], target_modules=lora.get("target_modules", "all-linear"),
                                             bias="none", lora_dropout=0.0))
    model.train()
    optimizer = AdamW([parameter for parameter in model.parameters() if parameter.requires_grad], lr=train_args["learning_rate"],
                      weight_decay=train_args["weight_decay"])
    total_steps = train_args["max_steps"]
    warmup_steps = train_args["warmup_steps"]
    if warmup_steps < 1:
        warmup_steps = int(warmup_steps * total_steps)
    scheduler = make_scheduler(optimizer, train_args, warmup_steps, total_steps)
    step = load_checkpoint(run_dir, model, optimizer, scheduler) if (run_dir / "checkpoint.pt").exists() else 0
    round_steps = train_args["round_steps"]
    if step != round_index * round_steps:
        raise SystemExit(f"round {round_index} expects step {round_index * round_steps}, found {step}")

    examples = round_examples(config, round_index)
    samples_path, teacher_path = round_paths(config, round_index)
    samples = [json.loads(line) for line in open(samples_path)]
    teacher = torch.load(teacher_path)
    prompts_per_step, micro_batch_size = train_args["prompts_per_step"], train_args["micro_batch_size"]
    kl_direction = "forward" if train_args.get("answer_source", "student") == "teacher" else "reverse"

    def forward_kl(rows):
        """Summed token KL and summed teacher log-prob of the sampled tokens for a micro-batch of sampled answers."""
        prepared = []
        for sample in rows:
            example = examples[sample["position"]]
            text = processor.apply_chat_template(example["prompt"], tokenize=False, add_generation_prompt=True, enable_thinking=False)
            inputs = processor(text=[text], images=[Image.open(COCO_DIR / example["image_file"]).convert("RGB")], return_tensors="pt")
            prepared.append(inputs)
        prompt_width = max(inputs["input_ids"].shape[1] for inputs in prepared)
        completion_width = max(len(sample["token_ids"]) for sample in rows)
        sequences = torch.full((len(rows), prompt_width + completion_width), tokenizer.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros_like(sequences)
        token_types = torch.zeros_like(sequences)
        for row, (sample, inputs) in enumerate(zip(rows, prepared)):
            prompt_ids, tokens = inputs["input_ids"][0], sample["token_ids"]
            sequences[row, prompt_width - len(prompt_ids):prompt_width] = prompt_ids
            sequences[row, prompt_width:prompt_width + len(tokens)] = torch.tensor(tokens)
            attention_mask[row, prompt_width - len(prompt_ids):prompt_width + len(tokens)] = 1
            token_types[row, prompt_width - len(prompt_ids):prompt_width] = inputs["mm_token_type_ids"][0]
        with torch.autocast(device.type, dtype=torch.bfloat16):
            logits = model(input_ids=sequences.to(device), attention_mask=attention_mask.to(device), logits_to_keep=completion_width + 1,
                           pixel_values=torch.cat([inputs["pixel_values"] for inputs in prepared]).to(device),
                           image_grid_thw=torch.cat([inputs["image_grid_thw"] for inputs in prepared]).to(device),
                           mm_token_type_ids=token_types.to(device)).logits
        kl_sum, teacher_logp_sum = 0.0, 0.0
        for row, sample in enumerate(rows):
            length = len(sample["token_ids"])
            student_logps = logits[row, :length].float().log_softmax(dim=-1)  # position j predicts answer token j
            kl_sum = kl_sum + teacher_kl(student_logps, teacher["top_ids"][sample["position"]].to(device),
                                         teacher["top_logps"][sample["position"]].to(device), kl_direction).sum()
            teacher_logp_sum += teacher["sampled_logps"][sample["position"]].sum().item()
        return kl_sum, teacher_logp_sum

    metrics_file = open(run_dir / "metrics.jsonl", "a" if step > 0 else "w")
    for round_step in range(round_steps):
        step_start = time.perf_counter()
        batch = samples[round_step * prompts_per_step:(round_step + 1) * prompts_per_step]
        scored = [sample for sample in batch if sample["position"] in teacher["top_ids"]]
        batch_tokens = sum(len(sample["token_ids"]) for sample in scored)
        loss, teacher_logp = 0.0, 0.0
        for start in range(0, len(scored), micro_batch_size):
            kl_sum, teacher_logp_sum = forward_kl(scored[start:start + micro_batch_size])
            (kl_sum / batch_tokens).backward()
            loss += kl_sum.item() / batch_tokens
            teacher_logp += teacher_logp_sum / batch_tokens
        grad_norm = clip_grad_norm_(model.parameters(), train_args["max_grad_norm"])
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        step += 1
        metrics_file.write(json.dumps({
            "step": step, "loss": loss, "teacher_logprob": teacher_logp, "grad_norm": grad_norm.item(),
            "acc@0.5": sum(sample["iou"] >= 0.5 for sample in batch) / len(batch), "mean_iou": sum(sample["iou"] for sample in batch) / len(batch),
            "scored_answers": len(scored), "completion_length": batch_tokens / max(len(scored), 1),
            "learning_rate": scheduler.get_last_lr()[0], "step_seconds": time.perf_counter() - step_start,
            "max_memory_gb": torch.cuda.max_memory_allocated() / 2**30,
        }) + "\n")
        metrics_file.flush()
        if step % 10 == 0:
            print(f"step {step}/{total_steps} kl {loss:.4f}", flush=True)
    metrics_file.close()
    if step >= total_steps:
        save_final(model, processor, run_dir)
        (run_dir / "checkpoint.pt").unlink(missing_ok=True)
    else:
        save_snapshot(model, processor, run_dir / f"step-{step}")
        save_checkpoint(run_dir, model, optimizer, scheduler, step)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--stage", choices=["sample", "score", "train"], required=True)
    parser.add_argument("--round", type=int, required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    stages = {"sample": sample_stage, "score": score_stage, "train": train_stage}
    if config["train"].get("answer_source", "student") == "teacher":
        stages["sample"] = teacher_answer_stage  # it also writes the teacher's log-probs, so run_distill.sh skips the score stage
    stages[args.stage](config, args.round)
