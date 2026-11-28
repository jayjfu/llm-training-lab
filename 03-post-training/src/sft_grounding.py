"""Supervised fine-tuning on gold boxes for RefCOCO grounding: the SFT arm of the SFT-vs-RL comparison.

The prompt is built exactly as at inference (chat template + image, thinking off) and the target is the box in the format
the model already emits, so prompt and answer tokens match what vLLM sees and generates. Loss covers only the answer.
"""
import json

import torch
from PIL import Image
from torch.nn.utils import clip_grad_norm_
from torch.optim import AdamW
from torch.utils.data import DataLoader, Subset
from transformers import AutoProcessor, get_cosine_schedule_with_warmup

from common import (CKPTS_DIR, load_checkpoint, load_model, make_run_dir, parse_args, save_checkpoint, save_final, save_snapshot,
                    truncate_log)
from grounding_data import COCO_DIR, balanced_train_samples, target_text, train_samples, user_message, val_subset

IGNORE_INDEX = -100


class GroundingCollator:
    """Image + prompt ids from the processor, answer ids from the tokenizer appended after them (as in generation)."""

    def __init__(self, processor):
        self.processor = processor
        self.tokenizer = processor.tokenizer
        self.answer_end_ids = self.tokenizer("<|im_end|>", add_special_tokens=False)["input_ids"]

    def __call__(self, samples):
        rows, pixel_values, image_grids = [], [], []
        for sample in samples:
            text = self.processor.apply_chat_template(user_message(sample["expression"]), tokenize=False,
                                                      add_generation_prompt=True, enable_thinking=False)
            image = Image.open(COCO_DIR / sample["image_file"]).convert("RGB")
            inputs = self.processor(text=[text], images=[image], return_tensors="pt")
            answer_ids = self.tokenizer(target_text(sample), add_special_tokens=False)["input_ids"] + self.answer_end_ids
            rows.append((inputs["input_ids"][0].tolist(), answer_ids, inputs["mm_token_type_ids"][0].tolist()))
            pixel_values.append(inputs["pixel_values"])
            image_grids.append(inputs["image_grid_thw"])
        width = max(len(prompt_ids) + len(answer_ids) for prompt_ids, answer_ids, _ in rows)
        input_ids = torch.full((len(rows), width), self.tokenizer.pad_token_id, dtype=torch.long)
        labels = torch.full((len(rows), width), IGNORE_INDEX, dtype=torch.long)
        attention_mask = torch.zeros((len(rows), width), dtype=torch.long)
        token_types = torch.zeros((len(rows), width), dtype=torch.long)  # answer and padding are text (0)
        for row, (prompt_ids, answer_ids, prompt_types) in enumerate(rows):
            length = len(prompt_ids) + len(answer_ids)
            input_ids[row, :length] = torch.tensor(prompt_ids + answer_ids)
            labels[row, len(prompt_ids):length] = torch.tensor(answer_ids)
            attention_mask[row, :length] = 1
            token_types[row, :len(prompt_ids)] = torch.tensor(prompt_types)
        return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels, "mm_token_type_ids": token_types,
                "pixel_values": torch.cat(pixel_values), "image_grid_thw": torch.cat(image_grids)}


def answer_loss(model, batch, device):
    """Mean cross-entropy over answer tokens, and the number of those tokens."""
    batch = {key: value.to(device) for key, value in batch.items()}
    with torch.autocast(device.type, dtype=torch.bfloat16):
        loss = model(**batch).loss
    return loss, int((batch["labels"] != IGNORE_INDEX).sum())


@torch.no_grad()
def val_loss(model, loader, device):
    model.eval()
    total, tokens = 0.0, 0
    for batch in loader:
        loss, count = answer_loss(model, batch, device)
        total += loss.item() * count
        tokens += count
    model.train()
    return total / tokens


def epoch_loader(samples, collator, train_args, epoch, skip_micro_batches):
    """This epoch's fixed shuffled order (seed + epoch), minus the micro-batches a resumed run has already trained on."""
    micro_batch_size = train_args["micro_batch_size"]
    order = torch.randperm(len(samples), generator=torch.Generator().manual_seed(train_args["seed"] + epoch)).tolist()
    order = order[: len(order) // micro_batch_size * micro_batch_size][skip_micro_batches * micro_batch_size:]
    return DataLoader(Subset(samples, order), batch_size=micro_batch_size, collate_fn=collator, num_workers=train_args["num_workers"])


def train(config, resume=False):
    train_args = config["train"]
    torch.manual_seed(train_args["seed"])
    run_dir = make_run_dir(config)
    device = torch.device("cuda")

    processor = AutoProcessor.from_pretrained(config["model"])
    model = load_model(config["model"], torch.float32).to(device)
    model.gradient_checkpointing_enable()
    lora = config.get("lora")
    if lora:  # same adapter setup as GRPO, so the SFT and RL stages are comparable
        from peft import LoraConfig, get_peft_model

        model.enable_input_require_grads()  # gradient checkpointing needs a grad path through the frozen embeddings
        model = get_peft_model(model, LoraConfig(r=lora["r"], lora_alpha=lora["alpha"], target_modules=lora.get("target_modules", "all-linear"),
                                                 bias="none", lora_dropout=0.0))
        model.print_trainable_parameters()
    model.train()

    datasets = tuple(config["datasets"])
    if config.get("prompts_per_dataset"):
        samples = balanced_train_samples(config["prompts_per_dataset"], config.get("data_seed", 0), datasets)
    else:
        samples = train_samples(datasets)  # every leakage-filtered train expression
    collator = GroundingCollator(processor)
    micro_batch_size = train_args["micro_batch_size"]
    accumulation = train_args["batch_size"] // micro_batch_size
    val_loader = DataLoader(val_subset(train_args["eval_per_dataset"], seed=0), batch_size=micro_batch_size, collate_fn=collator,
                            num_workers=train_args["num_workers"])
    steps_per_epoch = len(samples) // micro_batch_size // accumulation
    total_steps = steps_per_epoch * train_args["epochs"]
    if train_args.get("max_steps", 0) > 0:
        total_steps = min(total_steps, train_args["max_steps"])

    optimizer = AdamW([parameter for parameter in model.parameters() if parameter.requires_grad], lr=train_args["learning_rate"], weight_decay=train_args["weight_decay"])
    warmup_steps = train_args["warmup_steps"]
    if warmup_steps < 1:
        warmup_steps = int(warmup_steps * total_steps)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    print(f"{config['run_name']}: {len(samples)} expressions, {total_steps} steps of {train_args['batch_size']}", flush=True)

    step = 0
    if resume and (run_dir / "checkpoint.pt").exists():
        step = load_checkpoint(run_dir, model, optimizer, scheduler)
        for name in ("metrics.jsonl", "eval.jsonl"):
            truncate_log(run_dir / name, step)
        print(f"resumed {config['run_name']} from step {step}", flush=True)
    log_mode = "a" if step > 0 else "w"
    metrics_file = open(run_dir / "metrics.jsonl", log_mode)
    eval_file = open(run_dir / "eval.jsonl", log_mode)
    eval_steps = train_args.get("eval_steps", 0)
    save_steps = train_args.get("save_steps", 0)
    snapshot_steps = train_args.get("snapshot_steps", 0)
    if eval_steps and step == 0:
        eval_file.write(json.dumps({"step": 0, "val_loss": val_loss(model, val_loader, device)}) + "\n")
        eval_file.flush()
    micro_step, running_loss = 0, 0.0
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(step // steps_per_epoch, train_args["epochs"]):
        if step == total_steps:
            break
        for batch in epoch_loader(samples, collator, train_args, epoch, (step - epoch * steps_per_epoch) * accumulation):
            loss, _ = answer_loss(model, batch, device)
            (loss / accumulation).backward()
            running_loss += loss.item() / accumulation
            micro_step += 1
            if micro_step % accumulation:
                continue
            grad_norm = clip_grad_norm_(model.parameters(), train_args["max_grad_norm"])
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            metrics_file.write(json.dumps({"step": step, "loss": running_loss, "grad_norm": grad_norm.item(),
                                           "learning_rate": scheduler.get_last_lr()[0],
                                           "max_memory_gb": torch.cuda.max_memory_allocated() / 2**30}) + "\n")
            metrics_file.flush()
            if step % 20 == 0:
                print(f"step {step}/{total_steps} loss {running_loss:.4f}", flush=True)
            running_loss = 0.0
            if eval_steps and (step % eval_steps == 0 or step == total_steps):
                eval_file.write(json.dumps({"step": step, "val_loss": val_loss(model, val_loader, device)}) + "\n")
                eval_file.flush()
            if snapshot_steps and step % snapshot_steps == 0 and step < total_steps:
                save_snapshot(model, processor, run_dir / f"step-{step}")
            if save_steps and step % save_steps == 0 and step < total_steps:
                save_checkpoint(run_dir, model, optimizer, scheduler, step)
            if step == total_steps:
                break
    metrics_file.close()
    eval_file.close()
    save_final(model, processor, run_dir)
    (run_dir / "checkpoint.pt").unlink(missing_ok=True)


if __name__ == "__main__":
    args = parse_args()
    for config in args.configs:
        if args.resume and (CKPTS_DIR / config["run_name"] / "final").exists():
            print(f"skip {config['run_name']}: finished")
            continue
        train(config, args.resume)
