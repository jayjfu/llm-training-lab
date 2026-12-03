"""Can a teacher model take GRPO-style LoRA updates on this GPU? Measures the training half only (no vLLM engine).

Loads the model in bfloat16 with the GRPO LoRA setup, then runs update passes (forward + backward) on gold answers of
RL-pool prompts at several micro-batch sizes, plus one pass without gradients and with the adapter off (the KL reference).
Reports peak GPU memory and seconds per sequence. A GRPO step has prompts_per_step * num_generations = 128 sequences.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch  # noqa: E402
from peft import LoraConfig, get_peft_model  # noqa: E402
from PIL import Image  # noqa: E402
from transformers import AutoModelForImageTextToText, AutoProcessor  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from grounding_data import COCO_DIR, balanced_train_samples, target_text, user_message  # noqa: E402


def micro_batch(processor, samples):
    """Left-padded prompt + gold answer for each sample, as in the GRPO update."""
    tokenizer = processor.tokenizer
    prepared, answers = [], []
    for sample in samples:
        text = processor.apply_chat_template(user_message(sample["expression"]), tokenize=False, add_generation_prompt=True, enable_thinking=False)
        prepared.append(processor(text=[text], images=[Image.open(COCO_DIR / sample["image_file"]).convert("RGB")], return_tensors="pt"))
        answers.append(tokenizer(target_text(sample) + "<|im_end|>", add_special_tokens=False)["input_ids"])
    prompt_width = max(inputs["input_ids"].shape[1] for inputs in prepared)
    completion_width = max(len(answer) for answer in answers)
    sequences = torch.full((len(samples), prompt_width + completion_width), tokenizer.pad_token_id, dtype=torch.long)
    attention_mask, token_types = torch.zeros_like(sequences), torch.zeros_like(sequences)
    for row, (inputs, answer) in enumerate(zip(prepared, answers)):
        prompt_ids = inputs["input_ids"][0]
        sequences[row, prompt_width - len(prompt_ids):prompt_width] = prompt_ids
        sequences[row, prompt_width:prompt_width + len(answer)] = torch.tensor(answer)
        attention_mask[row, prompt_width - len(prompt_ids):prompt_width + len(answer)] = 1
        token_types[row, prompt_width - len(prompt_ids):prompt_width] = inputs["mm_token_type_ids"][0]
    return {"input_ids": sequences, "attention_mask": attention_mask, "mm_token_type_ids": token_types,
            "pixel_values": torch.cat([inputs["pixel_values"] for inputs in prepared]),
            "image_grid_thw": torch.cat([inputs["image_grid_thw"] for inputs in prepared])}, prompt_width, completion_width


def answer_logprob(model, batch, prompt_width, completion_width, device):
    with torch.autocast(device.type, dtype=torch.bfloat16):
        logits = model(**{name: value.to(device) for name, value in batch.items()}, logits_to_keep=completion_width + 1).logits
    logps = logits[:, :-1].float().log_softmax(dim=-1)
    targets = batch["input_ids"][:, prompt_width:].to(device)
    mask = batch["attention_mask"][:, prompt_width:].to(device)
    return (logps.gather(-1, targets.unsqueeze(-1)).squeeze(-1) * mask).sum() / mask.sum()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--micro_batch_sizes", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--passes", type=int, default=3)  # timed update passes per micro-batch size
    args = parser.parse_args()
    device = torch.device("cuda")
    report = {"model": args.model}

    processor = AutoProcessor.from_pretrained(args.model)
    model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16).to(device)
    report["weights_gb"] = round(torch.cuda.memory_allocated() / 2**30, 1)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=64, lora_alpha=128, target_modules="all-linear", bias="none", lora_dropout=0.0))
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    report["trainable_million"] = round(sum(parameter.numel() for parameter in trainable) / 1e6, 1)
    report["lora_dtype"] = str(trainable[0].dtype)
    report["weights_with_lora_gb"] = round(torch.cuda.memory_allocated() / 2**30, 1)
    optimizer = torch.optim.AdamW(trainable, lr=1e-5)
    model.train()

    samples = balanced_train_samples(6000, 0)
    cursor = 0
    for size in args.micro_batch_sizes:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            seconds = []
            for pass_index in range(args.passes + 1):  # the first pass warms up and is not timed
                batch, prompt_width, completion_width = micro_batch(processor, samples[cursor:cursor + size])
                cursor += size
                torch.cuda.synchronize()
                start = time.perf_counter()
                with torch.no_grad(), model.disable_adapter():  # the KL reference: the same weights with the adapter off
                    answer_logprob(model, batch, prompt_width, completion_width, device)
                loss = -answer_logprob(model, batch, prompt_width, completion_width, device)
                loss.backward()
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                torch.cuda.synchronize()
                if pass_index:
                    seconds.append(time.perf_counter() - start)
            per_sequence = sum(seconds) / len(seconds) / size
            report[f"micro_batch_{size}"] = {"peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1),
                                             "seconds_per_sequence": round(per_sequence, 3),
                                             "update_seconds_per_128_sequences": round(128 * per_sequence, 1), "loss": round(loss.item(), 3)}
        except torch.OutOfMemoryError:
            optimizer.zero_grad(set_to_none=True)
            report[f"micro_batch_{size}"] = "out of memory"
            break
    print(json.dumps(report))


if __name__ == "__main__":
    main()
