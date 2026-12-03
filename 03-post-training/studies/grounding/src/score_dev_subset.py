"""Greedy score of any model on the 4,500-expression dev subset, with per-expression IoUs saved.

Used to compare candidate teachers with the student: overall Acc@0.5, accuracy by phrase length, speed and GPU memory.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("VLLM_CACHE_ROOT", str(Path.home() / ".cache/vllm_multimodal"))  # see grounding_eval.py
from vllm import LLM, SamplingParams  # noqa: E402  (before numpy/torch, see grounding_eval.py)
import torch  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from grounding_data import COCO_DIR, completion_iou, user_message, val_subset  # noqa: E402


def length_bucket(expression):
    words = len(expression.split())
    return "short_1-3_words" if words <= 3 else "medium_4-7_words" if words <= 7 else "long_8+_words"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)  # per-expression JSON lines
    parser.add_argument("--per_dataset", type=int, default=1500)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.9)
    parser.add_argument("--max_num_seqs", type=int, default=256)  # lower for models that leave little memory for the cache
    args = parser.parse_args()

    samples = val_subset(args.per_dataset, seed=0)
    images = {file: Image.open(COCO_DIR / file).convert("RGB") for file in {sample["image_file"] for sample in samples}}
    llm = LLM(model=args.model, dtype="bfloat16", seed=0, gpu_memory_utilization=args.gpu_memory_utilization,
              limit_mm_per_prompt={"image": 1}, max_model_len=4096, max_num_seqs=args.max_num_seqs)
    tokenizer = llm.get_tokenizer()
    prompts = [{"prompt": tokenizer.apply_chat_template(user_message(sample["expression"]), tokenize=False, add_generation_prompt=True,
                                                        enable_thinking=False),
                "multi_modal_data": {"image": images[sample["image_file"]]}} for sample in samples]
    start = time.perf_counter()
    outputs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=128), use_tqdm=False)
    seconds = time.perf_counter() - start

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    buckets, per_dataset = {}, {}
    with open(output_path, "w") as output_file:
        for sample, output in zip(samples, outputs):
            text = output.outputs[0].text
            iou = completion_iou(text, sample)
            record = {"dataset": sample["dataset"], "sent_id": sample["sent_id"], "expression": sample["expression"],
                      "iou": iou or 0.0, "parse_fail": iou is None, "completion": text}
            output_file.write(json.dumps(record) + "\n")
            buckets.setdefault(length_bucket(sample["expression"]), []).append(record["iou"] >= 0.5)
            per_dataset.setdefault(sample["dataset"], []).append(record["iou"] >= 0.5)
    share = lambda hits: round(100 * sum(hits) / len(hits), 2)
    try:
        free_bytes, total_bytes = torch.cuda.mem_get_info()
    except RuntimeError:  # the engine left no room for a second CUDA context
        free_bytes, total_bytes = 0, 0
    print(json.dumps({
        "model": args.model, "acc@0.5": round(sum(share(hits) for hits in per_dataset.values()) / len(per_dataset), 2),
        **{name: share(hits) for name, hits in sorted(buckets.items())}, **{name: share(hits) for name, hits in per_dataset.items()},
        "seconds": round(seconds, 1), "expressions_per_second": round(len(samples) / seconds, 1),
        "gpu_memory_used_gb": round((total_bytes - free_bytes) / 2**30, 1),
    }))


if __name__ == "__main__":
    main()
