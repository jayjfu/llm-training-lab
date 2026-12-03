"""Score a pool of train prompts with a model: several sampled boxes per prompt and their IoUs.

The scores pick the training prompts of the hard-prompt runs (grounding_data.hard_train_samples): prompts whose samples
disagree on a hit carry the most signal for GRPO. Output: one JSON line per prompt with dataset, sent_id and ious.
"""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("VLLM_CACHE_ROOT", str(Path.home() / ".cache/vllm_multimodal"))  # see grounding_eval.py
from vllm import LLM, SamplingParams  # noqa: E402  (before numpy/torch, see grounding_eval.py)
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from grounding_data import COCO_DIR, balanced_train_samples, completion_iou, user_message  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--per_dataset", type=int, default=15000)  # leakage-filtered train prompts scored per dataset
    parser.add_argument("--data_seed", type=int, default=0)
    parser.add_argument("--num_samples", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=1.0)  # the rollout temperature
    parser.add_argument("--chunk_size", type=int, default=5000)  # prompts per generate call (bounds the images held in memory)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.6)
    args = parser.parse_args()

    samples = balanced_train_samples(args.per_dataset, args.data_seed)
    llm = LLM(model=args.model, dtype="bfloat16", seed=0, gpu_memory_utilization=args.gpu_memory_utilization,
              limit_mm_per_prompt={"image": 1})
    tokenizer = llm.get_tokenizer()
    sampling = SamplingParams(n=args.num_samples, temperature=args.temperature, max_tokens=128, seed=0)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as output_file:
        for start in range(0, len(samples), args.chunk_size):
            chunk = samples[start:start + args.chunk_size]
            images = {file: Image.open(COCO_DIR / file).convert("RGB") for file in {sample["image_file"] for sample in chunk}}
            prompts = [{
                "prompt": tokenizer.apply_chat_template(user_message(sample["expression"]), tokenize=False,
                                                        add_generation_prompt=True, enable_thinking=False),
                "multi_modal_data": {"image": images[sample["image_file"]]},
            } for sample in chunk]
            for sample, output in zip(chunk, llm.generate(prompts, sampling, use_tqdm=False)):
                ious = [completion_iou(completion.text, sample) or 0.0 for completion in output.outputs]
                output_file.write(json.dumps({"dataset": sample["dataset"], "sent_id": sample["sent_id"], "ious": ious}) + "\n")
            output_file.flush()
            print(f"scored {min(start + args.chunk_size, len(samples))}/{len(samples)}", flush=True)


if __name__ == "__main__":
    main()
