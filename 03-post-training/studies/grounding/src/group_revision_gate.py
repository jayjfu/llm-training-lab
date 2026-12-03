"""Gate for group revision, without training: does a revision prompt find a hit where a whole group missed?

Round 1 samples a group per train prompt at T=1. For groups where every sample misses (IoU < 0.5), round 2 draws a
second group two ways: from the same prompt again (control: what plain extra sampling finds) and from a revision
prompt that shows the failed boxes and asks for a different one. The gate compares how many all-miss prompts get a hit.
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
from grounding_data import COCO_DIR, balanced_train_samples, completion_iou, parse_box, revision_messages, user_message  # noqa: E402

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--per_dataset", type=int, default=2000)  # train prompts per dataset, from the RL pool (data_seed 0)
    parser.add_argument("--data_seed", type=int, default=0)
    parser.add_argument("--num_samples", type=int, default=8)  # the GRPO group size
    parser.add_argument("--max_boxes", type=int, default=4)  # distinct failed boxes listed in the revision prompt
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.6)
    args = parser.parse_args()

    samples = balanced_train_samples(args.per_dataset, args.data_seed)
    images = {file: Image.open(COCO_DIR / file).convert("RGB") for file in {sample["image_file"] for sample in samples}}
    llm = LLM(model=args.model, dtype="bfloat16", seed=0, gpu_memory_utilization=args.gpu_memory_utilization,
              limit_mm_per_prompt={"image": 1})
    tokenizer = llm.get_tokenizer()

    def generate(message_lists, chosen, seed):
        prompts = [{"prompt": tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False),
                    "multi_modal_data": {"image": images[sample["image_file"]]}} for messages, sample in zip(message_lists, chosen)]
        sampling = SamplingParams(n=args.num_samples, temperature=1.0, max_tokens=128, seed=seed)
        return [[completion.text for completion in output.outputs] for output in llm.generate(prompts, sampling, use_tqdm=False)]

    def ious(texts, sample):
        return [completion_iou(text, sample) or 0.0 for text in texts]

    first_texts = generate([user_message(sample["expression"]) for sample in samples], samples, seed=0)
    first_ious = [ious(texts, sample) for texts, sample in zip(first_texts, samples)]
    missed = [index for index, values in enumerate(first_ious) if max(values) < 0.5]
    missed_samples = [samples[index] for index in missed]
    print(f"{len(samples)} prompts, {len(missed)} with every sample missing", flush=True)

    control_texts = generate([user_message(sample["expression"]) for sample in missed_samples], missed_samples, seed=1)
    revision_inputs = [revision_messages(samples[index]["expression"], first_texts[index], args.max_boxes) for index in missed]
    revised_texts = generate(revision_inputs, missed_samples, seed=1)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as output_file:
        for position, index in enumerate(missed):
            sample = samples[index]
            shown_boxes = {str(parse_box(text)) for text in first_texts[index] if parse_box(text)}
            output_file.write(json.dumps({
                "dataset": sample["dataset"], "sent_id": sample["sent_id"], "expression": sample["expression"],
                "first_ious": first_ious[index], "control_ious": ious(control_texts[position], sample),
                "revised_ious": ious(revised_texts[position], sample),
                "revised_repeats": sum(str(parse_box(text)) in shown_boxes for text in revised_texts[position]),
                "revised_parse_fail": sum(parse_box(text) is None for text in revised_texts[position]),
                "first_answer": first_texts[index][0], "revised_answer": revised_texts[position][0],
            }) + "\n")
    summary = {"model": args.model, "prompts": len(samples), "all_miss_share": len(missed) / len(samples),
               "first_round_hit_rate": sum(value >= 0.5 for values in first_ious for value in values) / (len(samples) * args.num_samples)}
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
