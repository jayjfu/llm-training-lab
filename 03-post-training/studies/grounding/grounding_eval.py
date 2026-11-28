"""Acc@0.5 on the 8 standard RefCOCO / RefCOCO+ / RefCOCOg splits; headline = average of the 3 per-dataset means."""
import argparse
import json
import os
import random
import sys
from pathlib import Path

# vLLM 0.29 AOT-compile cache ignores multimodal_config, so a text-only engine (grpo.py) and this multimodal one share a
# cached graph and the multimodal one crashes at startup; keep a separate cache root for multimodal runs
os.environ.setdefault("VLLM_CACHE_ROOT", str(Path.home() / ".cache/vllm_multimodal"))
# import vLLM before numpy/torch (via grounding_data): MKL would otherwise set MKL_THREADING_LAYER=INTEL, which breaks
# vLLM's model-inspection subprocess
from vllm import LLM, SamplingParams  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from grounding_data import COCO_DIR, EVAL_SPLITS, completion_iou, eval_samples, parse_box, to_pixels, user_message  # noqa: E402

SIZE_BUCKETS = [("small_<5%", 0.05), ("medium_5-20%", 0.2), ("large_>20%", float("inf"))]  # box area / image area; COCO pixel
# thresholds (32^2, 96^2) put almost every RefCOCO object in "large"
LENGTH_BUCKETS = [("short_1-3_words", 3), ("medium_4-7_words", 7), ("long_8+_words", float("inf"))]


def box_area_fraction(sample):
    left, top, right, bottom = sample["bbox"]
    return (right - left) * (bottom - top) / (sample["width"] * sample["height"])


def bucket(value, buckets):
    return next(name for name, limit in buckets if value <= limit)


def summarize(records):
    count = len(records)
    summary = {
        "acc@0.5": sum(record["iou"] >= 0.5 for record in records) / count,
        "mean_iou": sum(record["iou"] for record in records) / count,
        "parse_fail": sum(record["parse_fail"] for record in records) / count,
        "mean_completion_tokens": sum(record["num_tokens"] for record in records) / count,
        "num_samples": count,
    }
    hits_per_expression = {}
    for record in records:
        hits_per_expression.setdefault(record["index"], []).append(record["iou"] >= 0.5)
    if len(hits_per_expression) < count:  # several samples per expression: is the answer reachable at all?
        num_samples = count // len(hits_per_expression)
        summary[f"pass@{num_samples}"] = sum(any(hits) for hits in hits_per_expression.values()) / len(hits_per_expression)
        summary[f"all_{num_samples}_correct"] = sum(all(hits) for hits in hits_per_expression.values()) / len(hits_per_expression)
    return summary


def save_overlays(records, samples, output_dir, per_kind):
    overlay_dir = output_dir / "overlays"
    overlay_dir.mkdir(exist_ok=True)
    for kind, chosen in [("hit", [r for r in records if r["iou"] >= 0.5]), ("miss", [r for r in records if r["iou"] < 0.5])]:
        for record in random.Random(0).sample(chosen, min(per_kind, len(chosen))):
            sample = samples[record["index"]]
            image = Image.open(COCO_DIR / sample["image_file"]).convert("RGB")
            draw = ImageDraw.Draw(image)
            draw.rectangle(sample["bbox"], outline="lime", width=3)  # target
            box = parse_box(record["completion"])
            if box is not None:
                draw.rectangle(to_pixels(box, sample["width"], sample["height"]), outline="red", width=3)  # prediction
            draw.rectangle([0, 0, image.width, 18], fill="black")
            draw.text((4, 3), f"{sample['expression']} | IoU {record['iou']:.2f}", fill="white")
            image.save(overlay_dir / f"{kind}_{sample['dataset']}_{sample['split']}_{sample['sent_id']}.jpg")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)  # results/<run>/grounding (greedy) or grounding_sampled
    parser.add_argument("--splits", nargs="+", default=[f"{dataset}/{split}" for dataset, splits in EVAL_SPLITS.items() for split in splits])
    parser.add_argument("--num_samples", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--thinking", action="store_true")
    parser.add_argument("--max_new_tokens", type=int, default=None)  # default: 128, or 2048 with --thinking
    parser.add_argument("--max_objects_per_split", type=int, default=0)  # 0 = full split (debugging only)
    parser.add_argument("--overlays_per_kind", type=int, default=30)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.6)
    parser.add_argument("--max_num_seqs", type=int, default=None)  # lower for large models that leave little memory for vLLM's cache
    parser.add_argument("--max_model_len", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    max_new_tokens = args.max_new_tokens or (2048 if args.thinking else 128)
    if args.temperature == 0.0 and args.num_samples > 1:
        raise SystemExit("--num_samples > 1 needs --temperature > 0")

    llm = LLM(model=args.model, dtype="bfloat16", seed=args.seed, gpu_memory_utilization=args.gpu_memory_utilization,
              limit_mm_per_prompt={"image": 1},
              **{name: value for name, value in [("max_num_seqs", args.max_num_seqs), ("max_model_len", args.max_model_len)] if value})
    tokenizer = llm.get_tokenizer()
    sampling = SamplingParams(n=args.num_samples, temperature=args.temperature, max_tokens=max_new_tokens, seed=args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    samples, records = [], []
    for name in args.splits:
        dataset, split = name.split("/")
        split_samples = eval_samples(dataset, split)
        if args.max_objects_per_split:
            kept = set(sorted({sample["ann_id"] for sample in split_samples})[: args.max_objects_per_split])
            split_samples = [sample for sample in split_samples if sample["ann_id"] in kept]
        images = {file: Image.open(COCO_DIR / file).convert("RGB") for file in {sample["image_file"] for sample in split_samples}}
        prompts = [{
            "prompt": tokenizer.apply_chat_template(user_message(sample["expression"]), tokenize=False, add_generation_prompt=True,
                                                    enable_thinking=args.thinking),
            "multi_modal_data": {"image": images[sample["image_file"]]},
        } for sample in split_samples]
        outputs = llm.generate(prompts, sampling)
        for sample, output in zip(split_samples, outputs):
            for completion in output.outputs:
                overlap = completion_iou(completion.text, sample)
                records.append({"index": len(samples), "dataset": dataset, "split": split, "sent_id": sample["sent_id"],
                                "expression": sample["expression"], "completion": completion.text,
                                "iou": overlap or 0.0, "parse_fail": overlap is None, "num_tokens": len(completion.token_ids),
                                "size": bucket(box_area_fraction(sample), SIZE_BUCKETS),
                                "length": bucket(len(sample["expression"].split()), LENGTH_BUCKETS)})
            samples.append(sample)
        del images
        print(name, json.dumps(summarize([record for record in records if record["dataset"] == dataset and record["split"] == split])), flush=True)

    results = {f"grounding_{dataset}_{split}": summarize([r for r in records if r["dataset"] == dataset and r["split"] == split])
               for dataset, split in (name.split("/") for name in args.splits)}
    per_dataset = {}
    for dataset, splits in EVAL_SPLITS.items():
        evaluated = [f"grounding_{dataset}_{split}" for split in splits if f"grounding_{dataset}_{split}" in results]
        if len(evaluated) == len(splits):  # a dataset mean only when all of its standard splits ran
            per_dataset[dataset] = sum(results[key]["acc@0.5"] for key in evaluated) / len(evaluated)
    results["grounding"] = dict(per_dataset)
    if len(per_dataset) == len(EVAL_SPLITS):
        results["grounding"]["average_of_3"] = sum(per_dataset.values()) / len(per_dataset)
    results["grounding_by_size"] = {name: summarize([r for r in records if r["size"] == name]) for name, _ in SIZE_BUCKETS
                                    if any(r["size"] == name for r in records)}
    results["grounding_by_length"] = {name: summarize([r for r in records if r["length"] == name]) for name, _ in LENGTH_BUCKETS
                                      if any(r["length"] == name for r in records)}

    with open(output_dir / "samples.jsonl", "w") as samples_file:
        for record in records:
            samples_file.write(json.dumps({key: value for key, value in record.items() if key != "index"}) + "\n")
    (output_dir / "results_grounding.json").write_text(json.dumps({"results": results, "config": vars(args)}, indent=2))
    if args.overlays_per_kind:
        save_overlays(records, samples, output_dir, args.overlays_per_kind)
    print(json.dumps(results["grounding"], indent=2))


if __name__ == "__main__":
    main()
