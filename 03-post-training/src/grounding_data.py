"""RefCOCO / RefCOCO+ / RefCOCOg data: jxu124 annotations + COCO train2014 images, one sample per expression."""
import json
import random
import re
from functools import lru_cache

from datasets import load_dataset

from common import DATA_DIR

COCO_DIR = DATA_DIR / "coco/train2014"
REPOS = {"refcoco": "jxu124/refcoco", "refcoco_plus": "jxu124/refcocoplus", "refcocog": "jxu124/refcocog"}
# standard unc (RefCOCO, RefCOCO+) and umd (RefCOCOg) splits -> jxu124 split names ("test" holds testA)
EVAL_SPLITS = {
    "refcoco": {"val": "validation", "testA": "test", "testB": "testB"},
    "refcoco_plus": {"val": "validation", "testA": "test", "testB": "testB"},
    "refcocog": {"val": "validation", "test": "test"},
}
PROMPT = 'Locate "{expression}" in the image and output its bbox coordinates in JSON format.'
NUMBER = r"\s*(-?\d+(?:\.\d+)?)\s*"
BOX_PATTERN = re.compile(r"\[" + ",".join([NUMBER] * 4) + r"\]")
THINK_END = "</think>"


def answer_text(text):
    """The part after the reasoning. The chat template puts the opening <think> in the prompt, so a completion holds only
    the closing tag; matching a full <think>...</think> pair would leave the reasoning (and any box it mentions) in."""
    return text.rsplit(THINK_END, 1)[-1]


@lru_cache(maxsize=None)
def load_repo(dataset):
    return load_dataset(REPOS[dataset])


def object_samples(rows, dataset, split):
    samples = []
    for row in rows:
        image_info = json.loads(row["raw_image_info"])
        for sentence in row["sentences"]:
            samples.append({
                "dataset": dataset, "split": split, "ann_id": row["ann_id"], "ref_id": row["ref_id"], "sent_id": sentence["sent_id"],
                "image_id": row["image_id"], "image_file": image_info["file_name"], "width": image_info["width"],
                "height": image_info["height"], "category_id": row["category_id"],
                # raw = the annotator's text (casing, punctuation) as used by lmms-eval; sent is lowercased and stripped
                "expression": sentence["raw"].strip(), "bbox": list(row["bbox"]),  # xyxy, original pixels
            })
    return samples


def eval_samples(dataset, split):
    rows = load_repo(dataset)[EVAL_SPLITS[dataset][split]].remove_columns(["raw_anns", "raw_sentences"])
    return object_samples(rows, dataset, split)


@lru_cache(maxsize=None)
def eval_image_ids():
    return frozenset(image_id for dataset, splits in EVAL_SPLITS.items() for split in splits.values()
                     for image_id in load_repo(dataset)[split]["image_id"])


def train_samples(datasets=tuple(REPOS)):
    """Train expressions whose image appears in no eval split of any of the three datasets (cross-dataset leakage)."""
    blocked = eval_image_ids()
    samples = []
    for dataset in datasets:
        rows = load_repo(dataset)["train"].remove_columns(["raw_anns", "raw_sentences"])
        rows = rows.filter(lambda image_id: image_id not in blocked, input_columns="image_id")
        samples.extend(object_samples(rows, dataset, "train"))
    return samples


def balanced_train_samples(prompts_per_dataset, seed, datasets=tuple(REPOS)):
    """Equal number of leakage-filtered train expressions from each dataset (RefCOCOg has ~2/3 the expressions)."""
    samples = train_samples(datasets)
    rng = random.Random(seed)
    chosen = []
    for dataset in datasets:
        pool = [sample for sample in samples if sample["dataset"] == dataset]
        chosen.extend(rng.sample(pool, min(prompts_per_dataset, len(pool))))
    rng.shuffle(chosen)
    return chosen


def hard_train_samples(prompts_per_dataset, seed, scores_path, datasets=tuple(REPOS), hard_fraction=1.0):
    """Like balanced_train_samples, but only prompts whose scored samples disagree on a hit: at least one sampled box
    with IoU >= 0.5 and at least one below (scores from studies/grounding/src/score_train_pool.py).
    hard_fraction < 1 fills the rest of each dataset's share with uniformly drawn train prompts (mixed sampling)."""
    disagree = set()
    for line in open(scores_path):
        record = json.loads(line)
        if min(record["ious"]) < 0.5 <= max(record["ious"]):
            disagree.add((record["dataset"], record["sent_id"]))
    samples = train_samples(datasets)
    rng = random.Random(seed)
    chosen = []
    for dataset in datasets:
        pool = [sample for sample in samples if sample["dataset"] == dataset]
        hard_pool = [sample for sample in pool if (sample["dataset"], sample["sent_id"]) in disagree]
        hard_chosen = rng.sample(hard_pool, min(round(prompts_per_dataset * hard_fraction), len(hard_pool)))
        chosen.extend(hard_chosen)
        if hard_fraction < 1.0:
            taken = {sample["sent_id"] for sample in hard_chosen}
            uniform_pool = [sample for sample in pool if sample["sent_id"] not in taken]
            chosen.extend(rng.sample(uniform_pool, min(prompts_per_dataset - len(hard_chosen), len(uniform_pool))))
    rng.shuffle(chosen)
    return chosen


def val_subset(per_dataset, seed):
    """Fixed expressions from each dataset's val split, for evals during training (test splits stay untouched).
    per_dataset = 0 takes every val expression (the full dev set)."""
    rng = random.Random(seed)
    chosen = []
    for dataset in REPOS:
        pool = eval_samples(dataset, "val")
        chosen.extend(pool if per_dataset == 0 else rng.sample(pool, min(per_dataset, len(pool))))
    return chosen


def user_message(expression):
    return [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT.format(expression=expression)}]}]


REVISION = ('That box is wrong. These boxes are all wrong: {boxes}. Look at the image again, locate "{expression}" '
            "and output a different bbox in JSON format.")


def revision_messages(expression, failed_texts, max_boxes=4):
    """Group revision prompt: the original turn, the most common failed answer as the assistant turn, then a request
    for a different box that lists up to max_boxes distinct failed boxes."""
    from collections import Counter

    counts = Counter(text for text in failed_texts if parse_box(text))
    if not counts:  # nothing parsed: show the first raw answer and no box list
        follow_up = "That answer is wrong. " + PROMPT.format(expression=expression)
        return user_message(expression) + [{"role": "assistant", "content": failed_texts[0]},
                                           {"role": "user", "content": [{"type": "text", "text": follow_up}]}]
    common = [text for text, _ in counts.most_common()]
    boxes = list(dict.fromkeys(str([int(value) for value in parse_box(text)]) for text in common))[:max_boxes]
    follow_up = REVISION.format(boxes=", ".join(boxes), expression=expression)
    return user_message(expression) + [{"role": "assistant", "content": common[0]},
                                       {"role": "user", "content": [{"type": "text", "text": follow_up}]}]


def to_relative(bbox, width, height):
    """Pixel xyxy -> integer 0-1000 coordinates, the Qwen3.5 grounding convention."""
    scale = [1000 / width, 1000 / height, 1000 / width, 1000 / height]
    return [min(1000, max(0, round(value * factor))) for value, factor in zip(bbox, scale)]


def target_text(sample):
    """Assistant answer in the format the model already emits (used for SFT)."""
    box = to_relative(sample["bbox"], sample["width"], sample["height"])
    return "```json\n[\n\t" + json.dumps({"bbox_2d": box, "label": sample["expression"]}) + "\n]\n```"


def parse_box(text):
    """First [a, b, c, d] after any thinking block; a bare 'first four numbers' would read the 2 in bbox_2d."""
    match = BOX_PATTERN.search(answer_text(text))
    return [float(value) for value in match.groups()] if match else None


def to_pixels(box, width, height):
    left, right = sorted((box[0], box[2]))
    top, bottom = sorted((box[1], box[3]))
    return [left * width / 1000, top * height / 1000, right * width / 1000, bottom * height / 1000]


def box_iou(box_a, box_b):
    left, top = max(box_a[0], box_b[0]), max(box_a[1], box_b[1])
    right, bottom = min(box_a[2], box_b[2]), min(box_a[3], box_b[3])
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    return intersection / (area_a + area_b - intersection) if intersection > 0 else 0.0


def box_giou(box_a, box_b):
    """Generalized IoU in [-1, 1]: IoU minus the share of the enclosing box that neither box covers, so disjoint boxes
    still score higher the closer they are."""
    left, top = max(box_a[0], box_b[0]), max(box_a[1], box_b[1])
    right, bottom = min(box_a[2], box_b[2]), min(box_a[3], box_b[3])
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    union = area_a + area_b - intersection
    enclosing = (max(box_a[2], box_b[2]) - min(box_a[0], box_b[0])) * (max(box_a[3], box_b[3]) - min(box_a[1], box_b[1]))
    if union <= 0 or enclosing <= 0:
        return -1.0
    return intersection / union - (enclosing - union) / enclosing


def completion_iou(text, sample):
    box = parse_box(text)
    return None if box is None else box_iou(to_pixels(box, sample["width"], sample["height"]), sample["bbox"])
