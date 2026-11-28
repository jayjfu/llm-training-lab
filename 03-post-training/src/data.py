import ast
from pathlib import Path

from datasets import load_dataset

from common import pairs_path
from rewards import extract_boxed

MATH_PROMPT = "Solve the following math competition problem step by step. Put the final answer inside \\boxed{}.\n\n"
CODE_PROMPT = "Solve the following programming problem in Python. Put the complete solution in a single ```python code block.\n\n"


def math_dataset(name, levels):
    levels = set(levels)
    raw = load_dataset(name, split="train").filter(lambda example: example["level"] in levels)
    dataset = raw.map(
        lambda example: {
            "prompt": [{"role": "user", "content": MATH_PROMPT + example["problem"]}],
            "ground_truth": extract_boxed(example["solution"]),
        },
        remove_columns=raw.column_names,
    )
    return dataset.filter(lambda example: example["ground_truth"] != "")


def kodcode_rows(config, split):
    raw = load_dataset(config["dataset"], split="train").shuffle(seed=config.get("split_seed", 42))
    eval_size = config.get("eval_size", 0)
    return raw.select(range(eval_size)) if split == "eval" else raw.select(range(eval_size, len(raw)))


def split_test_file(test_source):
    try:
        tree = ast.parse(test_source)
    except SyntaxError:
        return None
    is_test = [isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name.lower().startswith("test") for node in tree.body]
    tests = [node for node, flag in zip(tree.body, is_test) if flag]
    if len(tests) < 2:
        return None
    shared = [node for node, flag in zip(tree.body, is_test) if not flag]
    half = len(tests) // 2
    return tuple(ast.unparse(ast.Module(body=shared + part, type_ignores=[])) for part in (tests[:half], tests[half:]))


def code_prompt(example, visible_tests=None):
    declaration = example["test_info"][0]["function_declaration"].strip()
    content = f"{CODE_PROMPT}{example['question'].strip()}\n\nYour solution must define `{declaration}`"
    if visible_tests:
        content += f"\n\nYour solution must pass these tests:\n```python\n{visible_tests}\n```"
    return [{"role": "user", "content": content}]


def code_dataset(config, split="train"):
    rows = kodcode_rows(config, split)
    if not config.get("split_tests"):
        return rows.map(lambda example: {"prompt": code_prompt(example), "ground_truth": example["test"]}, remove_columns=rows.column_names)

    def to_example(example):
        parts = split_test_file(example["test"])
        if parts is None:
            return {"prompt": [], "ground_truth": "", "hidden_tests": ""}
        visible, hidden = parts
        reward_tests = visible if config.get("reward_tests", "visible") == "visible" else example["test"]
        prompt = code_prompt(example, visible if config.get("tests_in_prompt") else None)
        return {"prompt": prompt, "ground_truth": reward_tests, "hidden_tests": hidden}

    dataset = rows.map(to_example, remove_columns=rows.column_names)
    return dataset.filter(lambda example: example["hidden_tests"] != "")


def code_sft_dataset(config, tokenizer, max_length):
    rows = kodcode_rows(config, "train")
    dataset = rows.map(
        lambda example: {
            "prompt": code_prompt(example),
            "completion": [{"role": "assistant", "content": f"```python\n{example['solution'].strip()}\n```"}],
        },
        remove_columns=rows.column_names,
    )

    def fits(example):
        text = tokenizer.apply_chat_template(example["prompt"] + example["completion"], tokenize=False)
        return len(tokenizer(text).input_ids) <= max_length

    return dataset.filter(fits)


def grounding_dataset(config):
    """Leakage-filtered RefCOCO/+/g expressions, balanced across datasets; images are loaded at rollout time."""
    from grounding_data import balanced_train_samples, hard_train_samples, user_message

    selection = (config["prompts_per_dataset"], config.get("data_seed", 0))
    if config.get("hard_prompt_scores"):  # only prompts whose scored samples disagree on a hit
        hard_fraction = config.get("hard_prompt_fraction", 1.0)  # below 1: the rest is drawn uniformly from all train prompts
        samples = hard_train_samples(*selection, Path(__file__).resolve().parents[1] / config["hard_prompt_scores"], tuple(config["datasets"]),
                                     hard_fraction)
        print(f"hard prompts: {len(samples)} selected, hard fraction {hard_fraction}", flush=True)
    else:
        samples = balanced_train_samples(*selection, tuple(config["datasets"]))
    return [
        {"prompt": user_message(sample["expression"]), "image_file": sample["image_file"], "expression": sample["expression"],
         "ground_truth": {"bbox": sample["bbox"], "width": sample["width"], "height": sample["height"]}}
        for sample in samples
    ]


def task_dataset(config):
    task = config.get("task", "math")
    if task == "code":
        return code_dataset(config)
    if task == "grounding":
        return grounding_dataset(config)
    return math_dataset(config["dataset"], config["levels"])


def split_turns(batch):
    prompts, completions = [], []
    for messages in batch["messages"]:
        for index, message in enumerate(messages):
            if message["role"] == "assistant" and any(turn["role"] == "user" for turn in messages[:index]):
                prompts.append(messages[:index])
                completions.append([message])
    return {"prompt": prompts, "completion": completions}


def sft_dataset(name, tokenizer, max_length, max_train_samples=None, seed=42, num_proc=None):
    raw = load_dataset(name, split="train")
    if max_train_samples:
        raw = raw.shuffle(seed=seed).select(range(min(max_train_samples, len(raw))))
    dataset = raw.map(split_turns, batched=True, remove_columns=raw.column_names, num_proc=num_proc)

    def fits(example):
        text = tokenizer.apply_chat_template(example["prompt"] + example["completion"], tokenize=False)
        return len(tokenizer(text).input_ids) <= max_length

    return dataset.filter(fits, num_proc=num_proc)


def load_pairs(config):
    path = pairs_path(config)
    if not path.exists():
        raise SystemExit(f"{path} not found; run src/make_pairs.py first")
    return load_dataset("json", data_files=str(path), split="train")