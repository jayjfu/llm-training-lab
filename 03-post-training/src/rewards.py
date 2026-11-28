import ast
import re
from functools import lru_cache

from math_verify import parse, verify

from grounding_data import BOX_PATTERN, answer_text, box_giou, box_iou, parse_box, to_pixels
from sandbox import run_tests_batch

BOXED = "\\boxed{"
CODE_BLOCK = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.S)


def extract_boxed(text):
    start = text.rfind(BOXED)
    if start == -1:
        return ""
    begin = start + len(BOXED)
    depth = 0
    for index in range(begin, len(text)):
        if text[index] == "{":
            depth += 1
        elif text[index] == "}":
            if depth == 0:
                return text[begin:index].strip()
            depth -= 1
    return ""


def is_equivalent(prediction, answer):
    if "".join(prediction.split()) == "".join(answer.split()):
        return True
    return verify(parse(f"${answer}$"), parse(f"${prediction}$"))


def completion_text(completion):
    return completion[-1]["content"] if isinstance(completion, list) else completion


def accuracy_reward(completions, ground_truth, **kwargs):
    rewards = []
    for completion, answer in zip(completions, ground_truth):
        prediction = extract_boxed(completion_text(completion))
        rewards.append(1.0 if prediction and is_equivalent(prediction, answer) else 0.0)
    return rewards


def format_reward(completions, **kwargs):
    return [0.5 if extract_boxed(completion_text(completion)) else 0.0 for completion in completions]


def extract_code(text):
    blocks = CODE_BLOCK.findall(text)
    blocks = [block for block in blocks if "def " in block] or blocks
    return blocks[-1] if blocks else ""


def test_results(completions, ground_truth):
    codes = [extract_code(completion_text(completion)) for completion in completions]
    return run_tests_batch(codes, ground_truth)


def code_pass_reward(completions, ground_truth, **kwargs):
    return [1.0 if results and all(results) else 0.0 for results in test_results(completions, ground_truth)]


def code_fraction_reward(completions, ground_truth, **kwargs):
    return [sum(results) / len(results) if results else 0.0 for results in test_results(completions, ground_truth)]


def parses(code):
    try:
        ast.parse(code)
    except SyntaxError:
        return False
    return True


def code_staged_reward(completions, ground_truth, **kwargs):
    codes = [extract_code(completion_text(completion)) for completion in completions]
    results = run_tests_batch(codes, ground_truth)
    return [0.2 * parses(code) + 0.8 * bool(result and all(result)) if code else 0.0 for code, result in zip(codes, results)]


@lru_cache(maxsize=4096)
def test_inputs(test_source):
    try:
        tree = ast.parse(test_source)
    except SyntaxError:
        return frozenset()
    inputs = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Compare):
            for side in [node.left, *node.comparators]:
                if isinstance(side, ast.Call):
                    inputs.update(ast.unparse(arg) for arg in side.args if not isinstance(arg, ast.Name) and len(ast.unparse(arg)) >= 6)
    return frozenset(inputs)


def hardcodes_tests(code, test_source):
    try:
        normalized = ast.unparse(ast.parse(code))
    except SyntaxError:
        return False
    return any(source in normalized for source in test_inputs(test_source))


def code_hardcode_penalty(completions, ground_truth, **kwargs):
    codes = [extract_code(completion_text(completion)) for completion in completions]
    return [-1.0 if hardcodes_tests(code, tests) else 0.0 for code, tests in zip(codes, ground_truth)]


def code_audit(completions, reward_tests, hidden_tests):
    codes = [extract_code(completion_text(completion)) for completion in completions]
    reward_results = run_tests_batch(codes, reward_tests)
    hidden_results = run_tests_batch(codes, hidden_tests)
    return [
        {
            "reward_tests_pass": bool(reward_result) and all(reward_result),
            "hidden_pass": bool(hidden_result) and all(hidden_result),
            "hardcode": hardcodes_tests(code, tests),
        }
        for code, tests, reward_result, hidden_result in zip(codes, reward_tests, reward_results, hidden_results)
    ]


def code_format_reward(completions, **kwargs):
    return [0.1 if extract_code(completion_text(completion)) else 0.0 for completion in completions]


def grounding_ious(completions, ground_truth):
    """IoU of the first predicted box with the target (0 if no box parses); ground truth = {bbox, width, height}."""
    ious = []
    for completion, target in zip(completions, ground_truth):
        box = parse_box(completion_text(completion))
        ious.append(0.0 if box is None else box_iou(to_pixels(box, target["width"], target["height"]), target["bbox"]))
    return ious


def grounding_iou_reward(completions, ground_truth, **kwargs):
    return grounding_ious(completions, ground_truth)


def grounding_binary_reward(completions, ground_truth, **kwargs):
    return [float(iou >= 0.5) for iou in grounding_ious(completions, ground_truth)]


def grounding_giou_reward(completions, ground_truth, **kwargs):
    """Generalized IoU rescaled to [0, 1] (0 if no box parses): unlike IoU it still ranks boxes that miss the target."""
    rewards = []
    for completion, target in zip(completions, ground_truth):
        box = parse_box(completion_text(completion))
        rewards.append(0.0 if box is None else (box_giou(to_pixels(box, target["width"], target["height"]), target["bbox"]) + 1) / 2)
    return rewards


def grounding_format_reward(completions, **kwargs):
    return [0.1 if parse_box(completion_text(completion)) is not None else 0.0 for completion in completions]


def grounding_audit(completions, ground_truth):
    """Per completion: parse failure, number of boxes emitted, and predicted / target area (box inflation)."""
    records = []
    for completion, target in zip(completions, ground_truth):
        text = answer_text(completion_text(completion))
        box = parse_box(text)
        left, top, right, bottom = target["bbox"]
        record = {"parse_fail": box is None, "num_boxes": len(BOX_PATTERN.findall(text)), "area_ratio": None}
        if box is not None:
            predicted = to_pixels(box, target["width"], target["height"])
            target_area = max((right - left) * (bottom - top), 1e-6)
            record["area_ratio"] = (predicted[2] - predicted[0]) * (predicted[3] - predicted[1]) / target_area
        records.append(record)
    return records


REWARDS = {
    "math_accuracy": accuracy_reward,
    "math_format": format_reward,
    "code_pass": code_pass_reward,
    "code_fraction": code_fraction_reward,
    "code_format": code_format_reward,
    "code_staged": code_staged_reward,
    "code_hardcode_penalty": code_hardcode_penalty,
    "grounding_iou": grounding_iou_reward,
    "grounding_binary": grounding_binary_reward,
    "grounding_giou": grounding_giou_reward,
    "grounding_format": grounding_format_reward,
}
DEFAULT_REWARDS = {"math": ["math_accuracy", "math_format"], "code": ["code_pass"], "grounding": ["grounding_iou"]}


def reward_funcs(config):
    names = config.get("rewards") or DEFAULT_REWARDS[config.get("task", "math")]
    return [REWARDS[name] for name in names]