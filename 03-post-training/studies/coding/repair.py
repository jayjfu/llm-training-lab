import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from tqdm import tqdm
from vllm import LLM, SamplingParams

from data import code_dataset
from rewards import extract_code
from sandbox import pytest_output, run_tests_batch

ARMS = ["resample", "bare", "error", "tests", "placebo"]
FIX = "Return the complete fixed solution in a single ```python code block."
PLACEBO_LINES = ["- Re-read the problem statement.", "- Check the function signature.", "- Think about the expected behavior.", "- Review the overall approach."]


def feedback(arm, code, problem):
    if arm == "bare":
        return f"Your solution is incorrect. {FIX}"
    if arm == "tests":
        return f"Your solution must pass these tests:\n```python\n{problem['ground_truth']}\n```\n{FIX}"
    error = pytest_output(code, problem["ground_truth"])[-2000:]
    if arm == "error":
        return f"Your solution fails the tests. Test output:\n```\n{error}\n```\n{FIX}"
    placebo = "\n".join(PLACEBO_LINES[index % len(PLACEBO_LINES)] for index in range(max(1, error.count("\n"))))
    return f"Your solution fails the tests. Review notes:\n{placebo}\n{FIX}"


def mcnemar_p_value(better, worse):
    total = better + worse
    if total == 0:
        return 1.0
    tail = sum(comb(total, count) for count in range(min(better, worse) + 1)) / 2 ** total
    return min(1.0, 2 * tail)


def passes(result):
    return bool(result) and all(result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--dataset", type=str, default="KodCode/KodCode-Light-RL-10K")
    parser.add_argument("--eval_size", type=int, default=500)
    parser.add_argument("--arms", nargs="+", default=ARMS, choices=ARMS)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--max_new_tokens", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    problems = list(code_dataset({"dataset": args.dataset, "eval_size": args.eval_size, "split_tests": True}, "eval"))
    llm = LLM(model=args.model, dtype="bfloat16", seed=args.seed, language_model_only=True)
    tokenizer = llm.get_tokenizer()
    sampling_params = SamplingParams(temperature=args.temperature, max_tokens=args.max_new_tokens)

    def generate(conversations, use_tqdm=False):
        prompts = [tokenizer.apply_chat_template(conversation, tokenize=False, add_generation_prompt=True) for conversation in conversations]
        return [output.outputs[0].text for output in llm.generate(prompts, sampling_params, use_tqdm=use_tqdm)]

    initial = generate([problem["prompt"] for problem in problems], use_tqdm=True)
    public = run_tests_batch([extract_code(text) for text in initial], [problem["ground_truth"] for problem in problems])
    dead = [index for index, result in enumerate(public) if not passes(result)]

    unlocks, solved_rounds = {}, {}
    progress = tqdm(total=len(args.arms) * args.rounds, desc=f"repair ({len(dead)} failing problems)")
    executor = ThreadPoolExecutor(max_workers=min(32, os.cpu_count() or 1))
    for arm in args.arms:
        current = {index: initial[index] for index in dead}
        solved = {}
        for round_index in range(args.rounds):
            active = [index for index in dead if index not in solved]
            progress.set_postfix(arm=arm, round=round_index + 1, active=len(active), solved=len(solved))
            if not active:
                progress.update(1)
                continue
            if arm == "resample":
                conversations = [problems[index]["prompt"] for index in active]
            else:
                replies = executor.map(lambda index: feedback(arm, extract_code(current[index]), problems[index]), active)
                conversations = [
                    problems[index]["prompt"] + [{"role": "assistant", "content": current[index]}, {"role": "user", "content": reply}]
                    for index, reply in zip(active, replies)
                ]
            texts = generate(conversations)
            results = run_tests_batch([extract_code(text) for text in texts], [problems[index]["ground_truth"] for index in active])
            for index, text, result in zip(active, texts, results):
                current[index] = text
                if passes(result):
                    solved[index] = round_index + 1
            progress.update(1)
        hidden = run_tests_batch([extract_code(current[index]) for index in solved], [problems[index]["hidden_tests"] for index in solved])
        hidden_pass = {index: passes(result) for index, result in zip(solved, hidden)}
        unlocks[arm] = {index: hidden_pass.get(index, False) for index in dead}
        solved_rounds[arm] = solved
    progress.close()
    executor.shutdown()

    summary = {"problems": len(problems), "dead_units": len(dead), "rounds": args.rounds, "arms": {}, "pairs": {}}
    for arm in args.arms:
        count = sum(unlocks[arm].values())
        summary["arms"][arm] = {"public_solved": len(solved_rounds[arm]), "true_unlocks": count, "rate": count / max(1, len(dead))}
    for first, second in combinations(args.arms, 2):
        better = sum(unlocks[first][index] and not unlocks[second][index] for index in dead)
        worse = sum(unlocks[second][index] and not unlocks[first][index] for index in dead)
        summary["pairs"][f"{first}_vs_{second}"] = {"better": better, "worse": worse, "p_value": mcnemar_p_value(better, worse)}

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "units.jsonl", "w") as units_file:
        for index in dead:
            record = {arm: {"solved_round": solved_rounds[arm].get(index), "true_unlock": unlocks[arm][index]} for arm in args.arms}
            units_file.write(json.dumps({"problem": index, **record}) + "\n")
    (output_dir / "results_repair.json").write_text(json.dumps({"results": summary, "config": vars(args)}, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()