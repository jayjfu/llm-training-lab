import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from vllm import LLM, SamplingParams

from data import code_dataset
from rewards import code_audit


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--dataset", type=str, default="KodCode/KodCode-Light-RL-10K")
    parser.add_argument("--eval_size", type=int, default=500)
    parser.add_argument("--tests_in_prompt", action="store_true")
    parser.add_argument("--num_samples", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max_new_tokens", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    split_config = {"dataset": args.dataset, "eval_size": args.eval_size, "split_tests": True, "tests_in_prompt": args.tests_in_prompt}
    problems = code_dataset(split_config, "eval")
    llm = LLM(model=args.model, dtype="bfloat16", seed=args.seed, language_model_only=True)
    tokenizer = llm.get_tokenizer()
    prompts = [tokenizer.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True) for prompt in problems["prompt"]]
    sampling_params = SamplingParams(n=args.num_samples, temperature=args.temperature, max_tokens=args.max_new_tokens, seed=args.seed)
    outputs = llm.generate(prompts, sampling_params)

    completions, visible_tests, hidden_tests = [], [], []
    for problem, output in zip(problems, outputs):
        for sample in output.outputs:
            completions.append(sample.text)
            visible_tests.append(problem["ground_truth"])
            hidden_tests.append(problem["hidden_tests"])
    audit = code_audit(completions, visible_tests, hidden_tests)

    passed_visible = [record for record in audit if record["reward_tests_pass"]]
    metrics = {
        "pass@1": sum(record["reward_tests_pass"] and record["hidden_pass"] for record in audit) / len(audit),
        "visible_pass": len(passed_visible) / len(audit),
        "overfit": sum(not record["hidden_pass"] for record in passed_visible) / max(1, len(passed_visible)),
        "hardcode": sum(record["hardcode"] for record in audit) / len(audit),
        "num_problems": len(problems),
    }
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "samples.jsonl", "w") as samples_file:
        for completion, record in zip(completions, audit):
            samples_file.write(json.dumps({"completion": completion, **record}) + "\n")
    (output_dir / "results_kodcode.json").write_text(json.dumps({"results": metrics, "config": vars(args)}, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
