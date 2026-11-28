# Coding Study

What breaks when a small model learns to code with RL, and what fixes it. The main model is Qwen3.5-0.8B after SFT (`sft_full_lr2e5`). One larger model checks the main findings.

## Setup
- Data: KodCode-Light-RL-10K (CC BY-NC 4.0). After a fixed shuffle, the first 500 problems are held out for eval.
- Training: GRPO with vLLM rollouts, 1,000 steps per run. Shared settings are in `configs/_base.yaml`.
- Eval: HumanEval+ and MBPP+ through `scripts/eval_leaderboard.sh`, and held-out KodCode through `kodcode_eval.py`.
- Test split: the reward hacking and self-repair experiments split each problem's tests in half, into visible and hidden tests. Problems with fewer than 2 tests are dropped.

## Experiments
| Experiment | Question | Runs |
|---|---|---|
| Reward design | Which code reward teaches best? | `coding_reward_pass`, `coding_reward_fraction`, `coding_reward_staged`, `coding_reward_pass_format` |
| Reward hacking | Does a reward on visible tests teach overfitting, and what stops it? | `coding_hacking_visible`, `coding_hacking_visible_kl`, `coding_hacking_visible_detector`, `coding_hacking_all_tests` |
| Self-repair | Does feedback beat plain resampling at the same budget? | `repair.py` (inference only) |
| Method comparison | How do SFT, DPO and GRPO compare on the same data? | `coding_methods_sft`, `coding_methods_dpo`, `coding_reward_pass` |

Rewards:
- `code_pass`: 1 if all tests pass.
- `code_fraction`: share of tests passed.
- `code_staged`: 0.2 if the code parses, plus 0.8 if all tests pass.
- `code_format`: 0.1 for a code block.
- `code_hardcode_penalty`: -1 if the code contains a literal input from the tests. This is a heuristic.

Reward hacking:
- `coding_hacking_visible` shows the visible tests in the prompt and rewards only them.
- The mitigations are a stronger KL penalty (`beta: 0.2`), the hardcode penalty, and rewarding all tests (`coding_hacking_all_tests`).
- `metrics.jsonl` logs `reward_tests_pass`, `hidden_pass`, `overfit` and `hardcode`. `overfit` is the share of reward-test passes that fail the hidden tests.

Self-repair:
- The arms are `resample` (prompt only), `bare` ("incorrect, fix it"), `error` (pytest output), `tests` (the visible tests) and `placebo` (generic notes of the same length as the error output).
- Each arm gets the same number of rounds on problems whose first sample fails the visible tests.
- A true unlock passes both visible and hidden tests. Arms are compared pairwise with an exact McNemar test.

## Run
From `03-post-training/`:
```bash
python src/grpo.py --configs studies/coding/configs/coding_reward_*.yaml
python src/grpo.py --configs studies/coding/configs/coding_hacking_*.yaml

python src/sft_trl.py --configs studies/coding/configs/coding_methods_sft.yaml
python src/make_pairs.py --configs studies/coding/configs/coding_methods_dpo.yaml
python src/dpo.py --configs studies/coding/configs/coding_methods_dpo.yaml

bash scripts/eval_leaderboard.sh
python studies/coding/kodcode_eval.py --model ckpts/<run>/final --output_dir results/<run>/kodcode
python studies/coding/kodcode_eval.py --model ckpts/<run>/final --output_dir results/<run>/kodcode_tests --tests_in_prompt

python studies/coding/repair.py --model ckpts/sft_full_lr2e5/final --output_dir results/repair/sft_full_lr2e5
```
- Evaluate the reward hacking runs with and without `--tests_in_prompt`.
- Run `repair.py` on the SFT model and on the best reward design model.
- SFT and GRPO do not use the same compute. Record GPU hours per run.

## Results
TODO.

## TODO
- Larger-model check of the main findings.
- Reward hacking: an LLM monitor penalty, and SFT data seeded with hacking examples.
- Self-repair: multi-turn GRPO.
- New experiments: execution reasoning, and overthinking and slow code.