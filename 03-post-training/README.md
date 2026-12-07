# 03 - Post-training

This part turns Qwen3.5-0.8B-Base into an instruct model with SFT, DPO, GRPO and distillation. Each run is one config, and all runs share the same benchmarks.

## Project Structure
```
03-post-training/
├── configs/<stage>/<run_name>.yaml  # one config per run: sft, preference, rl
├── src/
│   ├── common.py                    # config loading, model I/O, log-probs
│   ├── data.py                      # SFT, MATH, KodCode and grounding datasets
│   ├── grounding_data.py            # RefCOCO/+/g loading, leakage filter, box parsing, IoU
│   ├── rewards.py                   # math and code rewards
│   ├── sandbox.py                   # runs model code with limits
│   ├── code_eval.py                 # HumanEval+ and MBPP+ eval
│   ├── sft_trl.py                   # SFT with TRL
│   ├── sft_grounding.py             # SFT on gold boxes for grounding (image inputs)
│   ├── distill_grounding.py         # off-policy and on-policy distillation from a teacher, in rounds
│   ├── grpo.py                      # GRPO, optional vLLM rollouts
│   ├── make_pairs.py                # DPO pairs from SFT samples
│   └── dpo.py                       # DPO
├── scripts/
│   ├── eval_leaderboard.sh          # evaluate all runs
│   └── collect_results.py           # fill the results tables
└── studies/<study>/                 # focused studies: README.md (report), configs/, figures/, src/ (experiment code and run_*.sh)
```

## SFT
We fine-tune on smol-smoltalk with full fine-tuning and LoRA.
```bash
python src/sft_trl.py --configs configs/sft/*.yaml [--resume]
```

## Preference
We train DPO from the SFT checkpoint on MATH. It shares sampling settings and rewards with RL.
```bash
python src/make_pairs.py --configs configs/preference/dpo_math.yaml
python src/dpo.py --configs configs/preference/dpo_math.yaml
```

## RL
We train GRPO from the SFT checkpoint on MATH and on KodCode-Light-RL-10K (code, CC BY-NC 4.0).
```bash
python src/grpo.py --configs configs/rl/grpo_math.yaml
python src/grpo.py --configs configs/rl/grpo_code.yaml
```

Code rewards run the last ```python block against the problem's tests in the sandbox:
- `code_pass`: 1 if all tests pass.
- `code_fraction`: share of tests passed.
- `code_format`: 0.1 for a code block.

Train options:
- `scale_rewards`: divide advantages by the group std.
- `epsilon_high`: upper clip bound (default: `epsilon`).
- `micro_batch_size`: completions per backward pass. It saves memory without changing the update.
- `use_vllm`: generate rollouts with vLLM in the same process (written for vLLM 0.29). Weights sync after every step.
- `log_rollouts_every`: write completions, rewards and test results to `rollouts.jsonl` every N steps.
- `loss_normalization: token`: average the loss over all completion tokens of the batch, not per sequence first.
- `train_dtype: bfloat16` and `reference: adapter_off`: for larger models. The weights train in bfloat16, and the KL reference comes from the same weights with the LoRA adapter off.

With vLLM, `vllm_logprob_gap` in `metrics.jsonl` should stay small. Growth means vLLM has stale weights. If memory is tight, set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.

## Distillation
`src/distill_grounding.py` distills a larger teacher into the student in two steps, both without gold labels:
- Off-policy: the teacher answers each prompt, and the student is trained toward the teacher's token probabilities on that answer (forward KL).
- On-policy: the student samples the answer, the teacher scores it, and the student is trained toward the teacher at every token (reverse KL).

Teacher and student take turns on the GPU in rounds, so they need not fit together. It is used in the [grounding study](studies/grounding/README.md) so far.
```bash
bash studies/grounding/src/run_distill.sh grounding_distill_offpolicy_teacher4b grounding_distill_offpolicy_then_onpolicy_teacher4b
```

## Evaluation
The script evaluates all runs and skips finished tasks. Coding tasks need `pip install evalplus pytest`.
```bash
bash scripts/eval_leaderboard.sh [run_name ...]
python src/code_eval.py --model ckpts/<run>/final --task humaneval_plus --output_dir results/<run>/humaneval_plus
```

`code_eval.py` scores HumanEval+ and MBPP+ with the official EvalPlus checker. Use `--no_chat_template` for base models and `--num_samples` for pass@k.

## Sandbox
`src/sandbox.py` runs model code in a separate process with time, memory and file-size limits, and without network when `unshare -rn` works. It does not stop code built to escape; use a container for that.

Canonical solutions score the same as unsandboxed EvalPlus.

## Results
The tables show every run, with deltas against the base model: Open LLM Leaderboard v2 first, then coding. `scripts/collect_results.py` fills them. Study results are in each study's README, and more evaluations are in [04-evaluation](../04-evaluation/README.md).

<!-- results:start -->
| Stage | Model | IFEval | MuSR | MATH Lvl-5 | BBH | MMLU-Pro | GPQA | Avg |
|---|---|---|---|---|---|---|---|---|
| **Base** | Qwen/Qwen3.5-0.8B-Base | 32.54 | 38.10 | 7.33 | 40.72 | 24.85 | 29.19 | 28.79 |
| **SFT** | sft_full_lr2e5 | 54.29 (+21.74) | 40.87 (+2.78) | 5.06 (-2.27) | 38.67 (-2.05) | 21.58 (-3.27) | 25.08 (-4.11) | 30.93 (+2.14) |
| **Instruct** | Qwen/Qwen3.5-0.8B | 57.87 (+25.33) | 42.59 (+4.50) | 12.99 (+5.66) | 33.80 (-6.93) | 16.27 (-8.58) | 26.01 (-3.19) | 31.59 (+2.80) |
<!-- results:end -->

Coding benchmarks, pass@1 (greedy):

<!-- coding:start -->
| Stage | Model | HumanEval | HumanEval+ | MBPP | MBPP+ | Avg |
|---|---|---|---|---|---|---|
| **Base** | Qwen/Qwen3.5-0.8B-Base | 15.24 | 12.80 | 28.31 | 23.54 | 19.98 |
| **Instruct** | Qwen/Qwen3.5-0.8B | 34.15 (+18.90) | 30.49 (+17.68) | 27.51 (-0.79) | 22.22 (-1.32) | 28.59 (+8.62) |
<!-- coding:end -->

## Benchmarks
1. Coding: We use HumanEval+ and MBPP+ (EvalPlus). TODO: Add LiveCodeBench.
2. Agentic: We use IFEval. TODO: Add IFBench and BFCL.
3. Reasoning, knowledge and multimodal:
   - Reasoning: We use MuSR, MATH Lvl-5 and BBH. TODO: Add MATH-500 and GSM8K.
   - Knowledge: We use MMLU-Pro and GPQA. TODO: Add MMLU-Redux.
   - Multimodal: TODO: Add MMMU, MathVista (mini) and OCRBench.
4. Cybersecurity: TODO.

## Others
TODO: Document common failure modes such as reward hacking, KL collapse, length bias, eval contamination, verbosity bias and template mismatches.

## Studies
- [Coding](studies/coding/README.md): what breaks when a small model learns to code with RL, and what fixes it.

### Visual Grounding
Details are in [studies/grounding](studies/grounding/README.md).

**Task.** Qwen3.5-0.8B gets an image and a phrase ("man on the right") and outputs the box of the object. We train and test on RefCOCO, RefCOCO+ and RefCOCOg, and report Acc@0.5.

**What we do.**
- GRPO with an IoU reward, tuned over learning rate, schedule and reward.
- Variants of the GRPO objective and sampling: no std scaling, hard-prompt sampling, rollout reuse, clip-higher, token-level loss, and their combinations.
- Other RL techniques: SFT on gold boxes before GRPO, group revision, a quantile-ranked reward.
- Distillation without gold boxes: off-policy, then on-policy, from Qwen3.5-4B and Qwen3.5-2B teachers, including a 2B teacher that is itself trained with GRPO.

**Results.** Test Acc@0.5 of every model that went to test:

![Test Acc@0.5 of the grounding study](studies/grounding/figures/summary_test.png)

**Findings.**
- GRPO lifts 0.8B from 77.31 to 82.59 on test in 24 minutes on one GPU. It makes the policy sharper, but not broader.
- Token-level loss is the best GRPO variant (83.97). The other variants and their combinations give small or negative changes.
- SFT before GRPO gives the best 0.8B model: 84.09, level with zero-shot Qwen3.5-2B (83.86). Group revision and a quantile-ranked reward do not raise accuracy.
- Distillation from a zero-shot 4B teacher ends slightly below GRPO (83.25). GRPO on the teacher first helps: it lifts Qwen3.5-2B from 83.86 to 87.65, and its student reaches 83.91 without gold boxes.
- Every RL run ends at about the same point, and 7–8% of answers still box the wrong object.

### RL Scaling
Details are in [studies/rl_scaling](studies/rl_scaling/README.md). This study continues the visual grounding study.

**Task.** The same grounding task. We ask how GRPO scales with training steps and model size, and which recipe changes help.

**What we do.**
- Scaling: the base recipe on Qwen3.5-0.8B and Qwen3.5-2B, each as one constant-rate run to 4,800 steps, with a fitted curve that is checked on later steps.
- Learning-rate decay: a 60-step decay from every budget, against 60 more steps at the constant rate.
- Recipes for stability and efficiency on 0.8B: learning rate, LoRA rank, the KL penalty, a KL-reference reset, and an SFT start.
- Recipes for a higher ceiling on 0.8B: a larger batch, rollout temperature, group revision, and no std scaling.
- Verification: the best combination on 0.8B, then on 2B.

**Results.** Dev subset Acc@0.5 of the base recipe on both models:

![Acc@0.5 of the RL scaling study: fitted, extrapolated, verified](studies/rl_scaling/figures/scaling_fit.png)

**Findings.**
- More steps and a larger model both help. 0.8B flattens near 86.6 after 2,400 steps, and 2B reaches 90.7 at 4,800 steps and is still rising.
- More steps do not replace a larger model: 2B after 300 steps is above every 0.8B run.
- A curve fitted to 2,400 steps predicts Acc@0.5 at 4,800 steps within 0.1 point.
- A 60-step decay is slightly better than its constant-rate control (about 0.15 point).
- The KL penalty is needed. A higher learning rate and a larger adapter are worse, and an SFT start helps only in short runs.
- A larger batch with group revision is the best recipe. It raises Pass@4 at every budget on both models, and it is ahead of the base at half the rollout samples.

## Reference

### Papers, Reports and Blogs

- On-Policy Distillation, Thinking Machines (202510): [Blog](https://thinkingmachines.ai/blog/on-policy-distillation/)
- RL's Razor: Why Online Reinforcement Learning Forgets Less (202509): [arXiv](https://arxiv.org/abs/2509.04259)
- On the Generalization of SFT: A Reinforcement Learning Perspective with Reward Rectification (202508): [arXiv](https://arxiv.org/abs/2508.05629)
- Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model? pass@k and sharpening (202504): [arXiv](https://arxiv.org/abs/2504.13837)
- Understanding R1-Zero-Like Training, Dr. GRPO (202503): [arXiv](https://arxiv.org/abs/2503.20783)
- DAPO, open-source LLM RL at scale (202503): [arXiv](https://arxiv.org/abs/2503.14476)
- SFT Memorizes, RL Generalizes (202501): [arXiv](https://arxiv.org/abs/2501.17161)
- DeepSeek-R1, RL for reasoning (202501): [arXiv](https://arxiv.org/abs/2501.12948)
- Back to Basics: Revisiting REINFORCE Style Optimization for Learning from Human Feedback in LLMs (202402): [arXiv](https://arxiv.org/abs/2402.14740)
- DeepSeekMath, which introduces GRPO (202402): [arXiv](https://arxiv.org/abs/2402.03300)
- On-Policy Distillation of Language Models (GKD) (202306): [arXiv](https://arxiv.org/abs/2306.13649)
- DPO, Direct Preference Optimization (202305): [arXiv](https://arxiv.org/abs/2305.18290)
- InstructGPT, Training Language Models to Follow Instructions with Human Feedback (202203): [arXiv](https://arxiv.org/abs/2203.02155)
- Approximating KL Divergence, the K3 estimator used in GRPO (202003): [Blog](http://joschu.net/blog/kl-approx.html)
- PPO, Proximal Policy Optimization Algorithms (201707): [arXiv](https://arxiv.org/abs/1707.06347)

### Code

- huggingface/trl: [GitHub](https://github.com/huggingface/trl)
- vllm-project/vllm: [GitHub](https://github.com/vllm-project/vllm)
- allenai/open-instruct: [GitHub](https://github.com/allenai/open-instruct)
- EleutherAI/lm-evaluation-harness: [GitHub](https://github.com/EleutherAI/lm-evaluation-harness)
