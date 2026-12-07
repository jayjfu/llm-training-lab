# LLM Training Lab

### A hands-on lab for building, running, and comparing every stage of LLM training: pretraining, midtraining, post-training, evaluation, and optimization, plus notes and comparisons of frontier models.

- [Visual Grounding with Reinforcement Learning](03-post-training/studies/grounding/README.md): post-training a small
  vision-language model for visual grounding with GRPO, its variants, SFT before GRPO, and distillation from larger teachers.
- [RL Scaling](03-post-training/studies/rl_scaling/README.md): scaling GRPO on visual grounding with more training steps
  and a larger model, and testing recipes for stability, efficiency and a higher ceiling.

*(Work in Progress: This repository is currently under active development.)*

## Introduction

Every stage of the LLM pipeline is implemented here as runnable code, then used as a testbed: swap one component, rerun, and measure what changes.

- **Build:** minimal, readable implementations of each stage, from a tokenizer to GRPO.
- **Experiment:** controlled ablations on one component at a time, with results logged next to the code.
- **Compare:** deep dives that contrast methods, papers, and frontier model reports.

### Lab Roadmap
- [x] Prototype: end-to-end mini pipeline (tokenizer → pretrain → SFT → RL)
- [ ] Baselines: a stronger reference setup for each stage, with logged results
- [ ] Ablations: architecture, optimizers, schedules, data mixtures, hyperparameters
- [ ] Comparisons: SFT vs. preference optimization vs. RL vs. distillation; inference and training efficiency techniques
- [ ] Deep research: write-ups that connect experiment results with papers and frontier tech reports

### Prototype
A toy end-to-end pipeline (tokenizer → pretrain → SFT → RL) that runs on a CPU in minutes. Details in [prototype](prototype/README.md).

## Pretraining
WIP: We pretrain small GPT models from scratch on FineWeb, starting from a GPT-2 baseline and changing one component at a time. Details are in [01-pretraining](01-pretraining/README.md), and all runs are in [RESULTS.md](01-pretraining/RESULTS.md).

- Hyperparameter tuning: LR sweep and seed variance at 25M, and a GPT-2 124M baseline.
- Ablations: optimizer, schedule, norm, activation, positions, attention, embeddings, stability, shape, batch size.
- Next: modern baseline from the winners, scaling laws (isoFLOP sweep), data ablations.

**Results:** GPT-2 124M baseline after 2.5B tokens.

| Model | Tokens | Val loss | HellaSwag acc_norm |
|---|---|---|---|
| GPT-2 124M (ours) | 2.5B | 3.495 | 27.63% |
| GPT-2 124M (OpenAI) | - | - | ≈29.5% |
| llm.c GPT-2 124M | 10B | ≈3.28 | - |

## Midtraining
TODO:
- Annealing, long-context, domain/reasoning warmup

## Post-training
WIP: We turn Qwen3.5-0.8B-Base into an instruct model. Details are in [03-post-training](03-post-training/README.md).

- SFT: We fine-tune on smol-smoltalk with full fine-tuning and LoRA.
- Preference: We train DPO on MATH pairs sampled from the SFT model.
- RL: We train GRPO on MATH, and on KodCode with rewards from running tests in a sandbox.
- Distillation: We distill larger and GRPO-trained teachers into the student, off-policy and then on-policy, in the grounding study.

**Results:** The table shows the best run per stage.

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

**Visual grounding study:** We post-train Qwen3.5-0.8B to box the object a phrase refers to (RefCOCO, RefCOCO+, RefCOCOg) with GRPO, its variants, and distillation. Details are in [studies/grounding](03-post-training/studies/grounding/README.md).

![Test Acc@0.5 of the grounding study](03-post-training/studies/grounding/figures/summary_test.png)

- GRPO with an IoU reward lifts test Acc@0.5 from 77.31 to 82.59.
- SFT before GRPO gives the best model (84.09), level with zero-shot Qwen3.5-2B.
- Distillation from a GRPO-trained 2B teacher reaches 83.91 without gold boxes.

**RL scaling study:** We continue the grounding study and train Qwen3.5-0.8B and Qwen3.5-2B with GRPO for up to 4,800 steps. Details are in [studies/rl_scaling](03-post-training/studies/rl_scaling/README.md).

![Acc@0.5 of the RL scaling study: fitted, extrapolated, verified](03-post-training/studies/rl_scaling/figures/scaling_fit.png)

- More steps and a larger model both help, and the larger model helps more. 0.8B flattens near 86.6 dev Acc@0.5, while 2B reaches 90.7 and is still rising.
- A curve fitted to 2,400 steps predicts Acc@0.5 one doubling ahead.
- A larger batch with group revision is the best recipe. It raises Pass@4 and training efficiency on both models.

Another study covers [coding with RL](03-post-training/studies/coding/README.md).

## Evaluation
Run a full local evaluation suite with Inspect AI and vLLM, or a quick GSM8K / MMLU check:
```bash
bash run_eval_suit.sh
python simple_eval.py --task gsm8k --model Qwen/Qwen2.5-0.5B-Instruct --max_problems 50
```

TODO:
- benchmarks, inference throughout

## Optimization
TODO:
1. inference optimization: kv cache , pagedAttention, quantization, flashAttention, GQA, ...
2. training efficiency: ...

## Frontier Models
Notes and comparisons of frontier tech reports, blogs and papers. Key claims are verified in the stage folders. Details are in [00-frontier-models](00-frontier-models/README.md).

Families: kimi/, qwen/, deepseek/, glm/, llama/, gemma/, claude/, gpt/, grok/

## Others
Tokenizers, distributed training...

## References
- Stanford CS336, Language Modeling from Scratch: [Course](https://cs336.stanford.edu/)
- epfml/llm-baselines: [GitHub](https://github.com/epfml/llm-baselines)
- labmlai/annotated_deep_learning_paper_implementations: [GitHub](https://github.com/labmlai/annotated_deep_learning_paper_implementations)
- karpathy/nanochat: [GitHub](https://github.com/karpathy/nanochat)
- allenai/OLMo-core: [GitHub](https://github.com/allenai/OLMo-core/)