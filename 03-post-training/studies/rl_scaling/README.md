# RL Scaling

### Scaling GRPO on visual grounding with more training steps and a larger model, and testing recipes for stability, efficiency and a higher ceiling.

This study continues [Visual Grounding with Reinforcement Learning](../grounding/README.md), which tuned GRPO on Qwen3.5-0.8B at 300 steps. Here we ask how that recipe scales.

We train Qwen3.5-0.8B and Qwen3.5-2B with GRPO on RefCOCO, RefCOCO+ and RefCOCOg, for up to 4,800 steps.
Each configuration is one run at a constant learning rate (the trunk), scored at step budgets from 300 to 4,800 on a fixed dev subset.
We first scale the base recipe on both models, then test a short learning-rate decay, then nine recipe changes on 0.8B, and last rerun the best combination on 2B.
More steps and a larger model both help, and the larger model helps more. 0.8B flattens near 86.6 Acc@0.5, while 2B reaches 90.7 and is still rising.
The best recipe, a larger batch with group revision, raises Pass@4 and training efficiency on both models. Takeaways (details in [Findings](#findings)):

1. **Scaling with steps and model size.** More steps and a larger model both help. 0.8B flattens after 2,400 steps, and 2B is still rising at 4,800.
   More steps do not replace a larger model. A curve fitted to 2,400 steps predicts Acc@0.5 one doubling ahead.
2. **Learning-rate decay.** A 60-step decay at the end is slightly better than 60 more steps at the constant rate (about 0.15 point). It never changes which run is better.
3. **Recipe: stability and efficiency.** The KL penalty is needed. A higher learning rate and a larger adapter are worse. SFT before RL helps only in short runs.
4. **Recipe: raising the ceiling.** At equal rollout samples, a larger batch is slightly better in long runs.
   Group revision and no std scaling raise Pass@4 and leave greedy accuracy unchanged or lower.
5. **Verification: combination and model size.** A larger batch with group revision is the best 0.8B recipe, slightly above the base on greedy accuracy and clearly above it on Pass@4.
   On 2B the same recipe is ahead at half the rollout samples and level on greedy accuracy at the largest budget. It raises Pass@4 at every budget on both models.

![Acc@0.5: fitted, extrapolated, verified](figures/scaling_fit.png)

Each curve is fitted to the trunk snapshots up to 2,400 steps. The crosses are longer training that the fit never saw.

![Every recipe on Qwen3.5-0.8B](figures/recipe_overview.png)

Each row is one 0.8B recipe, at equal rollout samples. The lightest marker shows training efficiency, and the darkest shows the ceiling so far.

## Setup

- **Task:** given an image and a phrase ("man on the right"), output one box. Data: `jxu124/refcoco`, `refcocoplus` and `refcocog`, with COCO train2014 images.
- **Answer format:** `{"bbox_2d": [x1, y1, x2, y2], "label": "<expression>"}` on a 0–1000 scale. An unparseable answer is wrong.
- **Models:** Qwen3.5-0.8B and Qwen3.5-2B (instruct, multimodal), thinking off.
- **Base recipe** (`src/grpo.py`, `configs/_base.yaml`): GRPO with token-level loss. 16 prompts × 8 samples per step at T=1, IoU reward,
  KL penalty to the start model with β 0.04, AdamW, lr 1e-5, LoRA r=64 on all linear layers. Rollouts run in vLLM.
- **Training data:** a stream from the 287,604 leakage-filtered train expressions. No prompt repeats within a run.
- **Trunk:** warmup, then a constant learning rate. Its state is saved at each budget, so it can be continued later. A continued trunk matches an unbroken one within 0.002 mean reward.
- **Branch:** 60 more steps from a saved trunk state, with the learning rate decayed linearly to zero.
- **Control:** 60 more steps from the same state, at the constant rate.
- **Budgets:** 300, 600, 1,200, 2,400 and 4,800 trunk steps.
- **Cost** on one RTX 5090, without scoring: 4.6 seconds per step on 0.8B, 7.7 on 2B, 9.8 on 0.8B with 32 prompts, and 15.7 on 2B with 32 prompts.
  A 32-prompt step takes 2.0–2.1 times as long as a 16-prompt step. So equal rollout samples is also about equal training time.

## Protocol

- **Evaluation set:** the dev subset, 1,500 fixed expressions from each val split of the three datasets (4,500 in total). Train objects whose image is in any eval split are dropped.
- **Scoring.** Trunk snapshots are scored greedy. Control ends and branch ends are also scored with 4 samples at temperature 1.
- **Metrics.** Acc@0.5: the greedy box hits. Acc@0.9: the greedy box is tight. Mean IoU: of the greedy box. Wrong obj.: greedy boxes with IoU < 0.1. T=1: mean Acc@0.5 of the 4 samples. Pass@4: at least one of the 4 samples hits.
- **Sec. / step:** mean training time of one step, without scoring.
- **Score of a budget.** The greedy metrics are the mean of the last three trunk snapshots up to that step (the windowed score). T=1 and Pass@4 are from the control end, 60 steps past the budget.
- **Decay branches** appear only in the first two main sections. No other score has a decayed checkpoint in it.
- **Noise.** One score has a standard error of about 0.5, and each run has one seed.
- **Bar for a recipe.** A change counts if it is 1 point or more above the base on Acc@0.5, or clearly above it on Acc@0.9.
- **Equal rollout samples.** Runs with 32 prompts per step are compared with the base at twice their step count.
- **Efficiency and ceiling.** Efficiency is the score reached at a given budget. The ceiling is the level where the curve flattens.

## Baselines

The two zero-shot models. Their Acc@0.5 is the dotted line in the figures.

| Model | Acc@0.5 | Acc@0.9 | Mean IoU | Wrong obj. | T=1 | Pass@4 |
|---|---|---|---|---|---|---|
| Qwen3.5-0.8B | 78.84 | 45.69 | 72.45 | 9.87 | 69.80 | 87.27 |
| Qwen3.5-2B | **84.82** | **56.22** | **78.34** | **7.27** | **78.66** | **91.87** |

- Pass@4 is 8.4 above the greedy score on 0.8B and 7.1 above it on 2B. The right box is often reachable, but the policy is not sharp.
- T=1 is 9.0 below the greedy score on 0.8B and 6.2 below it on 2B.

## Scaling with Steps and Model Size

The base recipe on both models, each trunk to 4,800 steps, with a 60-step decay branch from every budget.

### 1. Steps and Model Size

![Acc@0.5: trunks and their decay branches](figures/scaling_curves.png)

The trunk at each budget:

| Model, trunk steps | Acc@0.5 | Acc@0.9 | Mean IoU | Wrong obj. | T=1 | Pass@4 | Sec. / step |
|---|---|---|---|---|---|---|---|
| Qwen3.5-0.8B, 300 | 84.26 | 53.53 | 77.48 | 7.58 | 83.50 | 86.98 | 4.3 |
| Qwen3.5-0.8B, 600 | 84.56 | 55.22 | 78.10 | 7.34 | 83.56 | 87.16 | 4.4 |
| Qwen3.5-0.8B, 1,200 | 85.06 | 55.81 | 78.73 | 6.62 | 84.21 | 87.80 | 4.5 |
| Qwen3.5-0.8B, 2,400 | 86.18 | 57.39 | 79.46 | 6.61 | 85.54 | 88.11 | 4.6 |
| Qwen3.5-0.8B, 4,800 | **86.61** | **58.26** | **79.93** | **6.42** | **85.64** | **88.36** | 4.6 |
| Qwen3.5-2B, 300 | 87.98 | 62.92 | 81.70 | 5.96 | 87.86 | 90.84 | 7.4 |
| Qwen3.5-2B, 600 | 88.46 | 63.49 | 82.18 | 5.40 | 88.27 | 91.73 | 7.5 |
| Qwen3.5-2B, 1,200 | 89.13 | 64.21 | 82.75 | 5.08 | 88.39 | 91.04 | 7.6 |
| Qwen3.5-2B, 2,400 | 89.91 | 65.21 | 83.42 | 4.67 | 88.76 | 91.58 | 7.7 |
| Qwen3.5-2B, 4,800 | **90.74** | **66.00** | **84.19** | **4.04** | **90.30** | **92.53** | 7.7 |

After a 60-step decay from each budget:

| Model, branch from step | Acc@0.5 | Acc@0.9 | Mean IoU | Wrong obj. | T=1 | Pass@4 |
|---|---|---|---|---|---|---|
| Qwen3.5-0.8B, 300 | 84.73 | 54.56 | 78.26 | 6.89 | 83.39 | 87.62 |
| Qwen3.5-0.8B, 600 | 85.13 | 55.73 | 78.53 | 7.16 | 83.94 | 87.53 |
| Qwen3.5-0.8B, 1,200 | 85.36 | 57.11 | 79.09 | **6.49** | 84.21 | 87.62 |
| Qwen3.5-0.8B, 2,400 | **86.64** | 57.76 | 79.70 | 6.67 | **86.06** | **88.76** |
| Qwen3.5-0.8B, 4,800 | 86.58 | **58.56** | **79.97** | 6.58 | 85.91 | 88.73 |
| Qwen3.5-2B, 300 | 88.47 | 63.22 | 81.97 | 5.64 | 87.89 | 90.96 |
| Qwen3.5-2B, 600 | 88.96 | 63.78 | 82.59 | 5.16 | 88.27 | 91.22 |
| Qwen3.5-2B, 1,200 | 89.13 | 63.78 | 82.87 | 4.96 | 88.86 | 91.13 |
| Qwen3.5-2B, 2,400 | 89.71 | 65.47 | 83.40 | 4.80 | 88.78 | 91.53 |
| Qwen3.5-2B, 4,800 | **90.98** | **66.42** | **84.47** | **3.87** | **90.28** | **92.51** |

- **More steps help both models.** From 300 to 4,800 steps the 0.8B trunk gains 2.4 Acc@0.5 and 4.7 Acc@0.9. The 2B trunk gains 2.8 and 3.1.
- **0.8B flattens on Acc@0.5 after 2,400 steps.** The last doubling adds 0.4. Its boxes still tighten: Acc@0.9 gains 0.9.
- **2B rises at a steady rate:** +0.5, +0.7, +0.8 and +0.8 Acc@0.5 per doubling. There is no sign of a ceiling at 4,800 steps.
- **The gap between the models stays.** It is 3.7–4.1 Acc@0.5 at every budget, down from 6.0 zero-shot.
- **More steps do not replace a larger model.** 2B after 50 steps (87.2) is above 0.8B after 4,800 (86.7). A 2B step takes only 1.7 times as long as a 0.8B step.
- **GRPO sharpens first, then widens a little.** On 0.8B, 300 steps raise T=1 from 69.8 to 83.5 while Pass@4 stays at 87. By 4,800 steps Pass@4 is 88.4.
- **2B does the same.** 300 steps raise T=1 from 78.7 to 87.9, and Pass@4 falls from 91.9 to 90.8. It is back above the zero-shot level only at 4,800 steps (92.5).
- **The decay branches show the same trend.** A branch end is one checkpoint, so it is noisier than a windowed score.
- **The KL stays bounded** with β 0.04: 0.11–0.12 on 0.8B and 0.07–0.10 on 2B.

### 2. Fit, Extrapolate, Verify

Each trunk is fitted with a saturating curve in the training step:

`score(step) = start + (asymptote − start) / (1 + (midpoint_step / step)^exponent)`

- `start` is the zero-shot score. The other three parameters are fitted on the trunk snapshots from step 50 to 2,400.
- The four snapshots from step 3,000 to 4,800 are the check. The fit never saw them.

![Acc@0.5: fitted, extrapolated, verified](figures/scaling_fit.png)

| Model, metric | Asymptote | Exponent | Midpoint step | Predicted at 4,800 | Measured at 4,800 | Mean error, steps 3,000–4,800 | Predicted at 9,600 |
|---|---|---|---|---|---|---|---|
| 0.8B, Acc@0.5 | 89.15 | 0.41 | 282 | 86.68 | 86.61 | 0.34 | 87.17 |
| 2B, Acc@0.5 | 100.00 (at the bound) | 0.32 | 19,603 | 90.75 | 90.74 | **0.12** | 91.56 |
| 0.8B, Acc@0.9 | 58.37 | 0.84 | 147 | 57.71 | 58.26 | 0.55 | 57.99 |
| 2B, Acc@0.9 | 66.12 | 0.71 | 102 | 65.51 | 66.00 | 0.42 | 65.74 |

- **Acc@0.5 can be extrapolated one doubling ahead.** Both models are predicted within 0.1 point at step 4,800.
- **Acc@0.9 is under-predicted by about 0.5.** These fits level off too early.
- **The 2B Acc@0.5 curve is close to a straight line in log steps.** Its fitted asymptote sits at the upper bound of 100.
- **A fit should reach at least 2,400 steps.** Fitted to 1,200 steps only, three of the four curves are 1.0–1.5 points too low at step 4,800.

## Learning-Rate Decay

This section checks if a short decay at the end of a constant-rate run is worth having.

### 1. Decay Length and Shape, at 300 Steps

Branches and their controls from steps 240 and 300 of the 0.8B base trunk:

| Run from the 0.8B base trunk | Acc@0.5 | Acc@0.9 | Mean IoU | Wrong obj. | T=1 | Pass@4 |
|---|---|---|---|---|---|---|
| Control from 240: constant rate, 60 steps | **84.91** | 53.84 | 78.04 | 6.96 | **83.58** | **88.13** |
| Branch from 240: linear decay, 60 steps | 84.64 | 54.13 | 78.04 | 7.07 | 83.26 | 87.40 |
| Branch from 240: linear decay, 30 steps | 83.98 | 53.69 | 77.50 | 7.42 | 82.89 | 87.02 |
| Branch from 240: 1 − sqrt decay, 60 steps | 84.36 | 53.96 | 77.72 | 7.20 | 83.03 | 87.02 |
| Control from 300: constant rate, 60 steps | 84.38 | 53.62 | 77.76 | 7.29 | 83.50 | 86.98 |
| Branch from 300: linear decay, 60 steps | 84.73 | 54.56 | **78.26** | **6.89** | 83.39 | 87.62 |
| Branch from 300: linear decay, 30 steps | 84.76 | 54.31 | 78.06 | 7.18 | 83.22 | 87.73 |
| Branch from 300: 1 − sqrt decay, 60 steps | **84.91** | **54.62** | 78.23 | 7.22 | 83.51 | 87.67 |

- **No length or shape is better than another.** All six branch ends are between 83.98 and 84.91 Acc@0.5, and the two controls are in the same range. The 60-step linear decay is used everywhere else.

### 2. Decay Against a Constant-Rate Control

Every branch has a control: 60 more steps at the constant rate from the same trunk state, on the same prompts.
The two differ only in the learning rate of these 60 steps. There are 57 pairs from 13 trunks.

![Decay against control](figures/decay_against_control.png)

Decay branch end minus control end, in points:

| Trunks | Pairs | Acc@0.5 | Up / down | Acc@0.9 | Up / down | T=1 | Pass@4 |
|---|---|---|---|---|---|---|---|
| Stable 0.8B trunks (nine) | 39 | +0.15 ± 0.05 | 25 / 13 | +0.19 ± 0.10 | 21 / 17 | +0.07 ± 0.06 | +0.11 ± 0.06 |
| Unstable 0.8B trunks (no KL penalty, LoRA rank 256) | 8 | **+0.49** ± 0.49 | 5 / 3 | **+1.70** ± 1.06 | 5 / 2 | **+0.54** ± 0.56 | **+0.27** ± 0.42 |
| 2B trunks (two) | 10 | +0.13 ± 0.08 | 6 / 3 | +0.08 ± 0.14 | 4 / 5 | +0.08 ± 0.09 | +0.09 ± 0.10 |
| Stable 0.8B and 2B | 49 | +0.14 ± 0.05 | 31 / 16 | +0.17 ± 0.08 | 25 / 22 | +0.07 ± 0.05 | +0.11 ± 0.05 |

- **The decay works, and its effect is small.** On the stable 0.8B trunks it adds 0.15 Acc@0.5 (three standard errors) and 0.19 Acc@0.9 (two standard errors).
- **2B agrees in sign and size:** +0.13 Acc@0.5 and +0.08 Acc@0.9 over ten pairs. Both are within two standard errors of zero.
- **It hardly changes the policy under sampling.** T=1 and Pass@4 differ by about 0.1.
- **On unstable trunks the spread is much wider.** The mean is larger, and its standard error is as large.

### 3. Early, Middle and Late Training

The same pairs of the stable 0.8B trunks, by branch step:

| Branch step | Pairs | Acc@0.5 | Acc@0.9 | T=1 | Pass@4 |
|---|---|---|---|---|---|
| 150–300 (early) | 11 | +0.20 ± 0.12 | **+0.57** ± 0.26 | +0.03 ± 0.09 | **+0.24** ± 0.11 |
| 600–1,200 (middle) | 18 | +0.04 ± 0.07 | 0.00 ± 0.12 | +0.05 ± 0.10 | −0.02 ± 0.09 |
| 2,400–4,800 (late) | 10 | **+0.27** ± 0.10 | +0.10 ± 0.09 | **+0.13** ± 0.07 | +0.20 ± 0.08 |

- **The decay does nothing in the middle phase.** At 600 and 1,200 steps the decay branch and its control are level on every metric.
- **Early, the gain is in tight boxes. Late, it is in Acc@0.5.**
- **The phase differences are about two standard errors each.**

### 4. Verdict

- **The decay works.** Against its control it adds about 0.15 point on Acc@0.5 and Acc@0.9, mostly early and late in training.
- **It is too small to decide a comparison.** The bar of this study is 1 point.
- **A decay must be judged against its control, not against the trunk.** The trunk at the branch point has 60 fewer steps.

## Recipe: Stability and Efficiency

Five trunks on Qwen3.5-0.8B. Each changes one thing in the base recipe.

| Axis | Change | Run |
|---|---|---|
| Optimization | learning rate 2e-5 | `scaling_qwen0.8b_grpo_lr2e-5` |
| Optimization | LoRA rank 256, not 64 | `scaling_qwen0.8b_grpo_lr1e-5_lora_rank256` |
| KL control | no KL penalty (β = 0) | `scaling_qwen0.8b_grpo_lr1e-5_kl_beta0` |
| KL control | KL-reference reset: a fresh run from the base trunk at step 2,400, with that model as the reference | `scaling_qwen0.8b_grpo_lr1e-5_kl_reset_step2400` |
| Start model | LoRA SFT on gold boxes first: 18,000 prompts, one epoch (83.76 / 56.33) | `scaling_qwen0.8b_sft_then_grpo_lr1e-5` |

![Acc@0.5: optimization, KL control, start model](figures/recipe_stability_efficiency.png)

At 300 steps:

| Run | Acc@0.5 | Acc@0.9 | Mean IoU | Wrong obj. | T=1 | Pass@4 | Sec. / step |
|---|---|---|---|---|---|---|---|
| Base (lr 1e-5, rank 64, β 0.04) | 84.26 | 53.53 | 77.48 | **7.58** | 83.50 | 86.98 | 4.6 |
| Learning rate 2e-5 | 82.78 | 52.53 | 76.16 | 8.50 | 80.71 | 85.49 | 4.5 |
| LoRA rank 256 | 78.79 | 46.12 | 72.25 | 10.83 | 76.63 | 81.20 | 4.9 |
| No KL penalty | 81.54 | 50.93 | 75.14 | 9.04 | 83.58 | 84.80 | 3.9 |
| SFT start | **84.90** | **55.84** | **78.07** | 7.83 | **84.16** | **87.98** | 4.2 |

At 2,400 steps:

| Run | Acc@0.5 | Acc@0.9 | Mean IoU | Wrong obj. | T=1 | Pass@4 | Sec. / step |
|---|---|---|---|---|---|---|---|
| Base (lr 1e-5, rank 64, β 0.04) | 86.18 | **57.39** | **79.46** | **6.61** | 85.54 | 88.11 | 4.6 |
| Learning rate 2e-5 | 85.01 | 54.73 | 78.13 | 7.07 | 84.41 | 87.47 | 4.5 |
| LoRA rank 256 | 81.61 | 50.07 | 75.03 | 8.75 | 80.44 | 83.22 | 4.9 |
| No KL penalty | 83.02 | 53.33 | 76.69 | 7.82 | 83.52 | 84.33 | 3.9 |
| SFT start | **86.21** | 57.14 | 79.29 | **6.61** | **85.68** | **88.31** | 4.2 |

At 4,800 total steps (2,400 before the reset and 2,400 after):

| Run | Acc@0.5 | Acc@0.9 | Mean IoU | Wrong obj. | T=1 | Pass@4 | Sec. / step |
|---|---|---|---|---|---|---|---|
| Base | **86.61** | **58.26** | **79.93** | 6.42 | **85.64** | **88.36** | 4.6 |
| KL-reference reset at step 2,400 | 86.53 | 57.84 | 79.87 | **6.17** | 85.62 | 87.93 | 4.4 |

### 1. Optimization

- **lr 2e-5 is stable but lower at every budget:** by 0.7–1.5 on Acc@0.5 and 1.0–2.7 on Acc@0.9.
- **LoRA rank 256 is much worse:** 4.6–5.8 lower on Acc@0.5. Its trunk stays near the zero-shot score for 800 steps.

### 2. KL Control

- **The KL penalty is needed.** Without it the median KL grows to 2.3 by step 300 and 34 by step 2,400. Acc@0.5 is about 3 points lower and swings between 78.8 and 83.5.
- Without the penalty Pass@4 is 84.3, less than a point above the greedy score. The policy has lost its sampling diversity.
- **A fixed reference is not the limit.** After the reset, 2,400 more steps end level with the base trunk at 4,800 total steps.

### 3. Start Model

- **SFT helps only at small budgets.** At 300 steps it is 0.6 higher on Acc@0.5 and 2.3 on Acc@0.9. At 2,400 steps the two trunks meet.
- RL adds 2.5 Acc@0.5 and 0.8 Acc@0.9 to the SFT model.

### 4. Summary

Differences against the base at the same budget, as Acc@0.5 / Acc@0.9 / Pass@4. The KL-reference reset is compared at 4,800 total steps.

| Change | 300 steps | 2,400 steps | Efficiency | Ceiling |
|---|---|---|---|---|
| Learning rate 2e-5 | −1.5 / −1.0 / −1.5 | −1.2 / −2.7 / −0.6 | worse | lower |
| LoRA rank 256 | −5.5 / −7.4 / −5.8 | −4.6 / −7.3 / −4.9 | worse | lower |
| No KL penalty | −2.7 / −2.6 / −2.2 | −3.2 / −4.1 / −3.8 | worse | lower |
| KL-reference reset | – | −0.1 / −0.4 / −0.4 | – | the same |
| SFT start | +0.6 / +2.3 / +1.0 | 0.0 / −0.2 / +0.2 | **better**, mostly tighter boxes | the same |

- **The base recipe is already at the stable setting.** A higher learning rate, a larger adapter and no KL penalty are worse at every budget.
- **The SFT start is the one change that is only efficiency.** A 300-step run would have picked it as the better recipe.
- **The ceiling is the same.** Base, SFT start and the KL-reference reset end at 86.2–86.6 Acc@0.5.

## Recipe: Raising the Ceiling

0.8B flattens near 86.6 Acc@0.5 with the base recipe. Four trunks try to move that level.

| Axis | Change | Run |
|---|---|---|
| Batch size | 32 prompts × 8 samples per step | `scaling_qwen0.8b_grpo_lr1e-5_prompts32` |
| Sample diversity | rollouts at temperature 1.2 | `scaling_qwen0.8b_grpo_lr1e-5_temperature1.2` |
| Sample diversity | group revision: when all 8 samples of a prompt miss, 8 more are drawn from a prompt that shows the failed boxes | `scaling_qwen0.8b_grpo_lr1e-5_group_revision` |
| Sample diversity | no std scaling (Dr. GRPO) | `scaling_qwen0.8b_grpo_lr1e-5_no_std_scaling` |

![Acc@0.5: batch size and sample diversity](figures/recipe_raising_ceiling.png)

The tables are at equal rollout samples, so the 32-prompt trunk is at half the steps of the others. The figure is by step.

At the samples of 300 base steps:

| Run | Acc@0.5 | Acc@0.9 | Mean IoU | Wrong obj. | T=1 | Pass@4 | Sec. / step |
|---|---|---|---|---|---|---|---|
| Base (16 prompts per step) | **84.26** | 53.53 | 77.48 | 7.58 | **83.50** | 86.98 | 4.6 |
| 32 prompts per step, 150 steps | 83.35 | 51.59 | 76.40 | 8.07 | 83.33 | 87.47 | 9.8 |
| Rollouts at temperature 1.2 | 83.93 | 53.51 | 77.41 | 7.58 | 82.97 | 87.53 | 4.6 |
| Group revision | 84.08 | **53.91** | **77.54** | 7.67 | 83.42 | 88.22 | 4.6 |
| No std scaling | 83.59 | 48.74 | 76.45 | **7.07** | 81.96 | **89.22** | 4.6 |

At the samples of 2,400 base steps:

| Run | Acc@0.5 | Acc@0.9 | Mean IoU | Wrong obj. | T=1 | Pass@4 | Sec. / step |
|---|---|---|---|---|---|---|---|
| Base (16 prompts per step) | 86.18 | **57.39** | 79.46 | 6.61 | 85.54 | 88.11 | 4.6 |
| 32 prompts per step, 1,200 steps | 85.93 | 56.82 | 79.38 | 6.43 | 85.64 | 89.00 | 9.8 |
| Rollouts at temperature 1.2 | **86.33** | 56.17 | **79.47** | 6.25 | **86.03** | 88.49 | 4.6 |
| Group revision | 86.19 | 57.11 | 79.45 | **6.14** | 85.52 | 89.22 | 4.6 |
| No std scaling | 85.24 | 50.84 | 77.83 | 6.35 | 82.14 | **89.33** | 4.6 |

At the samples of 4,800 base steps:

| Run | Acc@0.5 | Acc@0.9 | Mean IoU | Wrong obj. | T=1 | Pass@4 | Sec. / step |
|---|---|---|---|---|---|---|---|
| Base (16 prompts per step) | 86.61 | 58.26 | 79.93 | 6.42 | 85.64 | 88.36 | 4.6 |
| 32 prompts per step, 2,400 steps | **87.13** | **58.58** | **80.38** | **5.90** | **86.71** | **89.53** | 9.8 |

### 1. Batch Size

- **No gain at equal samples up to 2,400 base steps.** The larger batch is lower at 300 and level with the base after that.
- **Ahead at the largest budget:** +0.5 Acc@0.5, +0.3 Acc@0.9 and +1.2 Pass@4.
- The base flattens at 86.6. The 32-prompt trunk is still rising at its end (87.16, then 87.38).

### 2. Sample Diversity

- **Group revision raises Pass@4 at every budget (+1.1 to +1.3).** It leaves greedy accuracy unchanged at 2,400 steps.
- Revision rescues 16.5% of the groups where all 8 samples miss. These are 10.0% of all groups.
- **No std scaling keeps the policy broad and does not sharpen it.** Pass@4 is 1.1–2.2 above the base, but T=1 is 3.4 lower at 2,400 steps and Acc@0.9 is 4.8–6.5 lower.
- **Temperature 1.2 trades tight boxes for hits.** Acc@0.5 is ahead at 600 and 1,200 steps (+0.4, +0.9) and level at 2,400. Acc@0.9 is 1.2 lower at 2,400.

### 3. Summary

Differences against the base, as Acc@0.5 / Acc@0.9 / Pass@4. The 32-prompt trunk is at equal rollout samples, and its second column is at the samples of 4,800 base steps.

| Change | 300 steps | 2,400 steps | Efficiency | Ceiling |
|---|---|---|---|---|
| 32 prompts per step | −0.9 / −1.9 / +0.5 | +0.5 / +0.3 / +1.2 | the same | **slightly higher** |
| Rollouts at temperature 1.2 | −0.3 / 0.0 / +0.6 | +0.2 / −1.2 / +0.4 | the same on Acc@0.5 | lower on Acc@0.9 |
| Group revision | −0.2 / +0.4 / +1.2 | 0.0 / −0.3 / +1.1 | the same | **higher on Pass@4 only** |
| No std scaling | −0.7 / −4.8 / +2.2 | −0.9 / −6.5 / +1.2 | worse on greedy accuracy | **higher on Pass@4**, lower on Acc@0.9 |

- **The larger batch gives the largest greedy gain:** +0.5 Acc@0.5 at equal samples.
- **Batch size is the one change that needs a long run to show.** It is behind at small budgets and ahead where the base has flattened.
- **Group revision and no std scaling change what the policy can reach, not what it picks.** Their Pass@4 gain is there at 300 steps and still there at 2,400.
- **The larger batch and group revision raise something without lowering anything.** They are combined in the next section.

## Verification: Combination and Model Size

The two changes that help are combined on 0.8B. Then the combination is rerun on 2B.

### 1. Combination on 0.8B

This run has 32 prompts per step and group revision (`scaling_qwen0.8b_grpo_lr1e-5_prompts32_group_revision`), for 2,400 steps.

![Acc@0.5: a larger batch and group revision, alone and together](figures/combination_curves.png)

The tables are at equal rollout samples, so a 32-prompt trunk is at half the steps of a 16-prompt trunk.

At the samples of 300 base steps:

| Run | Acc@0.5 | Acc@0.9 | Mean IoU | Wrong obj. | T=1 | Pass@4 | Sec. / step |
|---|---|---|---|---|---|---|---|
| Base, 300 steps | **84.26** | 53.53 | 77.48 | 7.58 | **83.50** | 86.98 | 4.6 |
| 32 prompts per step, 150 steps | 83.35 | 51.59 | 76.40 | 8.07 | 83.33 | 87.47 | 9.8 |
| Group revision, 300 steps | 84.08 | **53.91** | **77.54** | 7.67 | 83.42 | 88.22 | 4.6 |
| 32 prompts per step + group revision, 150 steps | 83.98 | 51.98 | 77.12 | **7.41** | 82.86 | **88.44** | 9.7 |

At the samples of 2,400 base steps:

| Run | Acc@0.5 | Acc@0.9 | Mean IoU | Wrong obj. | T=1 | Pass@4 | Sec. / step |
|---|---|---|---|---|---|---|---|
| Base, 2,400 steps | 86.18 | 57.39 | 79.46 | 6.61 | 85.54 | 88.11 | 4.6 |
| 32 prompts per step, 1,200 steps | 85.93 | 56.82 | 79.38 | 6.43 | **85.64** | 89.00 | 9.8 |
| Group revision, 2,400 steps | 86.19 | 57.11 | 79.45 | 6.14 | 85.52 | 89.22 | 4.6 |
| 32 prompts per step + group revision, 1,200 steps | **87.02** | **58.11** | **80.12** | **6.06** | 85.37 | **89.80** | 9.7 |

At the samples of 4,800 base steps:

| Run | Acc@0.5 | Acc@0.9 | Mean IoU | Wrong obj. | T=1 | Pass@4 | Sec. / step |
|---|---|---|---|---|---|---|---|
| Base, 4,800 steps | 86.61 | 58.26 | 79.93 | 6.42 | 85.64 | 88.36 | 4.6 |
| 32 prompts per step, 2,400 steps | 87.13 | 58.58 | 80.38 | **5.90** | **86.71** | 89.53 | 9.8 |
| 32 prompts per step + group revision, 2,400 steps | **87.30** | **58.70** | **80.48** | 6.06 | 86.24 | **89.78** | 9.7 |

- **The combination is the best 0.8B recipe.** At the largest budget it has the highest Acc@0.5, Acc@0.9, Mean IoU and Pass@4 of all eleven 0.8B trunks.
- **Against the base at equal samples** it is +0.7 Acc@0.5, +0.4 Acc@0.9 and +1.4 Pass@4.
- **It helps efficiency more than the ceiling.** At half the rollout samples it already beats the base at 2,400 steps. Its trunk is flat from step 1,600 on (87.1–87.5).
- **The Pass@4 gains add up.** With group revision the 32-prompt trunk has a higher Pass@4 at every budget (+0.2 to +1.6).

### 2. Model Size: the Combination on 2B

The same recipe on Qwen3.5-2B (`scaling_qwen2b_grpo_lr1e-5_prompts32_group_revision`), to 2,400 steps. It is compared with the 2B base trunk at equal rollout samples.

![Acc@0.5 on 2B: the combination against the base](figures/combination_curves_qwen2b.png)

At the samples of 300 base steps:

| Run | Acc@0.5 | Acc@0.9 | Mean IoU | Wrong obj. | T=1 | Pass@4 | Sec. / step |
|---|---|---|---|---|---|---|---|
| Base, 300 steps | 87.98 | **62.92** | **81.70** | 5.96 | **87.86** | 90.84 | 7.4 |
| 32 prompts per step + group revision, 150 steps | **88.05** | 60.46 | 81.28 | **5.52** | 87.79 | **92.07** | 15.7 |

At the samples of 2,400 base steps:

| Run | Acc@0.5 | Acc@0.9 | Mean IoU | Wrong obj. | T=1 | Pass@4 | Sec. / step |
|---|---|---|---|---|---|---|---|
| Base, 2,400 steps | 89.91 | 65.21 | 83.42 | 4.67 | 88.76 | 91.58 | 7.7 |
| 32 prompts per step + group revision, 1,200 steps | **90.46** | **65.47** | **83.94** | **4.13** | **89.63** | **93.07** | 15.7 |

At the samples of 4,800 base steps:

| Run | Acc@0.5 | Acc@0.9 | Mean IoU | Wrong obj. | T=1 | Pass@4 | Sec. / step |
|---|---|---|---|---|---|---|---|
| Base, 4,800 steps | 90.74 | 66.00 | 84.19 | **4.04** | **90.30** | 92.53 | 7.7 |
| 32 prompts per step + group revision, 2,400 steps | **90.84** | **66.14** | **84.26** | 4.09 | 89.65 | **93.11** | 15.7 |

- **The efficiency gain carries over to 2B.** At the samples of 2,400 base steps the combination is +0.6 Acc@0.5, +0.3 Acc@0.9 and +1.5 Pass@4 above the base.
- **The ceiling gain does not.** At the largest budget it is +0.1 Acc@0.5, +0.1 Acc@0.9 and +0.6 Pass@4, against +0.7, +0.4 and +1.4 on 0.8B. T=1 is 0.7 lower.
- **Pass@4 is higher at every budget** (+0.6 to +1.5). It is above the zero-shot 91.9 from 150 steps on, where the base needs 4,800 steps. Greedy Acc@0.5 is higher at every budget too, by 0.1 to 0.6.
- **The combination slows first.** It gains 0.4 Acc@0.5 on its last doubling, where the base still gains 0.8. Its last three snapshots still rise (90.6, 90.9, 91.0).
- **The KL is the same as on the base trunk:** a median of 0.08–0.09 at steps 1,200 and 2,400 on both.

### 3. Summary

The combination minus the base of the same model, at equal rollout samples, as Acc@0.5 / Acc@0.9 / Pass@4:

| Rollout samples of | Combination steps | Qwen3.5-0.8B | Qwen3.5-2B |
|---|---|---|---|
| 300 base steps | 150 | −0.3 / −1.6 / +1.5 | +0.1 / −2.5 / +1.2 |
| 600 base steps | 300 | +0.3 / −0.6 / +1.7 | +0.6 / 0.0 / +0.8 |
| 1,200 base steps | 600 | +0.8 / 0.0 / **+2.1** | +0.4 / −0.2 / **+1.5** |
| 2,400 base steps | 1,200 | **+0.8** / **+0.7** / +1.7 | **+0.6** / **+0.3** / **+1.5** |
| 4,800 base steps | 2,400 | +0.7 / +0.4 / +1.4 | +0.1 / +0.1 / +0.6 |

- **The same pattern holds on both models.** The combination costs tight boxes at the smallest budget, is furthest ahead at the samples of 1,200–2,400 base steps, and the gap narrows at the largest budget.
- **Pass@4 is the stable gain:** +1.4 to +2.1 on 0.8B and +0.6 to +1.5 on 2B, at every budget.
- **The Acc@0.5 gain is smaller:** up to +0.8 on 0.8B and +0.6 on 2B.
- **On 2B the gain is in efficiency.** The 2B base is still rising, so at 4,800 steps the two trunks are level on greedy accuracy.
- **Model size is still the larger lever.** The 2B base at 300 steps (88.0) is above the best 0.8B recipe at its largest budget (87.3).

## Findings

Dev subset, one seed per run. Acc@0.5 and Acc@0.9 are windowed. Pass@4 is 60 steps past the budget.

1. **Scaling with steps and model size.** More steps and a larger model both raise the score, and the curve can be extrapolated one doubling ahead ([Scaling with Steps and Model Size](#scaling-with-steps-and-model-size)).

   | Model | Zero-shot | 300 steps | 1,200 steps | 4,800 steps | Pass@4 at 4,800 |
   |---|---|---|---|---|---|
   | Qwen3.5-0.8B | 78.84 | 84.26 | 85.06 | 86.61 | 88.36 |
   | Qwen3.5-2B | **84.82** | **87.98** | **89.13** | **90.74** | **92.53** |

   - 0.8B flattens on Acc@0.5 after 2,400 steps (+0.4 on the last doubling). 2B still gains 0.8 on its last doubling.
   - More steps do not replace a larger model. 2B after 50 steps (87.2) is above 0.8B after 4,800 (86.7).
   - A fit on steps 50 to 2,400 predicts Acc@0.5 at 4,800 steps within 0.1 point for both models.

2. **Learning-rate decay.** A 60-step decay at the end of a constant-rate run works, and its effect is small ([Learning-Rate Decay](#learning-rate-decay)).
   The table is the decay branch end minus its control end. The control is 60 steps at the constant rate from the same trunk state.

   | Trunks | Pairs | Acc@0.5 | Acc@0.9 | Pass@4 |
   |---|---|---|---|---|
   | Stable 0.8B, all branch steps | 39 | +0.15 | +0.19 | +0.11 |
   | Stable 0.8B, steps 150–300 | 11 | +0.20 | **+0.57** | **+0.24** |
   | Stable 0.8B, steps 600–1,200 | 18 | +0.04 | 0.00 | −0.02 |
   | Stable 0.8B, steps 2,400–4,800 | 10 | **+0.27** | +0.10 | +0.20 |
   | 2B | 10 | +0.13 | +0.08 | +0.09 |

   - The gain is early and late in training, and absent in the middle. The phase differences are about two standard errors.
   - It is too small to change the order of any two runs.
   - Decay length and shape make no difference.

3. **Recipe: stability and efficiency.** The KL penalty is needed, and the SFT start speeds up short runs. The ceiling stays the same. Differences against the base at 2,400 steps, as Acc@0.5 / Acc@0.9 / Pass@4 ([Recipe: Stability and Efficiency](#recipe-stability-and-efficiency)).

   | Change | Against the base | Efficiency | Ceiling |
   |---|---|---|---|
   | lr 2e-5 | −1.2 / −2.7 / −0.6 | worse | lower |
   | LoRA rank 256, same learning rate | −4.6 / −7.3 / −4.9 | worse | lower |
   | No KL penalty | −3.2 / −4.1 / −3.8 | worse | lower |
   | KL-reference reset | −0.1 / −0.4 / −0.4 | – | the same |
   | **SFT start** | 0.0 / −0.2 / +0.2 | **better** up to 1,200 steps | the same |

   - Without the KL penalty the KL grows to 34 and the policy loses its sampling diversity.
   - The SFT start is the one change that is only efficiency: +2.3 Acc@0.9 at 300 steps, level at 2,400.

4. **Recipe: raising the ceiling.** The larger batch raises greedy accuracy slightly in long runs, and the diversity changes raise Pass@4. Differences against the base at the largest budget, as Acc@0.5 / Acc@0.9 / Pass@4; the 32-prompt run is at equal rollout samples ([Recipe: Raising the Ceiling](#recipe-raising-the-ceiling)).

   | Change | Against the base | Efficiency | Ceiling |
   |---|---|---|---|
   | **32 prompts per step** | +0.5 / +0.3 / +1.2 | the same | slightly higher |
   | Rollouts at temperature 1.2 | +0.2 / −1.2 / +0.4 | the same | lower on Acc@0.9 |
   | Group revision | 0.0 / −0.3 / +1.1 | the same | higher on Pass@4 only |
   | No std scaling | −0.9 / −6.5 / +1.2 | worse | higher on Pass@4, lower on Acc@0.9 |

   - Changes to sample diversity move Pass@4, not greedy accuracy.
   - The larger batch is the one change that needs a long run to show. It is behind at small budgets and ahead where the base has flattened.

5. **Verification: combination and model size.** The larger batch and group revision together are the best 0.8B recipe. On 2B they help efficiency, not the ceiling ([Verification: Combination and Model Size](#verification-combination-and-model-size)).

   | Run, at the samples of 4,800 base steps | Acc@0.5 | Acc@0.9 | Pass@4 |
   |---|---|---|---|
   | 0.8B base, 4,800 steps | 86.61 | 58.26 | 88.36 |
   | 0.8B, 32 prompts per step, 2,400 steps | 87.13 | 58.58 | 89.53 |
   | 0.8B, 32 prompts per step + group revision, 2,400 steps | 87.30 | 58.70 | 89.78 |
   | 2B base, 4,800 steps | 90.74 | 66.00 | 92.53 |
   | 2B, 32 prompts per step + group revision, 2,400 steps | **90.84** | **66.14** | **93.11** |

   - On 0.8B the combination is +0.7 / +0.4 / +1.4 above the base. On 2B it is +0.1 / +0.1 / +0.6.
   - It is mostly an efficiency gain. At half the rollout samples it is +0.8 Acc@0.5 above the base on 0.8B and +0.6 on 2B, with +1.5 to +1.7 Pass@4.
   - Pass@4 is higher at every budget on both models.

6. **Recipe to use.** What the five findings add up to:

   - **Use the larger model first.** 300 steps on 2B beat every 0.8B run, at 1.7 times the cost per step.
   - **Keep the base settings:** lr 1e-5, LoRA rank 64 and the KL penalty with β 0.04.
   - **Add 32 prompts per step and group revision.** At equal training time they are never clearly worse after the smallest budget, and they raise Pass@4.
   - **A final 60-step decay is optional.** It adds about 0.15 point.
   - **Start from SFT only for runs under 1,200 steps.**
   - **Extrapolate Acc@0.5 one doubling ahead with the fitted curve,** from a fit that reaches at least 2,400 steps.

## Reproduce

From `03-post-training/`:

```bash
# a trunk to 2,400 steps, with its dev curve and a 60-step decay branch from every kept trunk state
bash studies/rl_scaling/src/run_scaling.sh scaling_qwen0.8b_grpo_lr1e-5 2400

# continue the same trunk to 4,800 steps; only the new part is trained, scored and branched
bash studies/rl_scaling/src/run_scaling.sh scaling_qwen0.8b_grpo_lr1e-5 4800

# a recipe trunk, and the 2B verification run
bash studies/rl_scaling/src/run_scaling.sh scaling_qwen0.8b_grpo_lr1e-5_prompts32_group_revision 2400
bash studies/rl_scaling/src/run_scaling.sh scaling_qwen2b_grpo_lr1e-5_prompts32_group_revision 2400

# the scaling figure: trunks with their decay branches
python studies/rl_scaling/src/plot_scaling_curves.py --trunks scaling_qwen0.8b_grpo_lr1e-5 scaling_qwen2b_grpo_lr1e-5 \
    --labels "Qwen3.5-0.8B" "Qwen3.5-2B" --branches

# a recipe or verification figure: trunks only, up to six (--start_steps places a trunk that continues another one)
python studies/rl_scaling/src/plot_scaling_curves.py --trunks scaling_qwen0.8b_grpo_lr1e-5 scaling_qwen0.8b_grpo_lr1e-5_prompts32 \
    --labels "Base" "32 prompts per step" --output studies/rl_scaling/figures/recipe_raising_ceiling.png
python studies/rl_scaling/src/plot_scaling_curves.py --trunks scaling_qwen2b_grpo_lr1e-5 scaling_qwen2b_grpo_lr1e-5_prompts32_group_revision \
    --labels "Base (16 prompts per step)" "32 prompts per step + group revision" --output studies/rl_scaling/figures/combination_curves_qwen2b.png

# every 0.8B recipe in one figure
python studies/rl_scaling/src/plot_recipe_overview.py

# the score tables: windowed scores from trunk snapshots, sampled scores from the control ends
python studies/rl_scaling/src/budget_scores.py

# the fitted curve: fit to 2,400 steps, extrapolate to 9,600, later snapshots as the check
python studies/rl_scaling/src/plot_scaling_fit.py --trunks scaling_qwen0.8b_grpo_lr1e-5 scaling_qwen2b_grpo_lr1e-5 \
    --labels "Qwen3.5-0.8B" "Qwen3.5-2B"

# 60 more steps at the constant rate from every kept trunk state: the sampled scores of a budget, and the control of its decay branch
bash studies/rl_scaling/src/run_decay_controls.sh scaling_qwen0.8b_grpo_lr1e-5

# what the short decay adds: every decay branch against its control
python studies/rl_scaling/src/plot_decay_effect.py
```

## Reference

### Papers

- How RL Reshapes LLM Reasoning: Transferability, Coverage, and Scaling Laws (202610): [arXiv](https://arxiv.org/abs/2610.04158)
- The Art of Scaling Reinforcement Learning Compute for LLMs, ScaleRL (202510): [arXiv](https://arxiv.org/abs/2510.13786)
- Scaling Behaviors of LLM Reinforcement Learning Post-Training (202509): [arXiv](https://arxiv.org/abs/2509.25300)
- Predictive Scaling Laws for Efficient GRPO Training of Large Reasoning Models (202507): [arXiv](https://arxiv.org/abs/2507.18014)
- ProRL, Prolonged Reinforcement Learning Expands Reasoning Boundaries (202505): [arXiv](https://arxiv.org/abs/2505.24864)
- Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model? (202504): [arXiv](https://arxiv.org/abs/2504.13837)
- Understanding R1-Zero-Like Training, Dr. GRPO (202503): [arXiv](https://arxiv.org/abs/2503.20783)
- DAPO, open-source LLM RL at scale (202503): [arXiv](https://arxiv.org/abs/2503.14476)
- Understanding Warmup-Stable-Decay Learning Rates: A River Valley Loss Landscape Perspective (202410): [arXiv](https://arxiv.org/abs/2410.05192)
- Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations (202405): [arXiv](https://arxiv.org/abs/2405.18392)

### Code

- epfml/schedules-and-scaling: [GitHub](https://github.com/epfml/schedules-and-scaling)
