# Visual Grounding with Reinforcement Learning

### Post-training a small vision-language model for visual grounding with GRPO, its variants, and distillation.

We train Qwen3.5-0.8B to output the box of the object a phrase refers to, on RefCOCO, RefCOCO+ and RefCOCOg.
We start with GRPO and an IoU reward, then test variants of the GRPO objective and sampling, further RL techniques such as SFT before GRPO,
and distillation from Qwen3.5-2B and Qwen3.5-4B teachers, including a teacher that is itself trained with GRPO.
GRPO lifts test Acc@0.5 from 77.31 to 82.59. The best model, SFT followed by GRPO, reaches 84.09, level with zero-shot Qwen3.5-2B.
Distillation from the GRPO-trained teacher comes close without any gold box for the student. Takeaways (details in [Findings](#findings)):

1. **Tuning GRPO with an IoU reward.** Over three learning rates, two schedules and three rewards, lr 1e-5 with warmup-stable-decay and plain IoU is best.
   It lifts test Acc@0.5 from 77.31 to 82.59. GRPO makes the policy sharper, but not broader.
2. **Testing variants of the GRPO objective and sampling.** Of five variants and three combinations, token-level loss is the best, with a small gain on dev and a clearer one on test.
   Hard-prompt sampling and rollout reuse help slightly, dropping std scaling and clip-higher hurt, and the gains do not add up when combined.
3. **Adding other RL techniques around GRPO.** SFT on gold boxes before GRPO gives the best RL model (test 84.09), with tighter boxes.
   Group revision and a quantile-ranked reward do not raise accuracy.
4. **Distilling from larger and RL-trained teachers, without gold boxes.** Off-policy, then on-policy distillation from a zero-shot 4B teacher ends slightly below GRPO.
   Training a 2B teacher with GRPO first lifts its student to the level of GRPO on 0.8B itself (test 83.91 against 83.97).
5. **Scaling GRPO with more steps and a larger model.** The follow-up study [RL Scaling](../rl_scaling/README.md) trains 0.8B and 2B for up to 4,800 steps.
   More steps and a larger model both help, and the larger model helps more. No recipe change clearly raises greedy accuracy.

![Test Acc@0.5](figures/summary_test.png)

## Setup

- **Task:** given an image and a phrase ("man on the right"), output one box. Data: `jxu124/refcoco`, `refcocoplus` and `refcocog`, with COCO train2014 images.
- **Metric:** Acc@0.5 (box IoU ≥ 0.5; an unparseable answer is wrong), averaged over the splits of a dataset, then over the three datasets.
- **Model:** Qwen3.5-0.8B (instruct, multimodal), thinking off. It answers `{"bbox_2d": [x1, y1, x2, y2], "label": "<expression>"}` on a 0–1000 scale.
- **Training data:** 6,000 leakage-filtered train expressions per dataset (18,000 in total).
- **GRPO** (`src/grpo.py`, `configs/_base.yaml`): 300 steps × 16 prompts × 8 samples at T=1; IoU reward; advantage = (reward − group mean) / group std.
  One update per rollout batch. KL penalty to the start model, β 0.04. AdamW, lr 1e-5, warmup-stable-decay.
- **LoRA:** r=64, alpha 128, all linear layers (53M trained parameters). Rollouts run in vLLM in the same process.
- **Cost:** 24 minutes per run on one RTX 5090 (32 GB).

## Protocol

| Set | Splits | Expressions | Use |
|---|---|---|---|
| train | leakage-filtered train | 18,000 drawn from 287,604 | training |
| dev subset | 1,500 per val split, fixed (seed 0) | 4,500 | checkpoint curves and tuning |
| dev | RefCOCO val, RefCOCO+ val, RefCOCOg val | 26,488 | confirming selected models |
| test | RefCOCO testA/B, RefCOCO+ testA/B, RefCOCOg test | 30,969 | final numbers |

- Runs are compared on the dev subset, at their best checkpoint by greedy Acc@0.5. Only selected models go to full dev and test, once.
- **Noise.** One standard error of a subset score is about 0.55, and each run has one seed. Gaps under 0.7 are ties, and a change is kept only if it gains more than 0.7.
- The leakage filter drops train objects whose image is in any eval split of any of the three datasets.
- In the tables, T=1 is the mean Acc@0.5 of 4 samples at temperature 1, Pass@4 the share of prompts where at least one of them hits, and Wrong obj. the share of greedy boxes with IoU < 0.1.

## Baselines

| System | RefCOCO val | RefCOCO+ val | RefCOCOg val | **Dev** | Test |
|---|---|---|---|---|---|
| Qwen3.5-0.8B | 82.86 | 72.18 | 79.06 | 78.03 | 77.31 |
| Qwen3.5-2B | **87.75** | **80.10** | **85.76** | **84.54** | **83.86** |

- On the dev subset 0.8B scores 78.84 greedy, 69.80 at T=1, and 87.27 Pass@4. The right box is usually reachable, so RL can gain by sharpening alone.
- Half of the misses box another object (IoU < 0.1). Errors are mostly language: negation, ordinals and attributes.
- RefCOCO+ (no location words) is the weakest dataset, and where 2B leads most (+7.9).

## GRPO

### 1. Learning Rate and Schedule

Three learning rates × two schedules. Cosine decays to zero. WSD (warmup-stable-decay) holds the peak, then decays linearly over the last 60 steps.

Dev subset, greedy Acc@0.5:

| Run | 0 | 50 | 100 | 150 | 200 | 250 | 300 |
|---|---|---|---|---|---|---|---|
| `grounding_lr5e-6_cosine` | 78.84 | 82.00 | 83.04 | 83.20 | 83.62 | 83.69 | 83.58 |
| `grounding_lr5e-6_wsd` | 78.84 | 82.47 | 83.00 | 83.27 | 83.47 | 83.40 | 84.49 |
| `grounding_lr1e-5_cosine` | 78.84 | 82.29 | 83.18 | 83.89 | 84.29 | 84.11 | 84.02 |
| `grounding_lr1e-5_wsd` | 78.84 | 82.80 | 83.29 | 84.38 | **84.53** | 83.96 | 84.42 |
| `grounding_lr2e-5_cosine` | 78.84 | 81.42 | 81.76 | 81.67 | 83.00 | 84.07 | 83.96 |
| `grounding_lr2e-5_wsd` | 78.84 | 81.60 | 82.04 | 83.60 | 82.56 | 83.80 | 84.44 |

![Dev subset Acc@0.5 by learning rate and schedule](figures/dev_curves_lr_schedule.png)

Each run's best checkpoint:

| Run | Acc@0.5 | Acc@0.9 | Mean IoU | Wrong obj. | T=1 | Pass@4 | Mean KL |
|---|---|---|---|---|---|---|---|
| Qwen3.5-0.8B | 78.84 | 45.69 | 72.45 | 9.87 | 69.80 | 87.27 | – |
| `grounding_lr5e-6_cosine` | 83.69 | 52.64 | 77.16 | 7.22 | 81.84 | 88.16 | 0.081 |
| `grounding_lr5e-6_wsd` | 84.49 | 53.87 | 77.84 | **6.80** | 82.64 | 88.20 | 0.075 |
| `grounding_lr1e-5_cosine` | 84.29 | 53.44 | 77.53 | 7.22 | 82.61 | 87.42 | 0.080 |
| `grounding_lr1e-5_wsd` | **84.53** | **54.20** | **77.91** | 7.04 | 82.59 | **88.22** | 0.072 |
| `grounding_lr2e-5_cosine` | 84.07 | 54.07 | 77.40 | 7.58 | **83.55** | 86.98 | 0.103 |
| `grounding_lr2e-5_wsd` | 84.44 | 53.18 | 77.44 | 7.36 | 82.94 | 86.87 | 0.156 |

- **Learning rate.** With WSD all three end level (84.4–84.5). 1e-5 gets there fastest: 84.38 at step 150, against 83.27 and 83.60.
- **2e-5 is unstable.** Its KL spikes to 3–6, and its Pass@4 falls below the base model's.
- **Schedule.** WSD ends higher at all three learning rates (+0.9, +0.4, +0.5). Each gap is within the noise; the same sign three times is the evidence.
- WSD gains in its decay phase: +0.5 to +1.1 from step 250 to 300. Cosine is flat after step 200.
- **Training sharpens.** T=1 rises from 69.8 to 82–84. Pass@4 moves by at most 1 point.
- Selected: lr 1e-5 with WSD. It is flat within noise from step 150 on.

### 2. Reward Design

Three rewards under the selected setup:

| Run | Reward | Definition |
|---|---|---|
| `grounding_lr1e-5_wsd` | IoU | IoU of the box |
| `grounding_reward_iou_hit` | IoU + hit | IoU, plus 1 if IoU ≥ 0.5 |
| `grounding_reward_giou` | GIoU | (generalized IoU + 1) / 2 |

What each reward pays for the same box:

| Box | IoU | IoU + hit | GIoU |
|---|---|---|---|
| Tight hit (IoU 0.975) | 0.98 | 1.98 | 0.99 |
| Loose hit (IoU 0.70) | 0.70 | 1.70 | 0.85 |
| Right object, too loose (IoU 0.40) | 0.40 | 0.40 | 0.70 |
| Miss next to the target | 0 | 0 | 0.49 |
| Miss far away | 0 | 0 | 0.06 |

Advantages are standardized inside each group, so shifting or scaling a reward changes nothing. Only its shape matters.

Dev subset, greedy Acc@0.5:

| Reward | 0 | 50 | 100 | 150 | 200 | 250 | **300** |
|---|---|---|---|---|---|---|---|
| IoU | 78.84 | 82.80 | 83.29 | 84.38 | **84.53** | 83.96 | 84.42 |
| IoU + hit | 78.84 | 82.76 | 82.91 | 83.20 | 83.64 | 83.91 | 84.51 |
| GIoU | 78.84 | 82.60 | 82.73 | 83.44 | 83.78 | 83.33 | 83.04 |

![Dev subset Acc@0.5 by reward](figures/dev_curves_reward.png)

Each run's best checkpoint:

| Reward | Acc@0.5 | Acc@0.9 | Mean IoU | Wrong obj. | T=1 | Pass@4 | Mean KL |
|---|---|---|---|---|---|---|---|
| Qwen3.5-0.8B | 78.84 | 45.69 | 72.45 | 9.87 | 69.80 | 87.27 | – |
| IoU | **84.53** | 54.20 | 77.91 | **7.04** | 82.59 | **88.22** | 0.072 |
| IoU + hit | 84.51 | **54.84** | **78.01** | 7.18 | **83.42** | 88.07 | 0.086 |
| GIoU | 83.78 | 54.00 | 77.17 | 7.82 | 82.14 | 86.00 | 0.123 |

- **IoU + hit ties IoU** (84.51 vs 84.53). A bonus at the metric threshold adds nothing.
- **GIoU is worse:** 0.8 lower at its best checkpoint and 1.4 lower at the end. Its KL spikes to 7.7 after step 200.
- GIoU pays misses for being near the target. That does not teach which object is meant: the wrong-object rate stays at 7.8%.
- Plain IoU already lowers the wrong-object rate from 9.9% to 7.0%.
- Selected: IoU, the simplest of the tied rewards.

### 3. Dev Subset Summary

![Dev subset Acc@0.5 up to GRPO](figures/summary_grpo.png)

### 4. Test Results

The selected model, `grounding_lr1e-5_wsd` at step 200 (Qwen3.5-0.8B + GRPO below), on full dev and test:

| System | Dev subset | **Dev** | **Test** |
|---|---|---|---|
| Qwen3.5-0.8B | 78.84 | 78.03 | 77.31 |
| Qwen3.5-0.8B + GRPO | **84.53** | **83.67** | **82.59** |

- GRPO adds 5.6 on dev and 5.3 on test.
- Full dev is 0.9 below the dev subset. The base model shows the same offset (0.8), so the subset is slightly easier, not overfitted.
- The final checkpoint (step 300) scores dev 83.36 and test 82.82: the same within noise.

## GRPO Variants

Changes to the GRPO objective and its sampling. Each one is applied to the model of [GRPO](#grpo) alone, except clip-higher, which needs reuse rollouts.

### 1. Methods

| Variant | What changes |
|---|---|
| No std scaling ([Dr. GRPO](https://arxiv.org/abs/2503.20783)) | The advantage is reward − group mean. It is not divided by the group std. Run twice: with the KL penalty (β 0.04) and without it (β = 0) |
| Hard-prompt sampling (after [DAPO](https://arxiv.org/abs/2503.14476) dynamic sampling) | 45,000 train prompts are scored once, with 4 base-model samples each. Training uses only the 42.5% of prompts where the 4 samples disagree on a hit. All-hit and all-miss prompts are dropped |
| Reuse rollouts ([µ-GRPO](https://arxiv.org/pdf/2605.17570)) | 2 gradient updates per rollout batch, not 1. The second update uses the PPO clip (0.8–1.2). 300 rollout batches, 600 updates |
| Clip-higher ([DAPO](https://arxiv.org/abs/2503.14476)) | On top of reuse rollouts: the upper clip moves from 1.2 to 1.28, the lower stays at 0.8. With 1 update per batch no clip acts, so it cannot be tested alone |
| Token-level loss ([Dr. GRPO](https://arxiv.org/abs/2503.20783), [DAPO](https://arxiv.org/abs/2503.14476)) | The loss is averaged over all answer tokens of the batch. The default averages inside each answer first, then over answers |

### 2. Dev Subset Results

Dev subset, greedy Acc@0.5:

| Stack | 0 | 50 | 100 | 150 | 200 | 250 | 300 |
|---|---|---|---|---|---|---|---|
| GRPO (`grounding_lr1e-5_wsd`) | 78.84 | 82.80 | 83.29 | 84.38 | 84.53 | 83.96 | 84.42 |
| + no std scaling (`grounding_variant_no_std_scaling`) | 78.84 | 82.11 | 81.58 | 82.49 | 83.29 | 83.60 | 83.02 |
| + no std scaling, KL β = 0 (`grounding_variant_no_std_scaling_beta0`) | 78.84 | 81.02 | 76.40 | 81.91 | 82.71 | 81.87 | 82.93 |
| + hard-prompt sampling (`grounding_variant_hard_prompts`) | 78.84 | 82.58 | 84.11 | 83.73 | 83.62 | 84.67 | 84.33 |
| + reuse rollouts (`grounding_variant_reuse_rollouts`) | 78.84 | 82.33 | 83.07 | 83.22 | 83.36 | 83.51 | 84.73 |
| + reuse rollouts, clip-higher (`grounding_variant_reuse_clip_higher`) | 78.84 | 82.24 | 83.80 | 82.67 | 83.44 | 82.69 | 83.87 |
| + token-level loss (`grounding_variant_token_loss`) | 78.84 | 82.96 | 82.80 | 83.53 | 84.22 | 84.07 | 84.89 |

![Dev subset Acc@0.5 by GRPO variant](figures/dev_curves_grpo_variants.png)

Each stack's best checkpoint:

| Stack | Acc@0.5 | Acc@0.9 | Mean IoU | Wrong obj. | T=1 | Pass@4 | Mean KL |
|---|---|---|---|---|---|---|---|
| Qwen3.5-0.8B | 78.84 | 45.69 | 72.45 | 9.87 | 69.80 | 87.27 | – |
| GRPO | 84.53 | 54.20 | 77.91 | 7.04 | 82.59 | 88.22 | 0.072 |
| + no std scaling | 83.60 | 48.98 | 76.58 | **6.73** | 80.06 | **88.58** | 0.017 |
| + no std scaling, KL β = 0 | 82.93 | 49.47 | 76.01 | 7.71 | 82.76 | 84.51 | 3.3 (median 0.56) |
| + hard-prompt sampling | 84.67 | 54.84 | 77.94 | 7.16 | **83.83** | 87.38 | 0.102 |
| + reuse rollouts | 84.73 | 53.87 | 78.12 | 6.80 | 83.76 | 88.13 | 0.088 |
| + reuse rollouts, clip-higher | 83.87 | 53.49 | 77.10 | 7.78 | 82.89 | 86.78 | 0.092 |
| + token-level loss | **84.89** | **55.20** | **78.24** | 7.27 | 83.47 | 87.84 | 0.097 (median 0.070) |

Hard-prompt sampling, reuse rollouts and token-level loss are slightly above plain GRPO (+0.1 to +0.4), inside the noise (0.7). No std scaling and clip-higher are below. Clip-higher is compared with reuse rollouts; all others with the base.
Token-level loss is kept as the base for the later sections, after the full dev and test scores in [part 5](#5-test-results).

#### No std scaling: worse

- **Boxes tighten far less:** Acc@0.9 is 49.0 against 54.2. It also sharpens least (T=1 80.1).
- Why: among samples that already hit, IoU differs only a little. Dividing by the group std turns these small gaps into a full-size signal. That signal is what tightens boxes.
- The KL penalty is not the cause. With β 0.04 the policy moves 4× less than the base (KL 0.017 vs 0.072). With β = 0 training becomes unstable: the KL spikes to 499, accuracy falls to 76.40 at step 100, and Pass@4 ends at 84.5.

#### Hard-prompt sampling: slightly better

| 4 base-model samples of a prompt | Share of 45,000 train prompts |
|---|---|
| all hit | 44.1% |
| disagree (the prompts trained on) | 42.5% |
| all miss | 13.3% |

- **Slightly better:** 84.67 against 84.53, inside the noise. The run starts faster (84.11 at step 100, against 83.29).
- The easy prompts are not wasted. They carry the box-tightening signal.
- Not kept: +0.1 does not justify the extra scoring pass (17 min).

#### Reuse rollouts: slightly better, at 1.86× the time

Seconds per step, mean over the run:

| Run | Rollout | Update | **Step total** |
|---|---|---|---|
| `grounding_lr1e-5_wsd` (1 update per step) | 0.92 | 3.79 | **4.73** |
| `grounding_variant_reuse_rollouts` (2 updates per step) | 0.93 | 7.82 | **8.78** (1.86×) |

- **Slightly better at 1.86× the time:** 84.73 against 84.53, inside the noise.
- Rollouts are only 19% of a step here, because answers are short. The update is the slow part, and reuse doubles it.
- Reuse pays when rollouts dominate the step, as with long reasoning answers. Here it is the reverse.

#### Clip-higher: worse

Clipping statistics of the second update, mean over the run:

| Run | Mean importance ratio | Tokens outside the clip range | Largest share in one step |
|---|---|---|---|
| `grounding_variant_reuse_rollouts` (clip 0.8–1.2) | 1.003 | not logged | not logged |
| `grounding_variant_reuse_clip_higher` (clip 0.8–1.28) | 1.003 | 1.5% | 2.9% |

- **0.9 below plain reuse** (83.87 vs 84.73).
- One update at lr 1e-5 moves the policy very little: 98.5% of tokens stay inside the clip range. Moving the upper bound changes almost no gradient.
- A looser clip matters with many updates per batch, where the clip holds back rare tokens. Here it is nearly idle.

#### Token-level loss: slightly better, kept as the base

- **Slightly better:** 84.89 against 84.53, inside the noise. It has the highest Acc@0.5 and Acc@0.9 (55.2) of all variants.
- The two loss averages only differ when answers differ in length. Here they hardly do: every answer is one JSON box, and the 8 samples of a prompt have identical lengths in 38–45% of groups.
- The fix matters when the answers of one prompt vary widely in length, as in reasoning tasks. Here there is no length bias to remove.
- Side effect: the largest KL spike is 4.2 (step 63), against 0.33 for the base. The median KL is the same (0.070 vs 0.073).
- Kept as the base: it has the best full dev and test of all stacks, at no extra cost.

### 3. Combinations

The three variants that were slightly better are also tried together.:

| Step | Combination | Why this one |
|---|---|---|
| 1 | hard-prompt sampling + token-level loss (`grounding_combo_hard_token`) | both cost no extra time, and they change different things: the prompts and the loss average |
| 2 | token-level loss + reuse rollouts (`grounding_combo_token_reuse`) | step 1 did not beat token-level loss alone, so reuse is added without hard prompts |
| 3 | token-level loss + mixed sampling (`grounding_combo_mixed_token`) | step 1 is the best combination; its hard prompts are replaced by half hard, half uniform prompts |

Dev subset, greedy Acc@0.5:

| Stack | 0 | 50 | 100 | 150 | 200 | 250 | 300 |
|---|---|---|---|---|---|---|---|
| GRPO (`grounding_lr1e-5_wsd`) | 78.84 | 82.80 | 83.29 | 84.38 | 84.53 | 83.96 | 84.42 |
| + token-level loss (`grounding_variant_token_loss`) | 78.84 | 82.96 | 82.80 | 83.53 | 84.22 | 84.07 | 84.89 |
| + hard-prompt sampling + token-level loss (`grounding_combo_hard_token`) | 78.84 | 83.56 | 84.64 | 83.98 | 84.29 | 84.53 | 84.82 |
| + token-level loss + reuse rollouts (`grounding_combo_token_reuse`) | 78.84 | 82.93 | 83.53 | 82.73 | 83.56 | 83.40 | 83.64 |
| + token-level loss + mixed sampling (`grounding_combo_mixed_token`) | 78.84 | 81.96 | 82.40 | 83.80 | 84.36 | 84.13 | 84.31 |

![Dev subset Acc@0.5 by GRPO variant combination](figures/dev_curves_grpo_combinations.png)

Each stack's best checkpoint:

| Stack | Acc@0.5 | Acc@0.9 | Mean IoU | Wrong obj. | T=1 | Pass@4 | Mean KL |
|---|---|---|---|---|---|---|---|
| GRPO | 84.53 | 54.20 | 77.91 | **7.04** | 82.59 | **88.22** | 0.072 |
| + token-level loss | **84.89** | **55.20** | **78.24** | 7.27 | 83.47 | 87.84 | 0.097 |
| + hard-prompt sampling + token-level loss | 84.82 | 54.64 | 78.10 | 7.38 | **84.03** | 87.56 | 0.088 |
| + token-level loss + reuse rollouts | 83.64 | 53.31 | 77.41 | 7.18 | 82.77 | 86.91 | 0.096 |
| + token-level loss + mixed sampling | 84.36 | 53.69 | 77.70 | 7.09 | 83.13 | 87.49 | 0.102 |

- **The small gains do not add.** The best combination (84.82) is below token-level loss alone (84.89).
- **Hard prompts + token-level loss** has the fastest start of all runs (84.64 at step 100) and the highest T=1 (84.0), but ends between its parts.
- **Token-level loss + reuse rollouts** is 1.1–1.25 below each part alone.
- **Mixed sampling** (half hard, half uniform prompts) loses the fast start and does not restore Pass@4 (87.5).
- Pass@4 is lower whenever a run sharpens more. It is not caused by missing easy prompts.
- Apart from the unstable β = 0 run, every variant and combination ends between 83.6 and 84.9. These changes move the model inside this band, not out of it.

### 4. Dev Subset Summary

![Dev subset Acc@0.5 up to the GRPO variants](figures/summary_grpo_variants.png)

### 5. Test Results

The best variants and the best combination on full dev and test:

| Stack | Dev subset | **Dev** | RefCOCO testA | RefCOCO testB | RefCOCO+ testA | RefCOCO+ testB | RefCOCOg test | **Test** |
|---|---|---|---|---|---|---|---|---|
| GRPO | 84.53 | 83.67 | 90.26 | 82.65 | 85.23 | 71.06 | 83.18 | 82.59 |
| + hard-prompt sampling | 84.67 | 83.65 | 90.28 | 83.53 | 85.10 | 71.28 | 84.13 | 83.08 |
| + reuse rollouts | 84.73 | 83.99 | 90.47 | **84.79** | 86.29 | 72.96 | 83.97 | 83.74 |
| + token-level loss | **84.89** | **84.13** | **91.06** | 84.59 | **86.45** | **73.41** | 84.16 | **83.97** |
| + hard-prompt sampling + token-level loss | 84.82 | 83.97 | 90.56 | 84.16 | 85.28 | 72.24 | **84.19** | 83.44 |

- On full dev all five are within 0.5 (83.65–84.13), in the order of the dev subset.
- On test every variant is above plain GRPO, by 0.5 to 1.4. Token-level loss is the highest (83.97) and leads on all five test splits.
- Plain GRPO loses 1.1 from dev to test; the variants lose 0.2–0.6. Each stack is one run, so the dev verdict stays: all inside the noise.
- Token-level loss is the base for [Other RL Techniques](#other-rl-techniques) and [Beyond RL](#beyond-rl): the highest dev subset, full dev and test, at the same training time.

## Other RL Techniques

RL techniques beyond the GRPO objective. The base is GRPO + token-level loss (`grounding_variant_token_loss`): dev subset 84.89, Pass@4 87.84, full dev 84.13, test 83.97.

| Technique | What changes |
|---|---|
| SFT, then RL ([SFT-then-RL](https://arxiv.org/pdf/2604.23747)) | LoRA SFT on gold boxes for 18,000 prompts. The GRPO recipe then starts from the SFT model |
| Group revision ([From Failure to Feedback](https://openaccess.thecvf.com/content/CVPR2026/papers/Liu_From_Failure_to_Feedback_Group_Revision_Unlocks_Hard_Cases_in_CVPR_2026_paper.pdf)) | When all 8 samples of a prompt miss, 8 more are sampled from a revision prompt that shows the failed boxes. Those that hit replace the group's worst samples |
| Quantile-ranked reward ([Dr. Seg](https://arxiv.org/abs/2603.00152)) | The reward is the rank of the IoU among the last 2,048 sampled IoUs, between 0 and 1 |

### 1. SFT, Then RL

| Run | What it does |
|---|---|
| `grounding_sft_prompts18000` | LoRA SFT on gold boxes, one epoch: 1,125 steps of 16, lr 1e-4, cosine. The same LoRA setup as GRPO |
| `grounding_sft_then_grpo` | the base recipe, started from the SFT model. The KL reference is the SFT model |

The SFT prompts are a second draw of 18,000 (`data_seed: 1`). 6.7% of them are also in the RL pool.

Dev subset, greedy Acc@0.5:

| Run | 0 | 225 | 450 | 675 | 900 | 1125 |
|---|---|---|---|---|---|---|
| SFT (`grounding_sft_prompts18000`) | 78.84 | 79.00 | 80.64 | 80.96 | 83.36 | 83.76 |

| Stack | 0 | 50 | 100 | 150 | 200 | 250 | 300 |
|---|---|---|---|---|---|---|---|
| Base: GRPO + token-level loss (`grounding_variant_token_loss`) | 78.84 | 82.96 | 82.80 | 83.53 | 84.22 | 84.07 | 84.89 |
| SFT, then the base recipe (`grounding_sft_then_grpo`) | 83.76 | 84.58 | 84.73 | 84.40 | 85.02 | 84.87 | 84.64 |

Each run's best checkpoint:

| Stack | Acc@0.5 | Acc@0.9 | Mean IoU | Wrong obj. | T=1 | Pass@4 | Mean KL |
|---|---|---|---|---|---|---|---|
| Qwen3.5-0.8B | 78.84 | 45.69 | 72.45 | 9.87 | 69.80 | 87.27 | – |
| Base: GRPO + token-level loss | 84.89 | 55.20 | **78.24** | **7.27** | 83.47 | 87.84 | 0.097 |
| SFT only | 83.76 | 56.33 | 77.34 | 8.27 | 78.02 | **91.07** | – |
| SFT, then the base recipe | **85.02** | **56.53** | 78.23 | 7.62 | **83.78** | 87.82 | 0.055 |

- **Slightly better than the base** (85.02 vs 84.89), for 16 more minutes of training. It has the best Acc@0.5 and Acc@0.9 of the RL models.
- **SFT broadens and tightens; it does not sharpen.** Pass@4 rises to 91.1, which no RL run reaches. T=1 stays at 78.0.
- **RL gives the breadth back.** Pass@4 returns to 87.8 and T=1 to 83.8, both the values of the base.
- So Pass@4 near 88 is not a limit of the start model. It is where GRPO at T=1 ends: the policy narrows to one box per prompt.
- The tighter boxes of SFT survive RL (Acc@0.9 56.5 vs 55.2).
- RL is calmer from the SFT start: mean KL 0.055 against 0.097, and no spike above 0.42.
- SFT was still improving at its last checkpoint, so 18,000 prompts are not its limit.

### 2. Group Revision

A prompt where all 8 samples miss gives almost no signal toward the right box. Revision tries to rescue these groups:
the model is shown its failed boxes and asked for a different one.

| Run | What it does |
|---|---|
| no training (`group_revision_gate.py`) | take train prompts where all 8 samples miss, and sample 8 more: from the same prompt, and from the revision prompt |
| `grounding_group_revision` | the base recipe; when all 8 samples of a prompt miss, 8 more are sampled from the revision prompt, and those that hit replace the group's worst samples (at most 4) |

- The revision prompt shows the most common failed answer, lists up to 4 distinct failed boxes, and asks for a different box.
- Swapped-in answers are trained under the normal prompt. The batch stays at 128 answers.

Gate, on 6,000 train prompts with 8 samples each:

| Model | Prompts where all 8 miss | Hit after 8 more plain samples | Hit after 8 revision samples | Revised samples repeating a shown box |
|---|---|---|---|---|
| Qwen3.5-0.8B | 8.1% | 8.9% | **24.0%** | 16.8% |
| GRPO + token-level loss | 10.0% | 2.7% | **15.1%** | 31.1% |

- **Revision rescues 15–24% of all-miss prompts,** against 3–9% for plain resampling.
- The RL-trained model has more all-miss prompts than the base model (10.0% vs 8.1%): RL narrows the policy.

Dev subset, greedy Acc@0.5:

| Stack | 0 | 50 | 100 | 150 | 200 | 250 | 300 |
|---|---|---|---|---|---|---|---|
| Base: GRPO + token-level loss (`grounding_variant_token_loss`) | 78.84 | 82.96 | 82.80 | 83.53 | 84.22 | 84.07 | 84.89 |
| + group revision (`grounding_group_revision`) | 78.84 | 82.44 | 82.16 | 83.67 | 84.71 | 84.27 | 84.49 |

Each stack's best checkpoint:

| Stack | Acc@0.5 | Acc@0.9 | Mean IoU | Wrong obj. | T=1 | Pass@4 | Mean KL |
|---|---|---|---|---|---|---|---|
| Base: GRPO + token-level loss | **84.89** | **55.20** | **78.24** | 7.27 | **83.47** | 87.84 | 0.097 |
| + group revision | 84.71 | 54.47 | 78.04 | **7.04** | 83.28 | **88.82** | 0.092 |

Revision during training (16 groups and 128 samples per step):

| Steps | Groups where all 8 miss | Rescued by revision | Samples swapped in | Steps with a swap |
|---|---|---|---|---|
| 1–100 | 10.1% | 23.0% | 0.59% | 27 |
| 101–200 | 9.2% | 29.9% | 0.62% | 36 |
| 201–300 | 8.8% | 43.3% | 1.01% | 48 |
| all | 9.4% | 31.6% | 0.74% | 111 |

- **Slightly below the base** (84.71 vs 84.89), inside the noise.
- **The signal is real but small.** Only 284 of 38,400 trained samples (0.74%) are swapped-in hits, about one per step.
- Revision improves during training: it rescues 23% of all-miss groups early and 43% late.
- Pass@4 is the highest of the RL runs (88.8 vs 87.8). This is where the rescued answers show.
- It costs little: rollouts take 1.04 s against 0.92 s.

### 3. Quantile-Ranked Reward

Dev subset, greedy Acc@0.5:

| Stack | 0 | 50 | 100 | 150 | 200 | 250 | 300 |
|---|---|---|---|---|---|---|---|
| Base: GRPO + token-level loss (`grounding_variant_token_loss`) | 78.84 | 82.96 | 82.80 | 83.53 | 84.22 | 84.07 | 84.89 |
| + quantile-ranked reward (`grounding_reward_quantile`) | 78.84 | 82.73 | 81.78 | 83.38 | 84.60 | 84.22 | 84.04 |

Each stack's best checkpoint:

| Stack | Acc@0.5 | Acc@0.9 | Mean IoU | Wrong obj. | T=1 | Pass@4 | Mean KL |
|---|---|---|---|---|---|---|---|
| Base: GRPO + token-level loss | **84.89** | **55.20** | **78.24** | **7.27** | **83.47** | **87.84** | 0.097 |
| + quantile-ranked reward | 84.60 | 53.93 | 77.76 | 7.73 | 82.92 | 87.73 | 0.076 |

Mean advantage by kind of sample, from the saved training rollouts:

| Run | Misses (IoU < 0.5) | Loose hits (IoU 0.5–0.7) | Tight hits (IoU ≥ 0.9) |
|---|---|---|---|
| Base (raw IoU) | −0.285 | −0.068 | +0.210 |
| Quantile-ranked reward | −0.230 | −0.053 | +0.208 |

- **Slightly below the base** (84.60 vs 84.89), inside the noise.
- **The advantages barely change.** Ranking keeps the order of samples in a group, and std scaling then removes most of the difference in spacing.
- This is the third reward shape that does not beat plain IoU, after IoU + hit and GIoU. With std scaling, GRPO is not sensitive to monotone reshaping of the reward.
- Training is calmer: the largest KL is 0.24, against a spike of 4.2 for the base.

### 4. Dev Subset Curves

SFT, then GRPO starts from the SFT model (83.76).

![Dev subset Acc@0.5 by RL technique](figures/dev_curves_other_rl.png)

### 5. Dev Subset Summary

![Dev subset Acc@0.5 up to the other RL techniques](figures/summary_other_rl.png)

### 6. Test Results

Full dev and test:

| Stack | Dev subset | **Dev** | RefCOCO testA | RefCOCO testB | RefCOCO+ testA | RefCOCO+ testB | RefCOCOg test | **Test** |
|---|---|---|---|---|---|---|---|---|
| Base: GRPO + token-level loss | 84.89 | 84.13 | 91.06 | 84.59 | 86.45 | 73.41 | 84.16 | 83.97 |
| SFT, then the base recipe | **85.02** | **84.51** | **91.37** | **85.02** | **86.47** | **73.98** | 83.85 | **84.09** |
| + group revision | 84.71 | 83.83 | 90.22 | 83.67 | 85.14 | 72.39 | **84.21** | 83.31 |
| + quantile-ranked reward | 84.60 | 83.47 | 90.53 | 83.26 | 85.87 | 71.34 | 83.65 | 83.05 |

- Full dev and test keep the order of the dev subset.
- SFT then RL is the best RL model: dev 84.51 and test 84.09, ahead of the base on four of five test splits.
- Group revision and the quantile reward are 0.7 and 0.9 below the base on test.

## Beyond RL

Techniques that are not reinforcement learning on the student.

| Technique | What changes |
|---|---|
| Off-policy distillation | A larger teacher answers each prompt. The student is trained toward the teacher's token probabilities on that answer |
| On-policy distillation ([Thinking Machines](https://thinkingmachines.ai/blog/on-policy-distillation/)) | The student samples the answer. The teacher gives its token probabilities at every position, and the student is trained toward them |
| RL on the teacher, then distillation ([DeepSeek-V4](https://arxiv.org/html/2606.19348), [Kimi K3](https://arxiv.org/abs/2607.24653)) | GRPO first makes the teacher a grounding specialist. The student is then distilled from it |

Distillation gives a target at every token. The IoU reward gives one number per answer.

### 1. Teacher Gate

A teacher is only useful if it is clearly better than the student. Zero-shot, greedy, on the dev subset:

| Model | Acc@0.5 | Wrong obj. | Acc@0.9 |
|---|---|---|---|
| Student: SFT, then GRPO + token-level loss | 85.00 | 7.67 | 56.60 |
| Qwen3.5-2B | 84.66 | 7.33 | 56.07 |
| Qwen3.5-4B | **87.69** | **5.60** | **59.11** |

- **4B is clearly better than the student,** by 2.7, and picks the wrong object less often (5.6% against 7.7%).
- 2B is level with the student, so it is not used as a teacher here. It returns in part 3, after GRPO.

### 2. Off-Policy and On-Policy Distillation

Two steps, both without gold boxes. The teacher is Qwen3.5-4B, zero-shot.

- **Step 1, off-policy** (`grounding_distill_offpolicy_<teacher>`): the teacher answers each of the 18,000 prompts greedily. The student is trained on these answers, with a forward KL to the teacher's token probabilities at every answer token. 1,125 steps of 16, lr 1e-4, cosine.
- **Step 2, on-policy** (`grounding_distill_offpolicy_then_onpolicy_<teacher>`): from the model of step 1, the student samples one answer per prompt at T=1. The teacher scores it, and the student is trained with a reverse KL to the teacher at every answer token (300 steps of 32, lr 5e-5).
- The teacher gives its top 20 tokens per position; all other tokens share one bucket in the KL. Teacher and student take turns on the GPU, in rounds of 225 steps (step 1) or 50 steps (step 2).
- About 30 minutes per step.

Step 1, dev subset greedy Acc@0.5:

| Stack | 0 | 225 | 450 | 675 | 900 | 1125 |
|---|---|---|---|---|---|---|
| Off-policy distillation from 4B (`grounding_distill_offpolicy_teacher4b`) | 78.84 | 79.38 | 79.24 | 82.71 | 83.47 | 83.47 |

Step 2:

| Stack | 0 | 50 | 100 | 150 | 200 | 250 | 300 |
|---|---|---|---|---|---|---|---|
| Off-policy, then on-policy from 4B (`grounding_distill_offpolicy_then_onpolicy_teacher4b`) | 83.47 | 83.24 | 83.82 | 82.89 | 82.87 | 83.91 | 84.11 |

Each stack's best checkpoint:

| Stack | Acc@0.5 | Acc@0.9 | Mean IoU | Wrong obj. | T=1 | Pass@4 | Mean KL |
|---|---|---|---|---|---|---|---|
| Qwen3.5-4B, zero-shot (the teacher) | **87.69** | **59.11** | – | **5.60** | – | – | – |
| Base model | 78.84 | 45.69 | 72.45 | 9.87 | 69.80 | 87.27 | – |
| Off-policy distillation from 4B | 83.47 | 54.73 | 77.16 | 8.42 | 69.70 | **90.07** | – |
| + on-policy distillation from 4B | 84.11 | 55.11 | **77.61** | 8.18 | **79.98** | 89.84 | – |

The 4B off-policy run scores 83.47 at both step 900 and step 1125. Its row shows step 900; step 2 starts from step 1125.

What each step adds, next to the teacher's own score:

![What each distillation step adds](figures/distillation_gain.png)

- **Off-policy distillation adds 4.6** (78.84 → 83.47), although 12% of the teacher's answers on the train prompts miss.
- After it the student is broader but not sharper: Pass@4 rises from 87.3 to 90.1, and T=1 stays at 69.7.
- **On-policy distillation adds 0.6 more** (84.11) and sharpens the student: T=1 rises from 69.7 to 80.0, while Pass@4 stays at 89.8.
- **The two steps close 60% of the gap between the base model and its teacher** (5.3 of 8.9 points), with no gold box. The student stays 3.6 below the teacher.
- The teacher rates the student's hits higher than its misses: −0.34 against −0.47 log-prob per token in the first round. Its likelihood alone separates the two.
- The best point of step 2 is its last step, so the curve may still rise.

### 3. RL on the Teacher, Then Distillation

GRPO first makes the teacher a grounding specialist; the student is then distilled from it. The teacher is Qwen3.5-2B.

**GRPO on Qwen3.5-2B** (`grounding_teacher2b_grpo`, the base recipe unchanged), dev subset greedy Acc@0.5:

| Run | 0 | 50 | 100 | 150 | 200 | 250 | 300 |
|---|---|---|---|---|---|---|---|
| Qwen3.5-2B + GRPO (`grounding_teacher2b_grpo`) | 84.82 | 87.58 | 87.31 | 87.91 | 87.82 | 88.38 | 88.44 |

Best checkpoint:

| Run | Acc@0.5 | Acc@0.9 | Mean IoU | Wrong obj. | T=1 | Pass@4 | Mean KL |
|---|---|---|---|---|---|---|---|
| Qwen3.5-2B, zero-shot | 84.82 | 56.22 | 78.34 | 7.27 | – | – | – |
| Qwen3.5-2B + GRPO | **88.44** | **62.78** | **82.04** | **5.58** | **87.24** | **91.00** | 0.065 |

- **GRPO improves 2B by 3.6**, with the recipe tuned for 0.8B. 0.8B gains 6.0 from a start 6 points lower.
- Most of the gain comes in the first 50 steps (+2.8). The curve still rises slowly at step 300.
- **Boxes get much tighter:** Acc@0.9 rises from 56.2 to 62.8. Wrong objects fall from 7.3% to 5.6%, below every 0.8B model.
- Unlike 0.8B, Pass@4 does not end at 88: it is 91.0, with T=1 at 87.2.
- The policy stays close to its start: mean KL 0.065, like the 0.8B runs.
- Zero-shot 2B scores 84.82 here and 84.66 in the Teacher Gate; the two scoring scripts differ on about 7 answers.

**Distillation from the RL-trained 2B.** The two steps of part 2. Control: the same from zero-shot 2B.

Off-policy:

| Stack | 0 | 225 | 450 | 675 | 900 | 1125 |
|---|---|---|---|---|---|---|
| From zero-shot 2B (`grounding_distill_offpolicy_teacher2b`) | 78.84 | 80.20 | 79.27 | 80.84 | 80.93 | 81.42 |
| From 2B + GRPO (`grounding_distill_offpolicy_teacher2b_grpo`) | 78.84 | 79.73 | 79.51 | 81.71 | 83.27 | 83.82 |

On-policy on top:

| Stack | 0 | 50 | 100 | 150 | 200 | 250 | 300 |
|---|---|---|---|---|---|---|---|
| From zero-shot 2B (`grounding_distill_offpolicy_then_onpolicy_teacher2b`) | 81.42 | 82.33 | 82.58 | 82.51 | 82.80 | 82.13 | 82.11 |
| From 2B + GRPO (`grounding_distill_offpolicy_then_onpolicy_teacher2b_grpo`) | 83.82 | 83.82 | 83.11 | 84.11 | 83.67 | 84.76 | 84.38 |

Each stack's best checkpoint:

| Stack | Acc@0.5 | Acc@0.9 | Mean IoU | Wrong obj. | T=1 | Pass@4 | Mean KL |
|---|---|---|---|---|---|---|---|
| Off-policy distillation from zero-shot 2B | 81.42 | 53.27 | 75.48 | 9.69 | 68.43 | 88.69 | – |
| + on-policy distillation from zero-shot 2B | 82.80 | 53.20 | 76.31 | 8.67 | 77.23 | 89.44 | – |
| Off-policy distillation from 2B + GRPO | 83.82 | 56.87 | 77.72 | 8.13 | 77.06 | **90.87** | – |
| + on-policy distillation from 2B + GRPO | **84.76** | **57.22** | **78.30** | **7.40** | **82.86** | 88.07 | – |

The teacher with and without GRPO, and the student it gives:

![GRPO on the teacher first, then distillation](figures/rl_teacher_gain.png)

- **The RL gain of the teacher passes through distillation.** The teacher gains 3.6. The student gains 2.4 after off-policy (83.82 vs 81.42) and 2.0 with on-policy on top (84.76 vs 82.80).
- **Zero-shot 2B is not good enough as a teacher.** Its student (82.80) ends 2.0 below the teacher itself (84.82).
- **After GRPO the same model is a useful teacher.** Its student reaches 84.76. That is slightly above the student of the zero-shot 4B teacher (84.11), although 4B scores about the same as the RL-trained 2B (87.69 against 88.38).
- **Boxes are the tightest of any student:** Acc@0.9 57.2. The teacher's own gain in Acc@0.9 (+6.6) carries over.
- **The student inherits the teacher's sharpness.** T=1 is 82.9, but Pass@4 falls to 88.1, where GRPO runs end. The zero-shot 2B teacher leaves it at 89.4.
- **An RL-trained teacher is harder to match.** The student's KL to it ends at 0.080 per token, against 0.032 for zero-shot 2B.

GRPO on the teacher first gives a better student than distilling from the teacher directly, by about 0.6 for each point the teacher gains.

### 4. Dev Subset Summary

![Dev subset Acc@0.5 up to distillation](figures/summary_beyond_rl.png)

### 5. Test Results

Full dev and test (the 2B + GRPO teacher is not a 0.8B model):

| Stack | Dev subset | **Dev** | RefCOCO testA | RefCOCO testB | RefCOCO+ testA | RefCOCO+ testB | RefCOCOg test | **Test** |
|---|---|---|---|---|---|---|---|---|
| Qwen3.5-2B, zero-shot | 84.66 | 84.54 | 90.07 | 83.67 | 84.79 | 73.57 | 85.53 | 83.86 |
| SFT, then the base recipe | 85.02 | 84.51 | 91.37 | 85.02 | 86.47 | 73.98 | 83.85 | 84.09 |
| Off-policy, then on-policy distillation from 4B | 84.11 | 83.49 | 90.38 | 83.75 | 84.39 | 72.88 | 84.06 | 83.25 |
| Off-policy, then on-policy distillation from 2B + GRPO | 84.76 | 84.37 | 90.98 | 85.00 | 86.50 | 73.14 | 83.91 | 83.91 |
| Qwen3.5-2B + GRPO (a teacher) | **88.44** | **88.02** | **93.28** | **87.36** | **89.80** | **79.08** | **88.19** | **87.65** |

- **GRPO lifts Qwen3.5-2B by 3.5 on dev and 3.8 on test** (88.02 and 87.65), with gains on every test split. The largest is RefCOCO+ testB (+5.5).
- **Its student scores 84.37 on dev and 83.91 on test,** level with GRPO + token-level loss (83.97) and zero-shot 2B (83.86), and 0.7 above the 4B teacher's student (83.25).

## Notes

- **Data leakage.** The `lmms-lab/RefCOCO*` val splits contain thousands of train objects. This study uses the jxu124 annotations and its own filter.
- The base model scores 78% out of the box, so it has likely seen RefCOCO-like data. Gains are relative to its own score.
- Every number is one training run. The 0.7 margin is an estimate, not a measured seed variance.

## Test Results

Every model that went to test, each scored once.
Dev and Test average the three datasets. RefCOCO and RefCOCO+ test are the mean of testA and testB.

| System | Section | **Dev** | RefCOCO testA | RefCOCO testB | RefCOCO+ testA | RefCOCO+ testB | RefCOCOg test | **Test** |
|---|---|---|---|---|---|---|---|---|
| Qwen3.5-0.8B | Baselines | 78.03 | 85.50 | 77.76 | 78.19 | 64.16 | 79.12 | 77.31 |
| Qwen3.5-2B | Baselines | 84.54 | 90.07 | 83.67 | 84.79 | 73.57 | 85.53 | 83.86 |
| Qwen3.5-0.8B + GRPO | GRPO | 83.67 | 90.26 | 82.65 | 85.23 | 71.06 | 83.18 | 82.59 |
| + hard-prompt sampling | GRPO Variants | 83.65 | 90.28 | 83.53 | 85.10 | 71.28 | 84.13 | 83.08 |
| + reuse rollouts | GRPO Variants | 83.99 | 90.47 | 84.79 | 86.29 | 72.96 | 83.97 | 83.74 |
| + token-level loss | GRPO Variants | 84.13 | 91.06 | 84.59 | 86.45 | 73.41 | 84.16 | 83.97 |
| + hard-prompt sampling + token-level loss | GRPO Variants | 83.97 | 90.56 | 84.16 | 85.28 | 72.24 | 84.19 | 83.44 |
| SFT, then GRPO + token-level loss | Other RL Techniques | 84.51 | 91.37 | 85.02 | 86.47 | 73.98 | 83.85 | 84.09 |
| GRPO + token-level loss + group revision | Other RL Techniques | 83.83 | 90.22 | 83.67 | 85.14 | 72.39 | 84.21 | 83.31 |
| GRPO + token-level loss + quantile-ranked reward | Other RL Techniques | 83.47 | 90.53 | 83.26 | 85.87 | 71.34 | 83.65 | 83.05 |
| Off-policy, then on-policy distillation from 4B | Beyond RL | 83.49 | 90.38 | 83.75 | 84.39 | 72.88 | 84.06 | 83.25 |
| Off-policy, then on-policy distillation from 2B + GRPO | Beyond RL | 84.37 | 90.98 | 85.00 | 86.50 | 73.14 | 83.91 | 83.91 |
| Qwen3.5-2B + GRPO (a teacher) | Beyond RL | **88.02** | **93.28** | **87.36** | **89.80** | **79.08** | **88.19** | **87.65** |

- **GRPO** lifts 0.8B by 5.3 on test, to 1.3 below zero-shot 2B. RefCOCO+ gains most (+7.0 on both test splits).
- It matches 2B on the testA splits (people). It is behind on testB (−1.0 and −2.5) and on RefCOCOg (−2.4), which has the longest phrases.
- **The variant stacks** score 0.5 to 1.4 above plain GRPO on test, more than their gain on dev. Each is one run, so the gaps need more seeds before they count.
- **SFT then RL** is the best RL model (84.51 and 84.09), level with zero-shot 2B.
- **GRPO on Qwen3.5-2B** lifts it from 83.86 to 87.65 on test, with the recipe tuned for 0.8B.
- **Distillation from that teacher** gives 83.91 on test with no gold box for the student: level with GRPO + token-level loss (83.97) and 0.2 below SFT then RL. From zero-shot 4B it gives 83.25.
- Every trained 0.8B model is still behind zero-shot 2B on RefCOCOg test (84.2 at best, against 85.5).

![Test Acc@0.5](figures/summary_test.png)

## Findings

Dev subset Acc@0.5 at each run's best checkpoint unless noted. The base model scores 78.84. Gaps under 0.7 are ties.

1. **GRPO.** An IoU reward lifts Qwen3.5-0.8B from 77.31 to 82.59 on test. We tune the learning rate, the schedule and the reward ([GRPO](#grpo)).

   | Setting | Tried (selected in bold) | Dev subset Acc@0.5 |
   |---|---|---|
   | Learning rate, with WSD | 5e-6 / **1e-5** / 2e-5 | 84.49 / **84.53** / 84.44 |
   | Schedule, at lr 1e-5 | cosine / **warmup-stable-decay (WSD)** | 84.29 / **84.53** |
   | Reward | **IoU** / IoU + hit bonus / generalized IoU | **84.53** / 84.51 / 83.78 |

   - Selected: lr 1e-5, WSD, IoU reward. Dev subset 78.84 → 84.53, full dev 83.67, test 82.59, in 24 minutes.
   - lr 1e-5 is slightly best and learns fastest (84.38 at step 150). 2e-5 is unstable (KL up to 6). WSD is 0.4–0.9 better than cosine at all three learning rates.
   - GRPO sharpens: T=1 accuracy rises from 69.8 to 82.6, while Pass@4 barely moves (87.3 → 88.2). The model learns to pick boxes it could already sample.
   - Boxes get tighter (Acc@0.9 45.7 → 54.2), and wrong-object answers fall from 9.9% to 7.0%.
   - Generalized IoU pays misses for being near the target. That does not teach which object is meant, and it is 0.8 lower.
   - The model ends 1.3 below zero-shot 2B on test: level on the testA splits (people), behind on testB and RefCOCOg.

2. **GRPO variants.** Token-level loss is the best one: slightly better on the dev subset, 1.4 better on test. Five changes to the objective and sampling, and three combinations, against plain GRPO at 84.53 (test 82.59) ([GRPO Variants](#grpo-variants)).

   | Variant | Dev subset | Against GRPO | Test | What we see |
   |---|---|---|---|---|
   | No std scaling | 83.60 | −0.93 | – | boxes tighten far less (Acc@0.9 49.0 vs 54.2); unstable without the KL penalty |
   | Hard-prompt sampling | 84.67 | +0.14 | 83.08 | a faster start; the easy prompts it drops carry the box-tightening signal |
   | Reuse rollouts | 84.73 | +0.20 | 83.74 | 1.86× the training time: the update is the slow part of a step, and reuse doubles it |
   | Clip-higher, on reuse rollouts | 83.87 | −0.66 | – | only 1.5% of tokens are outside the clip range |
   | **Token-level loss** | **84.89** | **+0.36** | **83.97** | the best variant on dev subset, full dev and test, at no extra cost |
   | Hard prompts + token-level loss | 84.82 | +0.29 | 83.44 | the fastest start of all runs; not above token-level loss alone |
   | Token-level loss + reuse rollouts | 83.64 | −0.89 | – | worse than both parts |
   | Token-level loss + mixed sampling | 84.36 | −0.17 | – | loses the fast start of hard prompts |

   - Three variants are slightly better than plain GRPO on the dev subset, and all tested stacks are 0.5–1.4 better on test. Their gains do not add when combined.
   - Std scaling is the part that matters: it turns small IoU gaps between hits into the signal that tightens boxes.
   - This task differs from reasoning tasks. Answers are short and of nearly fixed length, and rollouts are 19% of a step. Rollout reuse, clipping variants and length-bias fixes have little to act on.
   - Token-level loss is the base for everything after it.

3. **Other RL techniques.** SFT before GRPO gives the best RL model (test 84.09); group revision and a quantile-ranked reward do not raise accuracy. Three techniques around the recipe, against GRPO + token-level loss at 84.89 (test 83.97) ([Other RL Techniques](#other-rl-techniques)).

   | Technique | Dev subset | Against the base | Pass@4 | Test | What we see |
   |---|---|---|---|---|---|
   | SFT on gold boxes only | 83.76 | −1.13 | **91.07** | – | broad and tight boxes, but not sharp (T=1 78.0) |
   | **SFT, then GRPO** | **85.02** | **+0.13** | 87.82 | **84.09** | the best Acc@0.5 and Acc@0.9 of the RL models; GRPO returns Pass@4 to 88 |
   | Group revision | 84.71 | −0.18 | 88.82 | 83.31 | rescues 31.6% of all-miss groups, but that is 0.74% of the trained samples; Pass@4 +1.0 |
   | Quantile-ranked reward | 84.60 | −0.29 | 87.73 | 83.05 | calmer training; after std scaling the advantages are almost the same as with raw IoU |

   - SFT then GRPO is slightly better than the base on the dev subset, full dev (84.51 vs 84.13) and test (84.09 vs 83.97), and level with zero-shot 2B.
   - Every GRPO run ends at the same point, T=1 about 83 and Pass@4 about 88, whatever the start model. GRPO at T=1 narrows the policy to one box per prompt.
   - Three reward shapes (IoU + hit, GIoU, quantile rank) do not beat plain IoU. With std scaling, GRPO is not sensitive to monotone reshaping of the reward.
   - 7–8% of answers are on the wrong object after every RL run.

4. **Beyond RL.** Distillation without gold boxes reaches the level of GRPO once the teacher is trained with GRPO. Off-policy, then on-policy distillation into Qwen3.5-0.8B from three teachers: zero-shot 4B, zero-shot 2B, and 2B trained with GRPO ([Beyond RL](#beyond-rl)).

   | Teacher | Teacher's dev subset | Student, off-policy | Student, + on-policy | Student's Pass@4 |
   |---|---|---|---|---|
   | Qwen3.5-2B | 84.67 | 81.42 | 82.80 | 89.44 |
   | **Qwen3.5-2B + GRPO** | **88.38** | **83.82** | **84.76** | 88.07 |
   | Qwen3.5-4B | 87.69 | 83.47 | 84.11 | **89.84** |

   - Best: distillation from the GRPO-trained 2B. Dev subset 84.76, full dev 84.37 and test 83.91: level with GRPO + token-level loss (84.89, 84.13, 83.97) and 0.2–0.3 below SFT then GRPO. It uses no gold box for the student.
   - Off-policy distillation from 4B with soft token targets is as good as SFT on gold boxes (83.47 vs 83.76). On-policy distillation on top adds 0.6–1.4 for every teacher.
   - On-policy distillation sharpens like GRPO (T=1 77–83). From a zero-shot teacher the student stays broader (Pass@4 89–90) than after GRPO (88).
   - GRPO works on 2B as well: dev subset 84.82 → 88.44, full dev 84.54 → 88.02 and test 83.86 → 87.65.
   - GRPO on the teacher passes through distillation: the teacher gains 3.6 and its student 2.0. Zero-shot 2B is not good enough as a teacher (its student ends at 82.80).
   - The RL-trained 2B is a better teacher than zero-shot 4B (dev subset 84.76 vs 84.11, test 83.91 vs 83.25) at about the same teacher score, but its student inherits the narrow policy (Pass@4 88.1).

**Overall.**

![T=1 accuracy against Pass@4](figures/sharp_vs_broad.png)

- GRPO with an IoU reward is a strong and cheap baseline: +5.3 on test in 24 minutes.
- RL-side changes move it only a little. Thirteen changes to the reward, the objective, the sampling and the start model end within 83.6–85.0. The best of them, token-level loss and SFT before GRPO, add 1.4–1.5 on test.
- Distillation needs no gold box and keeps the policy broader. With a zero-shot 4B teacher it ends 0.7 below GRPO + token-level loss on test; with a GRPO-trained 2B teacher it is level.
- The quality of the teacher is the lever: GRPO on the teacher lifts the student by 2.0.

## Reproduce

From `03-post-training/`:

```bash
# zero-shot baselines
python studies/grounding/src/grounding_eval.py --model Qwen/Qwen3.5-0.8B --output_dir results/instruct/grounding
python studies/grounding/src/grounding_eval.py --model Qwen/Qwen3.5-2B --output_dir results/instruct_2b/grounding

# train each run, then score every saved checkpoint on the dev subset
bash studies/grounding/src/run_and_eval.sh grounding_lr1e-5_cosine grounding_lr1e-5_wsd grounding_lr2e-5_cosine \
    grounding_lr2e-5_wsd grounding_lr5e-6_cosine grounding_lr5e-6_wsd
bash studies/grounding/src/run_and_eval.sh grounding_reward_iou_hit grounding_reward_giou
python studies/grounding/src/plot_dev_curves.py --runs <run> [<run> ...]
python studies/grounding/src/plot_dev_curves.py --runs <run> [<run> ...] --labels <label> [...] --families <family> [...] \
    --title "Dev subset Acc@0.5 by GRPO variant" --output studies/grounding/figures/dev_curves_grpo_variants.png    # one color per family
bash studies/grounding/src/run_and_eval.sh grounding_combo_hard_token grounding_combo_token_reuse grounding_combo_mixed_token

python studies/grounding/src/plot_dev_curves.py --runs grounding_lr1e-5_wsd grounding_reward_iou_hit grounding_reward_giou \
    --labels "IoU" "IoU + hit" "GIoU" --families base iou_hit giou --title "Dev subset Acc@0.5 by reward" \
    --output studies/grounding/figures/dev_curves_reward.png

# SFT on gold boxes, then GRPO from the SFT model
python src/sft_grounding.py --configs studies/grounding/configs/grounding_sft_prompts18000.yaml
python studies/grounding/src/eval_checkpoints.py --runs grounding_sft_prompts18000
bash studies/grounding/src/run_and_eval.sh grounding_sft_then_grpo

# group revision: the gate without training, then the run
python studies/grounding/src/group_revision_gate.py --model Qwen/Qwen3.5-0.8B --output results/grounding_group_revision_gate/base_model.jsonl
bash studies/grounding/src/run_and_eval.sh grounding_group_revision
bash studies/grounding/src/run_and_eval.sh grounding_reward_quantile
python studies/grounding/src/eval_checkpoints.py --runs <run> [<run> ...] --sample_best 4    # T=1 and Pass@4 at each run's best checkpoint

# teacher gate on the dev subset, then distillation in rounds
python studies/grounding/src/score_dev_subset.py --model Qwen/Qwen3.5-4B --output results/grounding_teachers/qwen3.5_4b.jsonl
bash studies/grounding/src/run_distill.sh grounding_distill_offpolicy_teacher4b grounding_distill_offpolicy_then_onpolicy_teacher4b

# RL on the teacher: GRPO on Qwen3.5-2B, its teacher gate, then distillation from it and from zero-shot 2B
bash studies/grounding/src/run_and_eval.sh grounding_teacher2b_grpo
python studies/grounding/src/score_dev_subset.py --model ckpts/grounding_teacher2b_grpo/final --output results/grounding_teachers/qwen3.5_2b_grpo.jsonl
bash studies/grounding/src/run_distill.sh grounding_distill_offpolicy_teacher2b_grpo grounding_distill_offpolicy_then_onpolicy_teacher2b_grpo
bash studies/grounding/src/run_distill.sh grounding_distill_offpolicy_teacher2b grounding_distill_offpolicy_then_onpolicy_teacher2b

# summary figures: one per section, the test figure, sharp against broad, teacher against student
python studies/grounding/src/plot_summary_figures.py --without_large_teachers

# selected models: full dev curve, then all splits
python studies/grounding/src/eval_checkpoints.py --runs <run> --per_dataset 0
python studies/grounding/src/grounding_eval.py --model ckpts/<run>/final --output_dir results/<run>/grounding
```

## Reference

### Papers, Reports and Blogs

- Kimi K3, RL specialists distilled into one model (202607): [arXiv](https://arxiv.org/abs/2607.24653)
- DeepSeek-V4, RL specialists distilled into one model (202606): [arXiv](https://arxiv.org/html/2606.19348)
- From Failure to Feedback, group revision (CVPR 2026): [Paper](https://openaccess.thecvf.com/content/CVPR2026/papers/Liu_From_Failure_to_Feedback_Group_Revision_Unlocks_Hard_Cases_in_CVPR_2026_paper.pdf)
- µ-GRPO, rollout reuse (202605): [arXiv](https://arxiv.org/pdf/2605.17570)
- SFT-then-RL (202604): [arXiv](https://arxiv.org/pdf/2604.23747)
- Dr. Seg, quantile-ranked rewards (202603): [arXiv](https://arxiv.org/abs/2603.00152)
- Qwen3-VL Technical Report (202511): [arXiv](https://arxiv.org/abs/2511.21631)
- On-Policy Distillation, Thinking Machines (202510): [Blog](https://thinkingmachines.ai/blog/on-policy-distillation/)
- VLM-R1, RL for referring expression comprehension (202504): [arXiv](https://arxiv.org/abs/2504.07615)
- Understanding R1-Zero-Like Training, Dr. GRPO (202503): [arXiv](https://arxiv.org/abs/2503.20783)
- DAPO, dynamic sampling and clip-higher (202503): [arXiv](https://arxiv.org/abs/2503.14476)
- Visual-RFT, IoU rewards for visual fine-tuning (202503): [arXiv](https://arxiv.org/abs/2503.01785)
- DeepSeekMath, which introduces GRPO (202402): [arXiv](https://arxiv.org/abs/2402.03300)
- Modeling Context in Referring Expressions, RefCOCO and RefCOCO+ (201608): [arXiv](https://arxiv.org/abs/1608.00272)
- Generation and Comprehension of Unambiguous Object Descriptions, the source of RefCOCOg (201511): [arXiv](https://arxiv.org/abs/1511.02283)

### Code

- QwenLM/Qwen3-VL: [GitHub](https://github.com/QwenLM/Qwen3-VL)
- om-ai-lab/VLM-R1: [GitHub](https://github.com/om-ai-lab/VLM-R1)
- vllm-project/vllm: [GitHub](https://github.com/vllm-project/vllm)
- jxu124/refcoco: [Hugging Face](https://huggingface.co/datasets/jxu124/refcoco)
