#!/usr/bin/env bash
# Usage: run_decay_controls.sh <trunk_run> [<trunk_run> ...]   (control configs are written to studies/rl_scaling/configs/controls/)
# The control of a decay branch: from every kept trunk state that has a 60-step linear decay branch, 60 more steps at the constant
# rate, on the same prompts. Each control is scored like a branch end (greedy, then 4 samples). Finished controls are skipped.
cd "$(dirname "$0")/../../.." || exit 1
configs=studies/rl_scaling/configs
mkdir -p $configs/controls
for trunk in "$@"; do
  for checkpoint in ckpts/$trunk/trunk_checkpoints/step-*.pt; do
    branch_step=$(basename $checkpoint .pt); branch_step=${branch_step#step-}
    [ -d ckpts/${trunk}_branch_step${branch_step}/final ] || continue  # only where a decay branch exists to compare with
    control=${trunk}_control_step${branch_step}
    if [ ! -d ckpts/$control/final ]; then
      printf 'defaults: ../%s.yaml  # the control of the decay branch at step %s: 60 steps at the constant rate\nrun_name: %s\ntrain:\n  branch_from: %s\n  branch_step: %s\n  max_steps: 60\n  lr_schedule: constant\n  warmup_steps: 0\n  snapshot_steps: 0\n  save_steps: 0\n  trunk_checkpoint_steps: []\n  keep_checkpoint: false\n' \
        $trunk $branch_step $control $trunk $branch_step > $configs/controls/$control.yaml
      python src/grpo.py --configs $configs/controls/$control.yaml >> results/${control}_train.log 2>&1 \
        || { echo "$(date '+%F %T') FAILED control $control"; continue; }
    fi
    python studies/grounding/src/eval_checkpoints.py --runs $control --skip_start_model >> results/${control}_dev_curve.log 2>&1 \
      && python studies/grounding/src/eval_checkpoints.py --runs $control --skip_start_model --sample_best 4 >> results/${control}_dev_curve.log 2>&1 \
      && echo "$(date '+%F %T') done control $control" || echo "$(date '+%F %T') FAILED scoring $control"
  done
done
echo "$(date '+%F %T') all controls done"
