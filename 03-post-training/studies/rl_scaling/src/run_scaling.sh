#!/usr/bin/env bash
# Usage: run_scaling.sh <trunk_run> <max_steps> [decay_steps] [decay_schedule]   (trunk configs in studies/rl_scaling/configs/, generated branch configs in configs/branches/)
# decay_steps: length of a branch (default 60). decay_schedule: linear_decay (default) or sqrt_decay.
# Trains or continues the constant-rate trunk to max_steps, scores its snapshots on the dev subset, then runs and scores
# a short decay branch from every kept trunk checkpoint that has none yet. Rerunning with a larger max_steps continues the trunk.
cd "$(dirname "$0")/../../.." || exit 1
trunk=$1
max_steps=$2
decay_steps=${3:-60}
decay_schedule=${4:-linear_decay}
configs=studies/rl_scaling/configs
python src/grpo.py --configs $configs/$trunk.yaml --resume --max_steps $max_steps >> results/${trunk}_train.log 2>&1 \
  || { echo "$(date '+%F %T') FAILED trunk $trunk"; exit 1; }
echo "$(date '+%F %T') done trunk $trunk to step $max_steps"
python studies/grounding/src/eval_checkpoints.py --runs $trunk >> results/${trunk}_dev_curve.log 2>&1 \
  || { echo "$(date '+%F %T') FAILED dev curve $trunk"; exit 1; }
for checkpoint in ckpts/$trunk/trunk_checkpoints/step-*.pt; do
  branch_step=$(basename $checkpoint .pt); branch_step=${branch_step#step-}
  branch=${trunk}_branch_step${branch_step}
  if [ $decay_steps != 60 ]; then branch=${branch}_decay${decay_steps}; fi
  if [ $decay_schedule != linear_decay ]; then branch=${branch}_${decay_schedule}; fi
  if [ ! -d ckpts/$branch/final ]; then
    printf 'defaults: ../%s.yaml  # a %s-step decay that leaves the trunk at step %s\nrun_name: %s\ntrain:\n  branch_from: %s\n  branch_step: %s\n  max_steps: %s\n  lr_schedule: %s\n  warmup_steps: 0\n  snapshot_steps: 0\n  save_steps: 0\n  trunk_checkpoint_steps: []\n  keep_checkpoint: false\n' \
      $trunk $decay_steps $branch_step $branch $trunk $branch_step $decay_steps $decay_schedule > $configs/branches/$branch.yaml
    python src/grpo.py --configs $configs/branches/$branch.yaml >> results/${branch}_train.log 2>&1 \
      || { echo "$(date '+%F %T') FAILED branch $branch"; continue; }
  fi
  python studies/grounding/src/eval_checkpoints.py --runs $branch --skip_start_model >> results/${branch}_dev_curve.log 2>&1 \
    && python studies/grounding/src/eval_checkpoints.py --runs $branch --skip_start_model --sample_best 4 >> results/${branch}_dev_curve.log 2>&1 \
    && echo "$(date '+%F %T') done branch $branch" || echo "$(date '+%F %T') FAILED scoring $branch"
done
echo "$(date '+%F %T') all done $trunk"
