#!/usr/bin/env bash
# Usage: run_and_eval.sh <run_name> [<run_name> ...]   (GRPO configs in studies/grounding/configs/)
# Trains each run (resuming if interrupted, skipping if finished), then scores all its checkpoints on the 4,500-expression dev subset.
cd "$(dirname "$0")/../../.." || exit 1
for run_name in "$@"; do
  echo "$(date '+%F %T') start $run_name"
  if python src/grpo.py --configs studies/grounding/configs/$run_name.yaml --resume >> results/${run_name}_train.log 2>&1; then
    echo "$(date '+%F %T') done $run_name"
  else
    echo "$(date '+%F %T') FAILED $run_name"; continue
  fi
  python studies/grounding/src/eval_checkpoints.py --runs $run_name >> results/${run_name}_dev_curve.log 2>&1 \
    && echo "$(date '+%F %T') done dev curve $run_name" || echo "$(date '+%F %T') FAILED dev curve $run_name"
done
