#!/usr/bin/env bash
# Usage: run_distill.sh <run_name> [<run_name> ...]   (distillation configs in studies/grounding/configs/)
# Each round runs three processes, because teacher and training do not fit on the GPU together:
# the student samples, the teacher scores, the student trains. Finished rounds are skipped, so the script can be rerun.
cd "$(dirname "$0")/../../.." || exit 1
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}  # set HF_HUB_OFFLINE=0 for a teacher whose cached snapshot is incomplete (Qwen3.5-2B)
for run_name in "$@"; do
  config=studies/grounding/configs/$run_name.yaml
  rounds=$(python -c "import yaml; train = yaml.safe_load(open('$config'))['train']; print(train['max_steps'] // train['round_steps'])")
  round_steps=$(python -c "import yaml; print(yaml.safe_load(open('$config'))['train']['round_steps'])")
  echo "$(date '+%F %T') start $run_name"
  for round_index in $(seq 0 $((rounds - 1))); do
    done_step=$(( (round_index + 1) * round_steps ))
    if [ -d ckpts/$run_name/step-$done_step ] || [ -d ckpts/$run_name/final ]; then continue; fi
    for stage in sample score train; do
      if [ $stage = sample ] && [ -f ckpts/$run_name/rounds/round${round_index}_samples.jsonl ]; then continue; fi
      if [ $stage = score ] && [ -f ckpts/$run_name/rounds/round${round_index}_teacher.pt ]; then continue; fi
      python src/distill_grounding.py --config $config --stage $stage --round $round_index >> results/${run_name}_train.log 2>&1 \
        || { echo "$(date '+%F %T') FAILED $run_name round $round_index $stage"; continue 3; }
    done
    echo "$(date '+%F %T') done round $round_index $run_name"
  done
  echo "$(date '+%F %T') done $run_name"
  python studies/grounding/src/eval_checkpoints.py --runs $run_name >> results/${run_name}_dev_curve.log 2>&1 \
    && echo "$(date '+%F %T') done dev curve $run_name" || echo "$(date '+%F %T') FAILED dev curve $run_name"
done
