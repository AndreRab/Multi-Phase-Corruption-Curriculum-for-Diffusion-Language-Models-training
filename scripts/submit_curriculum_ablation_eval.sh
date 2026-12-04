#!/bin/bash
# Usage: bash scripts/submit_curriculum_ablation_eval.sh [one|four] [sbatch options]
set -euo pipefail

training_mode=four
case "${1:-}" in
    one|four) training_mode="$1"; shift ;;
esac

for steps in 1 2 4 8 16 32 64 100; do
    case "$steps" in
        1|2) time_limit=00:30:00 ;;
        4) time_limit=00:45:00 ;;
        8) time_limit=01:00:00 ;;
        16) time_limit=01:30:00 ;;
        32) time_limit=02:30:00 ;;
        64|100) time_limit=04:00:00 ;;
    esac

    echo "Denoising steps: $steps, default time limit: $time_limit"
    EVAL_SUITE=curriculum_ablation \
        EVAL_JOB_PREFIX=eval_curriculum_ablation \
        EVAL_CONFIG_PATTERN="*/denoising_$steps/${training_mode}_step_training.json" \
        bash "$(dirname "$0")/submit_new_eval.sh" --time="$time_limit" "$@"
done
