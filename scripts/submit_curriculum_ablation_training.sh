#!/bin/bash
# Usage: bash scripts/submit_curriculum_ablation_training.sh [one|four]
set -euo pipefail
cd "$(dirname "$0")/.."
project_dir="$PWD"

case "${1:-four}" in
    one) training_dir=one_step; suffix="" ;;
    four) training_dir=four_steps; suffix="_4_steps" ;;
    *) echo "Usage: bash scripts/submit_curriculum_ablation_training.sh [one|four]" >&2; exit 2 ;;
esac

configs=()
for seed in 42 123 2026; do
    for model in mix_40r_30m_30s shuffled_100; do
        config="$project_dir/experiments_config/train/new/seed_$seed/$training_dir/${model}${suffix}.json"
        if [[ ! -f "$config" ]]; then
            echo "Training config not found: $config" >&2
            exit 1
        fi
        configs+=("$config")
    done
done

mkdir -p logs
# Pending array tasks read this list when they start.
TRAIN_CONFIG_LIST="$(mktemp "$project_dir/logs/train_configs.XXXXXX")"
export TRAIN_CONFIG_LIST
printf '%s\n' "${configs[@]}" > "$TRAIN_CONFIG_LIST"

count="${#configs[@]}"
echo "Submitting $count configs; Slurm determines how many run simultaneously."
echo "Config list: $TRAIN_CONFIG_LIST"
sbatch --chdir="$project_dir" --export=ALL \
    --array="0-$((count - 1))" "$project_dir/scripts/train_new.slurm"
