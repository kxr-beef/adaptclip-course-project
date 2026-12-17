#!/usr/bin/env bash
set -euo pipefail
data="${1:?Usage: bash run_baselines.sh DATA OUTPUT [screw bottle grid]}"
output="${2:?Output directory required}"
shift 2
categories=("$@")
if [ ${#categories[@]} -eq 0 ]; then categories=(screw bottle grid); fi
for category in "${categories[@]}"; do
  for shot in 0 1 2 4; do
    seeds=(10)
    if [ "$shot" -gt 0 ]; then seeds=(10 20 30); fi
    for seed in "${seeds[@]}"; do
      destination="$output/$category/shot_$shot/seed_$seed"
      if [ -f "$destination/SUCCESS" ]; then continue; fi
      python server_baseline.py --data "$data" --output "$destination" \
        --category "$category" --shot "$shot" --seed "$seed" --batch-size 1
    done
  done
done
