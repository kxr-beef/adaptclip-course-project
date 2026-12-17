#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$HOME/adaptclip-reproduction"
project="$PWD"
logs="$PWD/logs"
if ! command -v flock >/dev/null; then echo 'flock unavailable; do not launch automatically'; exit 1; fi
exec 9>"$project/acceptance.gate.lock"
flock -n 9
printf 'Awaiting dependency import and validated dataset (UTC %s)\n' "$(date -u --iso-8601=seconds)"
for i in $(seq 1 370); do
  if grep -qs '^ENV_AND_IMPORT_OK$' "$logs/install-deps-v3.log" && grep -qs '^DATA_PREFLIGHT_OK$' "$logs/prepare-data.log"; then break; fi
  if grep -q 'Exit status: [1-9]' "$logs/install-deps-v3.log" "$logs/prepare-data.log"; then
    echo 'Preparation failed; acceptance was not started.'
    exit 1
  fi
  sleep 10
done
grep -q '^ENV_AND_IMPORT_OK$' "$logs/install-deps-v3.log"
grep -q '^DATA_PREFLIGHT_OK$' "$logs/prepare-data.log"
df -h "$project"
free_kib="$(df -Pk "$project" | awk 'END {print $4}')"
test "$free_kib" -ge 10485760
nvidia-smi --query-gpu=index,uuid,memory.free --format=csv
running="$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader)"
gpu=''
while IFS=', ' read -r index uuid available; do
  if test "$available" -ge 20500 && ! grep -Fxq "$uuid" <<<"$running"; then
    gpu="$uuid"
    break
  fi
done < <(nvidia-smi --query-gpu=index,uuid,memory.free --format=csv,noheader,nounits | sort -t, -k3,3nr)
if test -z "$gpu"; then echo 'No idle GPU with at least 20500 MiB free; no experiment started.'; exit 1; fi
printf 'Selected physical GPU: %s\\n' "$gpu"
exec "$project/env/bin/python" "$project/ops/run_recorded.py" acceptance \
    --project "$project/AdaptCLIP" --data "$project/data/mvtec" \
    --results "$project/results/v1" --env-record "$logs/pip-freeze.txt" \
    --gpu "$gpu" --batch-size 1
