#!/usr/bin/env bash
set -euo pipefail
umask 077
export LC_ALL=C
cd "$HOME/adaptclip-reproduction"
p="$PWD"
results="$p/results/v1"
a="$results/screw/shot_0/seed_10"
exec 9>"$p/acceptance.gate.lock"
flock -n 9
gpu="$("$p/env/bin/python" -c 'import sys,json; print(json.load(open(sys.argv[1]))["gpu_selector"])' "$a/run.json")"
if nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -Fxq "$gpu"; then
  echo "GPU already running a compute process; batch not started."
  exit 1
fi
free="$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)"
test "$free" -ge 20500
common=(--project "$p/AdaptCLIP" --data "$p/data/mvtec" --results "$results"
        --env-record "$p/logs/pip-freeze.txt" --gpu "$gpu" --batch-size 1 --acceptance-run "$a")
for phase in screw-few expansion; do
  "$p/env/bin/python" "$p/ops/run_recorded.py" "$phase" "${common[@]}"
  "$p/env/bin/python" "$p/ops/summarize_stage.py" "$phase" --results "$results" --handoff "$p/handoff"
done
printf '%s\n' ALL_BASELINES_DONE
