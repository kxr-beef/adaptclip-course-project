#!/usr/bin/env bash
set -euo pipefail
umask 077
P="$HOME/adaptclip-reproduction"
X="$P/improvement-stage/c-phase1-v1"
cd "$P"
gpu="$1"; mode="$2"; shift 2
export CUDA_VISIBLE_DEVICES="$gpu" LC_ALL=C OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
exec 9>"$X/gpu-$gpu.lock"; flock -n 9
uuid="$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)"
if nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -Fxq "$uuid"; then
 echo "GPU busy; refusing launch" >&2; exit 11
fi
exec /usr/bin/time -v "$P/env/bin/python" -B "$X/code/export_components.py" \
  --project "$P/AdaptCLIP" --baseline "$P/results/v1" --original-data "$P/data/mvtec" \
  --data "$X/aux-mvtec" --stage "$X" --mode "$mode" \
  --source-main 71d1bacbb047e309598b3fc34d4c31fc30518af0 "$@"
