#!/usr/bin/env bash
set -euo pipefail
P="$HOME/adaptclip-reproduction"
X="$P/diagnosis-stage/c-components-v1"
export LC_ALL=C CUDA_VISIBLE_DEVICES=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
exec 9>"$X/work.lock"
flock -n 9
uuid="$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=uuid --format=csv,noheader)"
if nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -Fxq "$uuid"; then exit 11; fi
cd "$P"
exec /usr/bin/time -v "$P/env/bin/python" -B "$X/code/export_components.py" \
 --project "$P/AdaptCLIP" --data "$P/data/mvtec" --baseline "$P/results/v1" \
 --out "$X" --source-main 101fa97a85488a6173c0ddd8627e86ca0f3a0d15 --scope "$1"
