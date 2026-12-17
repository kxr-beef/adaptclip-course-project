#!/usr/bin/env bash
set -euo pipefail
cd "$HOME/adaptclip-reproduction"
P="$PWD/fusion-stage/v1"
phase="$1"
export LC_ALL=C CUDA_VISIBLE_DEVICES=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
exec 9>"$P/work.lock"
flock -n 9
uuid="$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=uuid --format=csv,noheader)"
if nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -Fxq "$uuid"; then exit 11; fi
exec /usr/bin/time -v env/bin/python -B "$P/code/predict.py" "$phase" --project "$PWD/AdaptCLIP" \
  --baseline "$PWD/results/v1" --data "$PWD/data/mvtec" --out "$P" --plan "$P/records/reference_plan.json"
