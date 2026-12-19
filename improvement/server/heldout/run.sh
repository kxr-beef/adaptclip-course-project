#!/usr/bin/env bash
set -euo pipefail
umask 077
P="$HOME/adaptclip-reproduction"
X="$(cd "$(dirname "$0")" && pwd -P)"
cd "$P"
gpu="$1"; shift
export CUDA_VISIBLE_DEVICES="$gpu" LC_ALL=C OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
exec 9>"$X/gpu-$gpu.lock"; flock -n 9
uuid="$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)"
if nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -Fxq "$uuid"; then
 echo "GPU busy: $uuid" >&2; exit 11
fi
exec /usr/bin/time -v "$P/env/bin/python" -B "$X/code/export_components.py" \
 --project "$P/AdaptCLIP" --baseline "$P/results/v1" --original-data "$P/data/mvtec" \
 --data "$X/heldout-mvtec" --stage "$X" --mode heldout \
 --source-main 5777dd7fc70283e4b6fc07a7f26803ad6a4c9135 "$@"
