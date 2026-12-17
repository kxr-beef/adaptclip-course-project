#!/usr/bin/env bash
set -euo pipefail
umask 077
project="$HOME/adaptclip-reproduction"
export CONDA_PKGS_DIRS="$project/cache/conda"
export PIP_NO_CACHE_DIR=1
export PIP_DISABLE_PIP_VERSION_CHECK=1
conda="$HOME/miniconda3/bin/conda"
{
  echo "Conda path: $conda"
  "$conda" --version
  echo "Creating isolated Python 3.10 (no system or base changes)."
  "$conda" create -y --override-channels -c https://repo.anaconda.com/pkgs/main --no-default-packages --prefix "$project/env" python=3.10 pip
  py="$project/env/bin/python"
  "$py" --version
  "$py" -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
  CUDA_VISIBLE_DEVICES=1 "$py" -c 'import torch, torchvision; print("torch", torch.__version__, "torchvision", torchvision.__version__, "built CUDA", torch.version.cuda); assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0)); x=torch.arange(16,device="cuda"); print("CUDA sum:", x.sum().item())'
  echo "CUDA_TOOLCHAIN_OK"
} 2>&1
