#!/usr/bin/env bash
set -euo pipefail
umask 077
export PIP_NO_CACHE_DIR=1
export PIP_DISABLE_PIP_VERSION_CHECK=1
cd "$HOME/adaptclip-reproduction"
py="$PWD/env/bin/python"
"$py" -m pip install --retries 2 --timeout 30 -r requirements-server-v3.txt
"$py" -m pip check
(
  cd AdaptCLIP
  CUDA_VISIBLE_DEVICES=1 "$py" -c 'import torch, torchvision, cv2, numpy, PIL, tabulate; import test; from tools import Evaluator; assert torch.cuda.is_available(); assert torch.arange(16,device="cuda").sum().item()==120; print("PyTorch",torch.__version__,"CUDA",torch.version.cuda,"NumPy",numpy.__version__,"Pillow",PIL.__version__,"OpenCV",cv2.__version__); print("AdaptCLIP test imported from:", test.__file__); print("Evaluator:", Evaluator.__module__); print("tabulate:", tabulate.__version__)'
)
"$py" -m pip freeze --all > logs/pip-freeze.txt
"$HOME/miniconda3/bin/conda" list --prefix "$PWD/env" --explicit > logs/conda-explicit.txt
printf '%s\n' ENV_AND_IMPORT_OK
