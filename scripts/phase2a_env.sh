#!/usr/bin/env bash
set -euo pipefail
base="$PWD/outputs/phase2/a"
export UV_CACHE_DIR="$base/uv-cache"
env_dir="$base/cpu-env"
uv_bin="$HOME/.local/bin/uv"
mkdir -p "$base"
if [[ ! -x "$env_dir/bin/python" ]]; then
    "$uv_bin" venv --python /usr/bin/python3 "$env_dir"
fi
"$uv_bin" pip install --python "$env_dir/bin/python" --no-progress \
    --index https://download.pytorch.org/whl/cpu --default-index https://pypi.org/simple \
    'torch==2.7.1+cpu' numpy==1.26.4 scipy==1.11.4 matplotlib==3.6.3
"$env_dir/bin/python" -c 'import torch, numpy; assert torch.version.cuda is None; print(torch.__version__, numpy.__version__)'
