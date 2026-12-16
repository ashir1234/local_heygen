#!/usr/bin/env bash
# Phase 0 checkpoint: verify GPU, CUDA, PyTorch-CUDA, ffmpeg and conda inside WSL2.
set -u
CONDA_ROOT="${CONDA_ROOT:-$HOME/miniforge3}"
CHECK_ENV="${CHECK_ENV:-torchcheck}"

echo "== OS =="
lsb_release -ds
uname -r

echo "== GPU =="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || { echo "FAIL: nvidia-smi"; exit 1; }
nvidia-smi | grep -o "CUDA UMD Version: [0-9.]*\|CUDA Version: [0-9.]*"

echo "== PyTorch (env: $CHECK_ENV) =="
"$CONDA_ROOT/envs/$CHECK_ENV/bin/python" - <<'EOF' || { echo "FAIL: torch"; exit 1; }
import torch
assert torch.cuda.is_available(), "CUDA not available to PyTorch"
p = torch.cuda.get_device_properties(0)
print(f"torch {torch.__version__} | built for CUDA {torch.version.cuda} | {p.name} | {p.total_memory/2**30:.1f} GiB")
EOF

echo "== ffmpeg =="
ffmpeg -version | head -1 || { echo "FAIL: ffmpeg"; exit 1; }

echo "== conda =="
"$CONDA_ROOT/bin/conda" --version || { echo "FAIL: conda"; exit 1; }

echo "ALL CHECKS PASSED"
