#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python_bin="${SPARSEDRIVE_PYTHON:-$PWD/.venv/bin/python}"
mkdir -p reproduction/logs
log="$PWD/reproduction/logs/build_deformable_aggregation.log"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.8}"
export TORCH_CUDA_ARCH_LIST=12.0 FORCE_CUDA=1
export MAX_JOBS="${MAX_JOBS:-2}"
cd projects/mmdet3d_plugin/ops
"$python_bin" setup.py build_ext --inplace 2>&1 | tee "$log"
