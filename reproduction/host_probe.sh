#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."
date -Is
uname -srmo
cat /etc/os-release
systemd-detect-virt
lscpu | rg 'CPU\(s\)|Model name|Socket\(s\)|Thread\(s\)|Core\(s\)|型号名称|每个核|每个座'
free -h
df -hT . /tmp
nvidia-smi --query-gpu=name,driver_version,memory.total,memory.free,compute_cap --format=csv
nvcc --version
gcc --version | head -n 1
ninja --version
if [[ -x .venv/bin/python ]]; then
    .venv/bin/python - <<'PY'
import platform
import torch
import torchvision
print('python', platform.python_version())
print('torch', torch.__version__, 'torchvision', torchvision.__version__, 'runtime CUDA', torch.version.cuda)
print('torch CUDA available', torch.cuda.is_available())
if torch.cuda.is_available():
    print('device', torch.cuda.get_device_name(), 'arch list', torch.cuda.get_arch_list())
PY
fi
