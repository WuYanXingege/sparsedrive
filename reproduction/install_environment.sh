#!/usr/bin/env bash
set -euo pipefail

repo_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$repo_dir"
unset PYTHONPATH
venv_dir=${SPARSEDRIVE_VENV:-"$repo_dir/.venv"}
python_base=${SPARSEDRIVE_PYTHON:-python3.10}
torch_index=https://download.pytorch.org/whl/cu128
pypi_index=https://pypi.org/simple
mmcv_url=https://codeload.github.com/open-mmlab/mmcv/tar.gz/refs/tags/v1.7.1
mmcv_sha256=8a2a16ee99b436d9506fe393d09ab17f0209ba8d27d785f3c94c4c3f97e97123
build_archive="$repo_dir/.build/mmcv-1.7.1.tar.gz"
wheel_dir="$repo_dir/.build/wheels"

mkdir -p "$wheel_dir" "$repo_dir/logs"
exec > >(tee "$repo_dir/logs/install-environment.log") 2>&1

"$python_base" -c 'import sys; assert sys.version_info[:2] == (3, 10), sys.version'
if [[ ! -x "$venv_dir/bin/python" ]]; then
  "$python_base" -m venv --copies "$venv_dir"
fi
python_env="$venv_dir/bin/python"
"$python_env" -VV

# A copied Conda Python looks for its compiler runtime under the venv prefix.
base_prefix=$("$python_env" -c 'import sys; print(sys.base_prefix)')
for runtime_lib in libstdc++.so.6 libgcc_s.so.1; do
  if [[ -f "$base_prefix/lib/$runtime_lib" ]]; then
    cp -L "$base_prefix/lib/$runtime_lib" "$venv_dir/lib/"
    sha256sum "$venv_dir/lib/$runtime_lib"
  fi
done
"$python_env" -c 'import sqlite3; print("SQLite", sqlite3.sqlite_version)'

"$python_env" -m pip --no-cache-dir install --no-compile --index-url "$pypi_index" \
  -c "$repo_dir/reproduction/requirements-torch-cu128.lock" \
  -r "$repo_dir/reproduction/requirements-cu128.lock"
"$python_env" -m pip --no-cache-dir install --no-compile --index-url "$torch_index" \
  --extra-index-url "$pypi_index" -r "$repo_dir/reproduction/requirements-torch-cu128.lock"

site_packages=$("$python_env" -c 'from sysconfig import get_path; print(get_path("purelib"))')
motmetrics_patch="$repo_dir/reproduction/motmetrics_py310.patch"
if patch --directory "$site_packages" --strip 1 --forward --dry-run --input "$motmetrics_patch"; then
  patch --directory "$site_packages" --strip 1 --forward --input "$motmetrics_patch"
else
  patch --directory "$site_packages" --strip 1 --reverse --force --dry-run --input "$motmetrics_patch"
fi

export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-12.8}
export TORCH_CUDA_ARCH_LIST=12.0
export MAX_JOBS=${MAX_JOBS:-5}
export CC=${CC:-gcc}
export CXX=${CXX:-g++}
export CFLAGS="${CFLAGS:--g0}"
export CXXFLAGS="${CXXFLAGS:--g0}"
"$CUDA_HOME/bin/nvcc" --version
if ! "$CUDA_HOME/bin/nvcc" --list-gpu-code | rg -x sm_120 >/dev/null; then
  printf 'CUDA toolkit does not support sm_120\n' >&2
  exit 1
fi
"$CXX" --version

if [[ ! -f "$build_archive" ]]; then
  curl --fail --location --retry 3 "$mmcv_url" -o "$build_archive.part"
  mv "$build_archive.part" "$build_archive"
fi
printf '%s  %s\n' "$mmcv_sha256" "$build_archive" | sha256sum --check -
mmcv_build=$(mktemp -d "${SPARSEDRIVE_BUILD_TMP:-/tmp}/sparsedrive-mmcv-build.XXXXXX")
tar -xzf "$build_archive" -C "$mmcv_build"
(
  cd "$mmcv_build/mmcv-1.7.1"
  patch --batch -p1 < "$repo_dir/reproduction/mmcv_torch28.patch"
  FORCE_CUDA=1 MMCV_WITH_OPS=1 "$python_env" -m pip --no-cache-dir wheel \
    --no-build-isolation --no-deps --wheel-dir "$wheel_dir" .
)
"$python_env" -m pip install --no-compile --force-reinstall --no-deps "$wheel_dir"/mmcv_full-1.7.1-*.whl
"$python_env" -m pip check
"$python_env" -m pip list --format=freeze | tee "$repo_dir/logs/installed-packages.txt"
