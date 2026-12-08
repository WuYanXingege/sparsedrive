#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# -ne 1 ]]; then
    echo 'Usage: bash reproduction/prepare_data.sh {mini|trainval}' >&2
    exit 2
fi
case "$1" in
    mini) root=./data/nuscenes-mini; converter_version=v1.0-mini ;;
    trainval) root=./data/nuscenes; converter_version=v1.0 ;;
    *) exit 2 ;;
esac
python_bin="${SPARSEDRIVE_PYTHON:-$PWD/.venv/bin/python}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export MPLCONFIGDIR="$PWD/.build/matplotlib"
run_dir="work_dirs/data_$1"
mkdir -p "$run_dir" "$MPLCONFIGDIR"
"$python_bin" -m reproduction.audit_data "$root" "v1.0-$1" --out "$run_dir/data_audit.json" | tee "$run_dir/data_audit.log"
"$python_bin" -u tools/data_converter/nuscenes_converter.py nuscenes --root-path "$root" --canbus "$root" \
    --version "$converter_version" --out-dir ./data/infos --extra-tag nuscenes --skip-test --require-complete \
    2>&1 | tee "$run_dir/converter.log"
