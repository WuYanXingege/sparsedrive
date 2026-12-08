#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# -lt 2 || $# -gt 3 ]]; then
    echo 'Usage: bash reproduction/run_train.sh {mini-smoke|mini-benchmark|smoke|benchmark|formal} RUN_DIR [CHECKPOINT]' >&2
    exit 2
fi
mode="$1"
run_dir="$2"
python_bin="${SPARSEDRIVE_PYTHON:-$PWD/.venv/bin/python}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export MPLCONFIGDIR="$PWD/.build/matplotlib"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
case "$mode" in
    mini-smoke) suffix=_mini_smoke ;;
    mini-benchmark) suffix=_mini ;;
    smoke) suffix=_smoke ;;
    benchmark) suffix=_benchmark ;;
    formal) suffix= ;;
    *) exit 2 ;;
esac
if [[ "$mode" == mini-* ]]; then
    root=data/nuscenes-mini
    split=v1.0-mini
else
    root=data/nuscenes
    split=v1.0-trainval
fi
mkdir -p "$run_dir" "$MPLCONFIGDIR"
"$python_bin" -m reproduction.audit_data "$root" "$split" --out "$run_dir/data_audit.json"
"$python_bin" -m reproduction.prepare_backbone 2>&1 | tee -a "$run_dir/prepare_backbone.log"
resume=()
config_options=()
log="$run_dir/train.log"
if [[ $# -eq 3 ]]; then
    resume=(--resume-from "$3")
    log="$run_dir/resume-$(date -u +%Y%m%dT%H%M%SZ).log"
fi
if [[ -n "${STAGE1_SHA256:-}" ]]; then
    config_options=(--cfg-options "single_gpu_stage2.stage1_sha256=$STAGE1_SHA256")
fi
"$python_bin" -u -m torch.distributed.run --standalone --nproc-per-node=1 tools/train.py \
    "projects/configs/sparsedrive_small_stage2_single${suffix}.py" --launcher pytorch \
    --deterministic --seed 0 --work-dir "$run_dir" --no-validate "${resume[@]}" "${config_options[@]}" 2>&1 | tee "$log"
