#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# -lt 3 ]]; then
    echo 'Usage: bash reproduction/run_eb_pnp.sh {train|eval} {a|b|c|d|e} RUN_DIR [ARGS]' >&2
    exit 2
fi
action="$1"
variant="$2"
run="$3"
shift 3
case "$variant" in
    a) config=a_baseline ;;
    b) config=b_memory ;;
    c) config=c_calibrated ;;
    d) config=d_full ;;
    e) config=e_attention ;;
    *) exit 2 ;;
esac
config="projects/configs/eb_pnp_v1/$config.py"
python_bin="${SPARSEDRIVE_PYTHON:-$PWD/.venv/bin/python}"
export PYTHONPATH="$PWD"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR="$PWD/.build/matplotlib"
mkdir -p "$run" "$MPLCONFIGDIR"
printf '%s\n' DEVELOPMENT_SUBSET_RESULTS > "$run/scope.txt"
case "$action" in
    train)
        "$python_bin" -u -m torch.distributed.run --standalone --nproc-per-node=1 tools/train.py "$config" \
            --launcher pytorch --deterministic --seed 0 --no-validate --work-dir "$run" "$@" \
            2>&1 | tee "$run/train-$(date +%Y%m%dT%H%M%S).log"
        ;;
    eval)
        checkpoint="$1"
        shift
        "$python_bin" -u -m torch.distributed.run --standalone --nproc-per-node=1 tools/test.py "$config" "$checkpoint" \
            --launcher pytorch --deterministic --strict-checkpoint --eval bbox \
            --resolved-config "$run/config.py" --out "$run/predictions.pkl" --metrics-out "$run/metrics.json" \
            --cfg-options "work_dir=$run" "$@" 2>&1 | tee "$run/eval.log"
        ;;
    *) exit 2 ;;
esac
