#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
study=work_dirs/pnp_joint_refinement_v1
reports=docs/research/pnp_joint_refinement_v1
entry=reproduction/run_pnp_joint_refinement.sh
export PYTHONPATH="$PWD" MPLCONFIGDIR="$PWD/.build/matplotlib"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1
mkdir -p "$study"
exec 9>"$study/suite.lock"
flock -n 9 || { echo "Another suite is running." >&2; exit 1; }
exec >>"$study/suite.log" 2>&1
trap 'echo "$(date -Is) suite exit=$?"' EXIT
python3 -c "import json; assert json.load(open('$reports/engineering_report.json'))['passed']"
test -s "$reports/holdout_inventory.json"

evaluate() {
    local mode=$1 folder=$2 artifact=$3
    if [[ -s "$run/$folder/$artifact" ]]; then
        return
    fi
    if [[ -d "$run/$folder" ]]; then
        mv -- "$run/$folder" "$run/$folder.partial-$(date +%Y%m%dT%H%M%S)"
    fi
    echo "$(date -Is) seed $JOINT_SEED $arm $mode"
    bash "$entry" "$mode" "$arm" "$run"
    test -s "$run/$folder/$artifact"
}

for JOINT_SEED in 0 1; do
    export JOINT_SEED
    order=(a uni bi)
    if [[ "$JOINT_SEED" == 1 ]]; then order=(a bi uni); fi
    for arm in "${order[@]}"; do
        run="$study/seed$JOINT_SEED/${arm}_long"
        mkdir -p "$run"
        if [[ ! -s "$run/parameter_audit.json" || ! -s "$run/iter_18432.pth" ]]; then
            available=$(df -B1 --output=avail "$run" | tail -1)
            if (( available < 12 * 1024**3 )); then
                echo "Disk free before training: $available bytes"
                exit 1
            fi
            last=$(find "$run" -maxdepth 1 -type f -name 'iter_*.pth' | sort -V | tail -1)
            resume=()
            if [[ -n "$last" ]]; then
                if [[ "$last" == */iter_18432.pth ]]; then
                    echo "Final checkpoint exists without a completed parameter audit. Inspect the log."
                    exit 1
                fi
                resume=(--resume-from "$last")
            fi
            echo "$(date -Is) seed $JOINT_SEED $arm train ${resume[*]}"
            bash "$entry" train "$arm" "$run" "${resume[@]}" >>"$run/train.console.log" 2>&1
        fi
        python3 -c "import json; assert json.load(open('$run/parameter_audit.json'))['micro_iters'] == 18432"
        evaluate infer inference predictions.pkl
        evaluate score evaluation metrics.json
        echo "$(date -Is) seed $JOINT_SEED $arm scoring complete"
    done
done
.venv/bin/python -m reproduction.collect_pnp_joint_refinement
echo "$(date -Is) collection complete"
