#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

mode="${1:?expected train, infer, or score}"
model="${2:?expected a, d1, or d2}"
run="${3:?expected a run directory}"
shift 3
case "$model" in
    a|d1|d2) config="projects/configs/eb_pnp_v2/${model}_long.py" ;;
    *) exit 2 ;;
esac
seed="${EB_PNP_SEED:-0}"
python_bin="${SPARSEDRIVE_PYTHON:-$PWD/.venv/bin/python}"
s1="../reproduction_assets/trainval06_eb_pnp_s1"
export PYTHONPATH="$PWD" MPLCONFIGDIR="$PWD/.build/matplotlib"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1

case "$mode" in
    train)
        test -s "$s1/infos-audit.json"
        mkdir -p "$run" "$MPLCONFIGDIR"
        stamp=$(date +%Y%m%dT%H%M%S)
        git rev-parse HEAD >"$run/source-$stamp.txt"
        "$python_bin" -u -m torch.distributed.run --standalone --nproc-per-node=1 tools/train.py "$config" \
            --launcher pytorch --deterministic --seed "$seed" --no-validate --work-dir "$run" "$@" \
            2>&1 | tee "$run/train-$stamp.log"
        ;;
    infer|score)
        checkpoint="$run/iter_4608.pth"
        digest=$(sha256sum "$checkpoint" | cut -d ' ' -f1)
        if [[ "$mode" == infer ]]; then
            options=(--work-dir "$run/inference" --inference-only)
        else
            options=(--work-dir "$run/evaluation" --predictions "$run/inference/predictions.pkl")
        fi
        "$python_bin" scripts/eval_nuscenes_keyframe_subset.py "$config" "$checkpoint" \
            --manifest docs/research/eb_pnp_v1/dataset_manifest.json --stage S1 --dataset-root "$s1/nuscenes" \
            --val-infos "$s1/infos/nuscenes_infos_val.pkl" --seed "$seed" --strict-checkpoint \
            --trusted-checkpoint-sha256 "$digest" "${options[@]}" "$@"
        ;;
    *) exit 2 ;;
esac
