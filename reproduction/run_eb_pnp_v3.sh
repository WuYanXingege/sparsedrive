#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mode=${1:?train, infer or score}
variant=${2:?f or g}
run=${3:?run directory}
shift 3
case "$variant" in f|g) ;; *) exit 2 ;; esac
cfg="projects/configs/eb_pnp_v3/${variant}_long.py"
seed=${EB_PNP_SEED:-0}
py=${SPARSEDRIVE_PYTHON:-$PWD/.venv/bin/python}
s1=../reproduction_assets/trainval06_eb_pnp_s1
export PYTHONPATH="$PWD" MPLCONFIGDIR="$PWD/.build/matplotlib"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1
case "$mode" in
    train)
        mkdir -p "$run" "$MPLCONFIGDIR"
        stamp=$(date +%Y%m%dT%H%M%S)
        git rev-parse HEAD >"$run/source-$stamp.txt"
        "$py" -u -m torch.distributed.run --standalone --nproc-per-node=1 tools/train.py "$cfg" \
            --launcher pytorch --deterministic --seed "$seed" --no-validate --work-dir "$run" "$@" \
            2>&1 | tee "$run/train-$stamp.log"
        ;;
    infer|score)
        weight="$run/iter_4608.pth"
        digest=$(sha256sum "$weight" | cut -d ' ' -f1)
        if [[ "$mode" == infer ]]; then
            opts=(--work-dir "$run/inference" --inference-only)
        else
            opts=(--work-dir "$run/evaluation" --predictions "$run/inference/predictions.pkl")
        fi
        "$py" scripts/eval_nuscenes_keyframe_subset.py "$cfg" "$weight" \
            --manifest docs/research/eb_pnp_v1/dataset_manifest.json --stage S1 --dataset-root "$s1/nuscenes" \
            --val-infos "$s1/infos/nuscenes_infos_val.pkl" --seed "$seed" --strict-checkpoint \
            --trusted-checkpoint-sha256 "$digest" "${opts[@]}" "$@"
        ;;
    *) exit 2 ;;
esac
