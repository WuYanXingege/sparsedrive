#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
action=${1:?expected train, infer, or score}
arm=${2:?expected a, uni, bi, or bi_smoke}
run=${3:?expected run directory}
shift 3
case "$arm" in
    a|uni|bi) config="projects/configs/pnp_joint_refinement/${arm}_long.py"; final=18432 ;;
    bi_smoke) config="projects/configs/pnp_joint_refinement/bi_smoke.py"; final=192 ;;
    *) exit 2 ;;
esac
seed=${JOINT_SEED:-0}
py=${SPARSEDRIVE_PYTHON:-$PWD/.venv/bin/python}
dataset=../reproduction_assets/trainval06_eb_pnp_s1
export PYTHONPATH="$PWD" MPLCONFIGDIR="$PWD/.build/matplotlib"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1
mkdir -p "$run" "$MPLCONFIGDIR"
case "$action" in
    train)
        test -s "$dataset/infos-audit.json"
        stamp=$(date +%Y%m%dT%H%M%S)
        git rev-parse HEAD >"$run/source-$stamp.txt"
        "$py" -u -m torch.distributed.run --standalone --nproc-per-node=1 tools/train.py "$config" \
            --launcher pytorch --deterministic --seed "$seed" --no-validate --work-dir "$run" "$@" \
            2>&1 | tee "$run/train-$stamp.log"
        ;;
    infer|score)
        checkpoint="$run/iter_$final.pth"
        digest=$(sha256sum "$checkpoint" | cut -d ' ' -f1)
        cmd=("$py" scripts/eval_nuscenes_keyframe_subset.py "$config" "$checkpoint"
             --manifest docs/research/eb_pnp_v1/dataset_manifest.json --stage S1
             --dataset-root "$dataset/nuscenes" --val-infos "$dataset/infos/nuscenes_infos_val.pkl"
             --seed "$seed" --strict-checkpoint --trusted-checkpoint-sha256 "$digest")
        if [[ "$action" == infer ]]; then
            /usr/bin/time -f '%e' -o "$run/inference_wall_seconds.txt" "${cmd[@]}" \
                --work-dir "$run/inference" --inference-only "$@" 2>&1 | tee "$run/inference.console.log"
        else
            "${cmd[@]}" --work-dir "$run/evaluation" --predictions "$run/inference/predictions.pkl" \
                "$@" 2>&1 | tee "$run/evaluation.console.log"
        fi
        ;;
    *) exit 2 ;;
esac
