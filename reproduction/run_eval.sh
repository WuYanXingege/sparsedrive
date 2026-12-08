#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# -lt 4 || $# -gt 5 ]]; then
    echo 'Usage: bash reproduction/run_eval.sh {mini|trainval} CHECKPOINT SHA256 RUN_DIR [scene]' >&2
    exit 2
fi
split="$1"
checkpoint="$2"
expected_hash="$3"
run_dir="$4"
mode="${5:-validation}"
python_bin="${SPARSEDRIVE_PYTHON:-$PWD/.venv/bin/python}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export MPLCONFIGDIR="$PWD/.build/matplotlib"
case "$split" in
    mini)
        config=projects/configs/sparsedrive_small_stage2_single_eval_mini.py
        dataset=data/nuscenes-mini
        infos=data/infos/mini/nuscenes_infos_val.pkl
        ;;
    trainval)
        config=projects/configs/sparsedrive_small_stage2_single_eval.py
        dataset=data/nuscenes
        infos=data/infos/nuscenes_infos_val.pkl
        ;;
    *) exit 2 ;;
esac
mkdir -p "$run_dir" "$MPLCONFIGDIR"
options=("work_dir=$run_dir")
case "$mode" in
    scene)
        subset="$run_dir/scene_infos.pkl"
        "$python_bin" -m reproduction.subset "$infos" "$dataset/v1.0-$split/scene.json" "$subset" | tee "$run_dir/subset.log"
        options+=("data.test.ann_file=$subset")
        evaluation=()
        ;;
    validation)
        "$python_bin" -m reproduction.audit_data "$dataset" "v1.0-$split" --out "$run_dir/data_audit.json"
        evaluation=(--eval bbox --metrics-out "$run_dir/metrics.json")
        ;;
    *) exit 2 ;;
esac
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "$python_bin" -u -m torch.distributed.run \
    --standalone --nproc-per-node=1 tools/test.py "$config" "$checkpoint" \
    --launcher pytorch --deterministic --strict-checkpoint --trusted-checkpoint-sha256 "$expected_hash" \
    --resolved-config "$run_dir/resolved_config.py" --out "$run_dir/predictions.pkl" \
    "${evaluation[@]}" --cfg-options "${options[@]}" 2>&1 | tee "$run_dir/eval.log"
