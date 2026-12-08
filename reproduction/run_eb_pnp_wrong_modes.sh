#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

study="${1:?expected a study directory under work_dirs}"
s1="${EB_PNP_S1_ROOT:-../reproduction_assets/trainval06_eb_pnp_s1}"
python_bin="${SPARSEDRIVE_PYTHON:-$PWD/.venv/bin/python}"
export PYTHONPATH="$PWD" MPLCONFIGDIR="$PWD/.build/matplotlib"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

declare -A configs=([b]=b_memory [c]=c_calibrated [d]=d_full)
args=()
for variant in b c d; do
    config="projects/configs/eb_pnp_v1/${configs[$variant]}.py"
    checkpoint="$study/s1_$variant/iter_384.pth"
    digest=$(sha256sum "$checkpoint" | cut -d ' ' -f1)
    label="${variant^^}"
    args+=(--trusted-checkpoint "$checkpoint" "$digest" --condition "$label" "$config" "$checkpoint" none)
    for intervention in wrong_some:2 wrong_probabilities:0 wrong_features:0; do
        args+=(--condition "$label/${intervention/:/-}" "$config" "$checkpoint" "$intervention")
    done
done
"$python_bin" -m reproduction.eb_pnp_mechanisms "${args[@]}" \
    --dataset-root "$s1/nuscenes/" --ann-file "$s1/infos/nuscenes_infos_val.pkl" \
    --version v1.0-trainval --frames-per-scene 4 --reuse-preprocessed-frames --out "$study/wrong-modes-s1"
