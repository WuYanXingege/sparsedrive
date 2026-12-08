#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

mode="${1:?expected train-s1, eval-s1, infer-s1, score-s1, mechanisms-s0, mechanisms-s1, or strata-s1}"
study="${2:?expected a study directory under work_dirs}"
s1="${EB_PNP_S1_ROOT:-../reproduction_assets/trainval06_eb_pnp_s1}"
python_bin="${SPARSEDRIVE_PYTHON:-$PWD/.venv/bin/python}"
config_dir=projects/configs/eb_pnp_v1
manifest=docs/research/eb_pnp_v1/dataset_manifest.json
export PYTHONPATH="$PWD" MPLCONFIGDIR="$PWD/.build/matplotlib"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
declare -A configs=([a]=a_baseline [b]=b_memory [c]=c_calibrated [d]=d_full [e]=e_attention)
declare -A runs_s0=([a]=a_dev [d]=d_short)

case "$mode" in
    train-s1)
        variant="${3:?expected a model variant a through e}"
        test -s "$s1/infos-audit.json"
        bash reproduction/run_eb_pnp.sh train "$variant" "$study/s1_$variant" --cfg-options \
            "data.train.data_root=$s1/nuscenes/" \
            "data.train.ann_file=$s1/infos/nuscenes_infos_train.pkl" \
            single_gpu_stage2.train_samples=1503 num_iters_per_epoch=1488 \
            runner.max_iters=384 lr_config.warmup_iters=2 checkpoint_config.interval=192 evaluation.interval=384
        ;;
    eval-s1|infer-s1|score-s1)
        variant="${3:?expected a model variant a through e}"
        checkpoint="$study/s1_$variant/iter_384.pth"
        digest=$(sha256sum "$checkpoint" | cut -d ' ' -f1)
        evaluation_args=(--work-dir "$study/s1_eval_$variant")
        if [[ "$mode" == infer-s1 ]]; then
            evaluation_args=(--work-dir "$study/s1_inference_$variant" --inference-only)
        elif [[ "$mode" == score-s1 ]]; then
            evaluation_args+=(--predictions "$study/s1_inference_$variant/predictions.pkl")
        fi
        "$python_bin" scripts/eval_nuscenes_keyframe_subset.py "$config_dir/${configs[$variant]}.py" "$checkpoint" \
            --manifest "$manifest" --stage S1 --dataset-root "$s1/nuscenes" \
            --val-infos "$s1/infos/nuscenes_infos_val.pkl" \
            --strict-checkpoint --trusted-checkpoint-sha256 "$digest" "${evaluation_args[@]}"
        ;;
    mechanisms-s0|mechanisms-s1|strata-s1)
        args=()
        add_condition() {
            args+=(--condition "$1" "$config_dir/${configs[$2]}.py" "$checkpoint" "$3")
        }
        add_checkpoint() {
            local digest
            digest=$(sha256sum "$checkpoint" | cut -d ' ' -f1)
            args+=(--trusted-checkpoint "$checkpoint" "$digest")
        }
        if [[ "$mode" == mechanisms-s0 ]]; then
            for variant in a d; do
                checkpoint="$study/${runs_s0[$variant]}/iter_96.pth"
                add_checkpoint
                label="${variant^^}"
                add_condition "$label" "$variant" none
                args+=(--official-epa-condition "$label")
                for shift in 0.25 0.5 1 2; do
                    add_condition "$label/native${shift}m" "$variant" "native:$shift"
                done
                args+=(--official-epa-condition "$label/native2m")
            done
            for intervention in conflict:6 missing:0 identity:0 mode_permutation:0 wrong_some:2 wrong_probabilities:0 wrong_features:0; do
                add_condition "D/${intervention/:/-}" d "$intervention"
            done
            args+=(--frames-per-scene 41)
        elif [[ "$mode" == mechanisms-s1 ]]; then
            for variant in a b c d e; do
                checkpoint="$study/s1_$variant/iter_384.pth"
                add_checkpoint
                label="${variant^^}"
                add_condition "$label" "$variant" none
                add_condition "$label/native_identity" "$variant" native_identity:0
                if [[ "$variant" != a ]]; then
                    add_condition "$label/conflict-6" "$variant" conflict:6
                    add_condition "$label/identity-0" "$variant" identity:0
                fi
                if [[ "$variant" == c || "$variant" == d ]]; then
                    add_condition "$label/missing-0" "$variant" missing:0
                fi
                if [[ "$variant" == d ]]; then
                    add_condition "$label/mode_permutation-0" d mode_permutation:0
                    for alignment in fixed_index geometry; do
                        add_condition "$label/$alignment" d none
                        add_condition "$label/$alignment/mode_permutation-0" d mode_permutation:0
                        args+=(--mode-alignment "$label/$alignment" "$alignment")
                        args+=(--mode-alignment "$label/$alignment/mode_permutation-0" "$alignment")
                    done
                fi
            done
            args+=(--dataset-root "$s1/nuscenes/" --ann-file "$s1/infos/nuscenes_infos_val.pkl" \
                --version v1.0-trainval --frames-per-scene 8 --strata --reuse-preprocessed-frames)
        else
            for variant in a d; do
                checkpoint="$study/s1_$variant/iter_384.pth"
                add_checkpoint
                add_condition "${variant^^}" "$variant" none
            done
            args+=(--dataset-root "$s1/nuscenes/" --ann-file "$s1/infos/nuscenes_infos_val.pkl" \
                --version v1.0-trainval --frames-per-scene 100 --strata)
        fi
        "$python_bin" -m reproduction.eb_pnp_mechanisms "${args[@]}" --out "$study/$mode"
        ;;
    *) exit 2 ;;
esac
