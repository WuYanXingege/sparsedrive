#!/bin/bash
set -eu
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
root=/home/ee615/vcm_pnp_v1
for arm in A0 I0 J0 A1 I1 J1; do
    test -f "$root/$arm/complete.json"
done
for arm in A0 I0 J0 A1 I1 J1 J0cf J1cf; do
    for split in S1 H1; do
        if [[ "$split" == S1 && "$arm" == *cf ]]; then continue; fi
        out="$root/${arm}_$split"
        mkdir -p "$out"
        if [[ ! -f "$out/inference.json" ]]; then
            echo "Infer $arm $split"
            .venv/bin/python -u -m reproduction.vcm_eval "$arm" "$split" infer >> "$out/infer.log" 2>&1
        fi
        if [[ ! -f "$out/metrics.json" ]]; then
            echo "Score $arm $split"
            .venv/bin/python -u -m reproduction.vcm_eval "$arm" "$split" score >> "$out/score.log" 2>&1
        fi
    done
done
