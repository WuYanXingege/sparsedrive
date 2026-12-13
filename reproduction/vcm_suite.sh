#!/bin/bash
set -eu
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
root=/home/ee615/vcm_pnp_v1
for arm in A0 I0 J0 A1 I1 J1; do
    echo "$arm $(date -Iseconds)"
    .venv/bin/python -u -m reproduction.vcm_train "$arm" >> "$root/$arm.log" 2>&1
done
