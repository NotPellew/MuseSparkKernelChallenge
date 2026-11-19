#!/bin/bash
set -euo pipefail
packet=$(realpath "$(dirname "$0")/..")
scratch=${DEV_JOB_SCRATCH:?}
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export GLOO_SOCKET_IFNAME=lo PYTHONDONTWRITEBYTECODE=1
"$PWD/.venv-judge/bin/python" -B "$packet/tests/rows_integration.py" --world "${2:-8}" "$scratch/b" "${1:-$scratch/${V2I_STAGE_DIR:?}/tree_v2g}"
