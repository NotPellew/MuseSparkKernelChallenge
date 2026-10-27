#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/../.."
export CUDA_HOME=/usr/local/cuda-13.4 PATH=/usr/local/cuda-13.4/bin:$PATH
PY=/home/yannic/Documents/Repos/MuseSparkKernelChallenge/.venv-judge/bin/python
F=$1; TAG=$2
run() { ../../dev/gpurun $PY o12/attn_margin.py $F "$2" $3 $4 > o12/study/${TAG}_$1.log 2>&1; echo "$TAG $1 exit $? $(date -u +%T)"; grep "^\[margin\]" o12/study/${TAG}_$1.log; }
run tail_b2c9k_kv64 "batch 2, ctx 9000, heads tp8, layer full, kv_scale 0.015625" 20000 200000
run tail_b2c9k "batch 2, ctx 9000, heads tp8, layer full, page 1" 20000 220000
run tail_b2c2k "batch 2, ctx 2000, heads tp8, layer full" 20000 240000
run tail_b3c500 "batch 3, ctx 500, heads tp8, layer full" 10000 260000
echo "ATTN TAIL $TAG DONE $(date -u +%T)"
