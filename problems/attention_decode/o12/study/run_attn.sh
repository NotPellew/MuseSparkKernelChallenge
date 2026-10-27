#!/usr/bin/env bash
# o12 attention_decode margin study on the shapes the board routes to C1 (one dev/gpurun job per shape)
set -u
cd "$(dirname "$0")/../.."
export CUDA_HOME=/usr/local/cuda-13.4 PATH=/usr/local/cuda-13.4/bin:$PATH
PY=/home/yannic/Documents/Repos/MuseSparkKernelChallenge/.venv-judge/bin/python
F=$1; TAG=$2
run() { ../../dev/gpurun $PY o12/attn_margin.py $F "$2" $3 $4 > o12/study/${TAG}_$1.log 2>&1; echo "$TAG $1 exit $? $(date -u +%T)"; grep "^\[margin\]" o12/study/${TAG}_$1.log; }
run t4c3k "batch 4, ctx 3000, heads tp8, layer full" 1000 91000
run t2c9k_kv64 "batch 2, ctx 9000, heads tp8, layer full, kv_scale 0.015625" 1000 92000
run n4c300 "batch 4, ctx 300, heads tp8, layer full" 1000 93000
run n32c2k "batch 32, ctx 2000, heads tp8, layer full, page 1" 400 94000
run t4c80k_ms "batch 4, ctx 80000, heads tp8, layer full, spread mixed, dist soft" 200 95000
run t4c80k_mc "batch 4, ctx 80000, heads tp8, layer full, spread mixed, dist coherent, page 1" 200 96000
run n16c30k_p64 "batch 16, ctx 30000, heads tp8, layer full, page 64, spread agentic, dist soft, kv_scale 0.015625" 150 97000
run n8c80k_coh "batch 8, ctx 80000, heads tp8, layer full, page 1, spread agentic, dist coherent" 100 98000
run s16f "batch 16, ctx 80000, heads tp8, layer full, page 1, spread agentic, dist coherent" 80 99000
run s32f "batch 32, ctx 80000, heads tp8, layer full, page 1, spread agentic, dist coherent" 50 99500
echo "ATTN STUDY $TAG DONE $(date -u +%T)"
