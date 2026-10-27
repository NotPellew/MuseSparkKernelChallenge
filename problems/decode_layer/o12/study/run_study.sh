#!/usr/bin/env bash
# o12 large-sample routing study: fresh seeds (70000+), one dev/gpurun job per (file, shape) so the GPU lock is released
# between chunks. usage: bash o12/study/run_study.sh <cand.py> <tag>
set -u
cd "$(dirname "$0")/../.."
export CUDA_HOME=/usr/local/cuda-13.4 PATH=/usr/local/cuda-13.4/bin:$PATH
PY=/home/yannic/Documents/Repos/MuseSparkKernelChallenge/.venv-judge/bin/python
F=$1; TAG=$2
run() {  # name, case, nseeds, seed0
  ../../dev/gpurun $PY o12/route_num.py $F "$2" $3 $4 o12/study/${TAG}_$1.npz > o12/study/${TAG}_$1.log 2>&1
  echo "$TAG $1 exit $? $(date -u +%T)"; grep -A12 "^\[done\]" o12/study/${TAG}_$1.log | grep -v "^    seed" | head -3
}
run A_b32c2k_kv64 "batch 32, ctx 2000, layer full, page 1, kv_scale 0.015625" 500 70000
run D_b33c20k_mixed "batch 33, ctx 20000, layer full, spread mixed, page 1" 500 71000
run B_b32c2k "batch 32, ctx 2000, layer full, page 1" 400 72000
run C_b33c2k "batch 33, ctx 2000, layer full, page 1" 300 73000
run E_b32c5k_mixed "batch 32, ctx 5000, layer full, spread mixed, page 1" 200 74000
run F_b16c20k_mixed_soft "batch 16, ctx 20000, layer full, spread mixed, dist soft, page 1" 200 75000
run G_b1c3k "batch 1, ctx 3000, layer full" 300 76000
echo "STUDY $TAG DONE $(date -u +%T)"
