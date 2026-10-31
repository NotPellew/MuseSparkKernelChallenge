#!/usr/bin/env bash
# XP2 local preflight (CPU / compile only, NO GPU): builds sm_90a for both MINB values (judge-toolchain nvcc13 and the system nvcc), cuobjdump SASS,
# the SASS gate on both, ptxas resource tables, CPU unit tests + reference selftest.
#   OKC_NOLOCK=1 dev/gpurun bash dev/research/h200_explore_2026-10-31/xp2_softmax_pair/preflight_local.sh
set -euo pipefail
cd "$(dirname "$0")/../../../.."
X=dev/research/h200_explore_2026-10-31/xp2_softmax_pair
T=${T:-/tmp/opencode/xp2_preflight}; mkdir -p "$T/shim/bits"
grep -v "__MATHCALL_VEC (rsqrt,," /usr/include/x86_64-linux-gnu/bits/mathcalls.h > "$T/shim/bits/mathcalls.h"   # glibc>=2.41 vs CUDA 13.0
for M in 2 1; do
  dev/tools/nvcc13 -I"$T/shim" -O3 -std=c++17 -gencode arch=compute_90a,code=sm_90a -DXP2_MINB=$M -cubin -o "$T/xp2_m$M.cubin" $X/xp2_kernels.cu -Xptxas -v 2> "$T/ptxas_m$M.txt"
  /usr/local/cuda-13.4/bin/cuobjdump -sass "$T/xp2_m$M.cubin" > "$T/xp2_m$M.sass"
  .venv-judge/bin/python -I $X/xp2_run.py --mode gate-only --sass "$T/xp2_m$M.sass" > "$T/gate_m$M.json"
  echo "MINB=$M SASS gate: $(python3 -c "import json;d=json.load(open('$T/gate_m$M.json'));print('pass',d['pass'],{k:v['isolated'] for k,v in d['configs'].items()})")"
done
.venv-judge/bin/python -I -m unittest discover -s $X -p 'test_xp2_*.py' -v
echo "XP2 PREFLIGHT OK (no GPU used)"
