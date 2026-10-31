#!/usr/bin/env bash
# XP1 local preflight (CPU / compile only, NO GPU): judge nvcc 13.0.88 builds sm_90a, cuobjdump SASS, the SASS gate, CPU unit tests.
#   OKC_NOLOCK=1 dev/gpurun bash dev/research/h200_explore_2026-10-31/xp1_alu_headroom/preflight_local.sh
set -euo pipefail
cd "$(dirname "$0")/../../../.."
X=dev/research/h200_explore_2026-10-31/xp1_alu_headroom
T=${T:-/tmp/xp1_preflight}; mkdir -p "$T/shim/bits"
grep -v "__MATHCALL_VEC (rsqrt,," /usr/include/x86_64-linux-gnu/bits/mathcalls.h > "$T/shim/bits/mathcalls.h"   # glibc>=2.41 vs CUDA 13.0
dev/tools/nvcc13 -I"$T/shim" -O3 -std=c++17 -gencode arch=compute_90a,code=sm_90a -cubin -o "$T/xp1.cubin" $X/xp1_kernels.cu -Xptxas -v 2> "$T/ptxas.txt"
/usr/local/cuda-13.4/bin/cuobjdump -sass "$T/xp1.cubin" > "$T/xp1.sass"
.venv-judge/bin/python -I $X/xp1_run.py --mode gate-only --so none --sass "$T/xp1.sass"
.venv-judge/bin/python -I -m unittest discover -s $X -p 'test_xp1_*.py' -v
echo "XP1 PREFLIGHT OK (no GPU used)"
