#!/usr/bin/env bash
# XP3 local preflight (CPU / compile only, NO GPU): xp3_vmm.cu compiles with the judge nvcc 13.0.88 (object only: the local wheel has no cudart_static to link),
# the pinned XP1 reader passes the SASS gate, CPU unit tests. OKC_NOLOCK=1 dev/gpurun bash <this file>
set -euo pipefail
cd "$(dirname "$0")/../../../.."
X=dev/research/h200_explore_2026-10-31/xp3_compression
T=${T:-/tmp/xp3_preflight}; mkdir -p "$T/shim/bits"
grep -v "__MATHCALL_VEC (rsqrt,," /usr/include/x86_64-linux-gnu/bits/mathcalls.h > "$T/shim/bits/mathcalls.h"
dev/tools/nvcc13 -I"$T/shim" -O3 -std=c++17 -gencode arch=compute_90a,code=sm_90a -c -Xcompiler -fPIC -o "$T/xp3_vmm.o" $X/xp3_vmm.cu
nm "$T/xp3_vmm.o" | grep -c " T xp3_" | grep -q 5
dev/tools/nvcc13 -I"$T/shim" -O3 -std=c++17 -gencode arch=compute_90a,code=sm_90a -cubin -o "$T/xp1.cubin" dev/research/h200_explore_2026-10-31/xp1_alu_headroom/xp1_kernels.cu
/usr/local/cuda-13.4/bin/cuobjdump -sass "$T/xp1.cubin" > "$T/xp1.sass"
.venv-judge/bin/python -I dev/research/h200_explore_2026-10-31/xp1_alu_headroom/xp1_run.py --mode gate-only --so none --sass "$T/xp1.sass"
.venv-judge/bin/python -I -m unittest discover -s $X -p 'test_xp3_*.py' -v
echo "XP3 PREFLIGHT OK (no GPU used)"
