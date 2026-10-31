#!/usr/bin/env bash
# XP1 v2 local preflight (CPU/compile only, NO GPU): judge nvcc 13.0.88 builds the pinned v1 kernels to a cubin, the v1 SASS gate AND the v2 normalized
# twin-body gate run on that real SASS, then the CPU tests. OKC_NOLOCK=1 dev/gpurun bash <this file>
set -euo pipefail
cd "$(dirname "$0")/../../.."
cd ..
X=dev/research/h200_explore_2026-10-31
T=${T:-/tmp/xp1v2_preflight}; mkdir -p "$T/shim/bits"
grep -v "__MATHCALL_VEC (rsqrt,," /usr/include/x86_64-linux-gnu/bits/mathcalls.h > "$T/shim/bits/mathcalls.h"
dev/tools/nvcc13 -I"$T/shim" -O3 -std=c++17 -gencode arch=compute_90a,code=sm_90a -cubin -o "$T/xp1.cubin" $X/xp1_alu_headroom/xp1_kernels.cu
/usr/local/cuda-13.4/bin/cuobjdump -sass "$T/xp1.cubin" > "$T/xp1.sass"
.venv-judge/bin/python -I $X/xp1_alu_headroom/xp1_run.py --mode gate-only --so none --sass "$T/xp1.sass"
.venv-judge/bin/python -I -c "
import sys; sys.path.insert(0,'$X/xp1_v2')
import xp1v2_common as c
t=open('$T/xp1.sass').read()
e=c.twin_body_errors(t); print('v2 twin instruction-body errors on the real cubin:', e); sys.exit(1 if e else 0)"
.venv-judge/bin/python -I -m unittest discover -s $X/xp1_v2 -p 'test_xp1v2_cpu.py' -v
echo "XP1V2 PREFLIGHT OK (no GPU used)"
