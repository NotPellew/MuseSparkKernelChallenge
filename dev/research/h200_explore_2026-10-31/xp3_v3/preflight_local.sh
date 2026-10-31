#!/usr/bin/env bash
# XP3 v3 local preflight (CPU / compile only, NO GPU executed): pinned v2 helper and reader compile with the judge nvcc 13.0.88 for sm_90a (object / cubin only), the built reader
# passes the SASS gate, the pinned v2 core/analyze suites still pass, then the v3 suites. Run: OKC_NOLOCK=1 dev/gpurun bash <this file>
set -euo pipefail
cd "$(dirname "$0")/../../../.."
X=dev/research/h200_explore_2026-10-31
V2=$X/xp3_v2
V3=$X/xp3_v3
T=${T:-/tmp/xp3v3_preflight}; mkdir -p "$T/shim/bits"
grep -v "__MATHCALL_VEC (rsqrt,," /usr/include/x86_64-linux-gnu/bits/mathcalls.h > "$T/shim/bits/mathcalls.h"
dev/tools/nvcc13 -I"$T/shim" -O3 -std=c++17 -gencode arch=compute_90a,code=sm_90a -c -Xcompiler -fPIC -o "$T/xp3v2_vmm.o" $V2/xp3v2_vmm.cu
nm "$T/xp3v2_vmm.o" | grep -c " T xp3v2_" | grep -q 6
dev/tools/nvcc13 -I"$T/shim" -O3 -std=c++17 -gencode arch=compute_90a,code=sm_90a -cubin -o "$T/xp1.cubin" $X/xp1_alu_headroom/xp1_kernels.cu
/usr/local/cuda-13.4/bin/cuobjdump -sass "$T/xp1.cubin" > "$T/xp1.sass"
.venv-judge/bin/python -B -I -c "
import sys; sys.path.insert(0, '$V2')
import xp3v2_sass, json
g = xp3v2_sass.gate(open('$T/xp1.sass').read()); print(json.dumps(g['rows'])); assert g['pass'], g['errors']"
export CUDA_VISIBLE_DEVICES=
for t in core analyze; do .venv-judge/bin/python -B -I -m unittest discover -s $V2 -p "test_xp3v2_$t.py"; done
for t in nsys deadline containment; do .venv-judge/bin/python -B -I -m unittest discover -s $V3 -p "test_xp3v3_$t.py"; done
echo "XP3V3 PREFLIGHT OK (no GPU used)"
