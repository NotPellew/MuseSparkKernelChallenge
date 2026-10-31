#!/usr/bin/env bash
# Compile-only (no GPU): judge nvcc 13.0 via dev/tools/nvcc13 (global compile slot), sm_90a, -O3, then cuobjdump -sass (13.4).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"
SRC="${1:-$HERE/cuda/ledger_kernels.cu}"
OUT="${2:-$HERE/cuda/ledger_kernels}"
SHIM="$(mktemp -d /tmp/esd_shim.XXXXXX)"
mkdir -p "$SHIM/bits"
grep -v "__MATHCALL_VEC (rsqrt,," /usr/include/x86_64-linux-gnu/bits/mathcalls.h > "$SHIM/bits/mathcalls.h"
"$ROOT/dev/tools/nvcc13" -O3 -std=c++20 --expt-relaxed-constexpr -gencode=arch=compute_90a,code=sm_90a -lineinfo \
  -D__CUDA_NO_HALF_OPERATORS__ -D__CUDA_NO_HALF_CONVERSIONS__ -D__CUDA_NO_BFLOAT16_CONVERSIONS__ -D__CUDA_NO_HALF2_OPERATORS__ \
  -I"$SHIM" -Xptxas=-v -cubin "$SRC" -o "$OUT.cubin" 2>&1 | tee "$OUT.ptxas.log"
/usr/local/cuda-13.4/bin/cuobjdump -sass "$OUT.cubin" > "$OUT.sass"
rm -rf "$SHIM"
sha256sum "$SRC" "$OUT.cubin" "$OUT.sass"
