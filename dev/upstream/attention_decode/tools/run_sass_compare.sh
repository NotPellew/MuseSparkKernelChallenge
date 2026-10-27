#!/usr/bin/env bash
# SASS identity of the cleaned kernels vs the board file's, per family (CPU only: nvcc + cuobjdump, no GPU needed).
#   OKC_NOLOCK=1 dev/gpurun tools/run_sass_compare.sh [outdir]      -> outdir/sass_<family>.txt (default: evidence/)
#   NVCC_MODE=1 ...                                                 -> plain `nvcc -arch=sm_90a -cubin` builds, outdir/sass_nvcc_<family>.txt
#   ONLY="wv9 c1" ...                                               -> a subset of the families
set -uo pipefail
cd "$(dirname "$0")/.."
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-13.4}
PY=${PY:-../../../.venv-judge/bin/python}
OUT=${1:-evidence}
B=${BOARD_SRC:-/tmp/muse_attn_board_src}
mkdir -p "$OUT"
$PY tools/extract_board_sources.py "$B" > /dev/null
rc=0
run() {  # family board-sources... -- clean-sources... pairs
  fam=$1; shift
  local board=() clean=()
  while [ "$1" != "--" ]; do board+=("$B/$1"); shift; done; shift
  while [ "$#" -gt 1 ]; do clean+=("csrc/$1"); shift; done
  pairs=$1
  { echo "# sass_compare $fam  $(date -u +%FT%TZ)  (nvcc $($CUDA_HOME/bin/nvcc --version | tail -1), ${NVCC_MODE:+plain nvcc -arch=sm_90a -cubin}${NVCC_MODE:-load_inline, -O3 -gencode=arch=compute_90a,code=sm_90a})"
    $PY tools/sass_compare.py --board "${board[@]}" --clean "${clean[@]}" --clean-include csrc --pairs "$pairs" \
        --workdir "/tmp/muse_attn_sass_$fam" --showdiff 3 ${NVCC_MODE:+--nvcc}; } > "$OUT/sass_${NVCC_MODE:+nvcc_}$fam.txt" 2>&1 || rc=1
  grep -E "IDENTICAL|DIFFERENT|MISSING" "$OUT/sass_${NVCC_MODE:+nvcc_}$fam.txt"
}
want() { [ -z "${ONLY:-}" ] || [[ " $ONLY " == *" $1 "* ]]; }
want wv9 && run wv9  _WV9_CU.txt _MT_CU.txt -- wv9.cu tools/pairs_wv9.txt
want c1 && run c1   _C1_CU.txt -- c1_decode.cu tools/pairs_c1.txt
want sl && run sl   _SL_CU.txt -- sl_sliding.cu tools/pairs_sl.txt
want wv && run wv   _WV_CU.txt -- wv_verify_b1.cu tools/pairs_wv_verify_b1.txt
exit $rc
