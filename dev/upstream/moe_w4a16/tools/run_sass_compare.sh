#!/usr/bin/env bash
# SASS identity of the cleaned kernels vs the board file's (CPU only: nvcc + cuobjdump, no GPU needed), sm_90 like the judge.
#   OKC_NOLOCK=1 dev/gpurun tools/run_sass_compare.sh [outdir]       -> outdir/sass_loadinline.txt, sass_nvcc.txt, dfl_sass_check.txt, res_usage_sm90.txt, regs_vs_judge.txt
set -uo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
OUT=$(mkdir -p "${1:-$HERE/evidence}" && cd "${1:-$HERE/evidence}" && pwd)     # absolute: we cd below
cd "$HERE"
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-13.4}
PY=${PY:-$HERE/../../../.venv-judge/bin/python}
B=${BOARD_SRC:-/tmp/moe_board_src}
mkdir -p "$OUT"
$PY -I tools/extract_board_sources.py "$B" > "$OUT/board_extract.txt"
rc=0
for mode in loadinline nvcc; do
  { echo "# sass_compare ($mode)  $(date -u +%FT%TZ)  $($CUDA_HOME/bin/nvcc --version | tail -1)"
    echo "# board: $(md5sum $HERE/../../../problems/moe_w4a16/cand_r18_fb.py | cut -c1-32)  cand_r18_fb.py -> $B/board_full.cu ($(md5sum $B/board_full.cu | cut -c1-32))"
    echo "# clean: $(cat csrc/moe_w4a16.cuh csrc/moe_w4a16_ext.cu | md5sum | cut -c1-32)  csrc/moe_w4a16.cuh + moe_w4a16_ext.cu"
    $PY -I tools/sass_compare.py $([ $mode = nvcc ] && echo --nvcc) --board "$B/board_full.cu" --clean csrc/moe_w4a16_ext.cu \
        --clean-include csrc --pairs tools/pairs_moe.txt --workdir "/tmp/moe_sass_$mode" --showdiff 3; } > "$OUT/sass_$mode.txt" 2>&1 || rc=1
  grep -E "IDENTICAL|DIFFERENT|MISSING" "$OUT/sass_$mode.txt" | cut -c1-90
done
$PY -I tools/dfl_sass_check.py --build > "$OUT/dfl_sass_check.txt" 2>&1 || rc=1
grep -E "^(audited|OVERALL)|^BAD" "$OUT/dfl_sass_check.txt"
$PY -I tools/prebuild.py --arch 9.0 > "$OUT/res_usage_sm90.txt" 2>&1 || rc=1
$PY -I tools/regs_vs_judge.py "$OUT/res_usage_sm90.txt" > "$OUT/regs_vs_judge.txt" 2>&1 || rc=1
tail -1 "$OUT/regs_vs_judge.txt"
exit $rc
