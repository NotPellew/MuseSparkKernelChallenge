#!/usr/bin/env bash
# compute-sanitizer runs on the package (local card, sm_120): memcheck, synccheck, racecheck, the racecheck positive control
# (x-ring barrier removed) and the tiny-kernel controls.
#   tests/run_sanitizer.sh [memcheck|synccheck|racecheck|control|all] [outdir]       (each run goes through dev/gpurun)
set -uo pipefail
cd "$(dirname "$0")/../../../.."
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-13.4} PATH=/usr/local/cuda-13.4/bin:$PATH
PY=.venv-judge/bin/python
T=dev/upstream/moe_w4a16/tests
OUT=${2:-dev/upstream/moe_w4a16/evidence}
mkdir -p "$OUT"
CS="compute-sanitizer --print-limit 8"
SIZES=${SIZES:-1,4,8,17:hot1,32,33:skewed,64:all8,65,129,257}      # 257 runs the portable pair here (shared memory)
A4SIZES=${A4SIZES:-8,24,33:skewed}
want() { [ "${1:-all}" = all ] || [ "$1" = "$2" ]; }
w=${1:-all}
if want $w memcheck; then
  dev/gpurun $CS --tool memcheck $PY -I $T/sanitizer_driver.py $SIZES > "$OUT/sanitizer_memcheck.log" 2>&1
  dev/gpurun $CS --tool memcheck $PY -I $T/sanitizer_driver.py $A4SIZES --a4 > "$OUT/sanitizer_memcheck-a4.log" 2>&1
fi
if want $w synccheck; then
  dev/gpurun $CS --tool synccheck $PY -I $T/sanitizer_driver.py $SIZES > "$OUT/sanitizer_synccheck.log" 2>&1
  dev/gpurun $CS --tool synccheck $PY -I $T/sanitizer_driver.py $A4SIZES --a4 > "$OUT/sanitizer_synccheck-a4.log" 2>&1
fi
if want $w racecheck; then
  RC="--tool racecheck --kernel-name kns=gemm_kernel --racecheck-num-workers 2"
  dev/gpurun $CS $RC $PY -I $T/sanitizer_driver.py 1,4,8,16,32,33:skewed > "$OUT/sanitizer_racecheck.log" 2>&1
  dev/gpurun $CS $RC $PY -I $T/sanitizer_driver.py $A4SIZES --a4 > "$OUT/sanitizer_racecheck-a4.log" 2>&1
fi
if want $w control; then
  # positive control 1: racecheck on the real kernels with the x-ring barrier removed (CTA 3 only: unfiltered the report is huge)
  RC="--tool racecheck --kernel-name kns=gemm_kernel --racecheck-filter-cluster-id 3 --racecheck-num-workers 2"
  dev/gpurun $CS $RC $PY -I $T/sanitizer_driver.py 16 > "$OUT/sanitizer_racecheck-control-baseline.log" 2>&1
  MUSE_MOE_NVCC_FLAGS=-DMOE_TEST_NO_XRING_BARRIER dev/gpurun $CS $RC $PY -I $T/sanitizer_driver.py 16 > "$OUT/sanitizer_racecheck-control-noxbar.log" 2>&1
  # positive control 2: the tiny kernels
  OKC_NOLOCK=1 dev/gpurun nvcc -arch=sm_120 -o /tmp/san_control $T/san_control.cu
  for k in sync mem race; do
    tool=$([ $k = sync ] && echo synccheck || ([ $k = mem ] && echo memcheck || echo racecheck))
    dev/gpurun compute-sanitizer --tool $tool /tmp/san_control $k > "$OUT/sanitizer_control-$k.log" 2>&1
  done
fi
for f in "$OUT"/sanitizer_*.log; do echo "$(basename $f): $(grep -E 'ERROR SUMMARY|RACECHECK SUMMARY|SYNCCHECK SUMMARY|hazard' $f | tail -1)"; done
