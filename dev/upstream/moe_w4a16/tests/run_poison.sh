#!/usr/bin/env bash
# DFL slow-producer poison test, the two positive modes and the two negative controls (each mode is its own build of csrc/ with a test macro).
#   dev/upstream/moe_w4a16/tests/run_poison.sh [outdir]       -> outdir/poison_<mode>.log (default: evidence/)
set -uo pipefail
cd "$(dirname "$0")/../../../.."          # repo root
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-13.4}
PY=.venv-judge/bin/python
T=dev/upstream/moe_w4a16/tests
OUT=${1:-dev/upstream/moe_w4a16/evidence}
mkdir -p "$OUT"
rc=0
for mode in slow slowstores nopoll nobar; do
  dev/gpurun $PY -I $T/test_dfl_poison.py --mode $mode --reps ${REPS:-5} --forced-a4 > "$OUT/poison_$mode.log" 2>&1 || rc=1
  echo "$mode: $(grep -E '^(POISON_TOTAL|RESULT)' "$OUT/poison_$mode.log" | tr '\n' ' ')"
done
exit $rc
