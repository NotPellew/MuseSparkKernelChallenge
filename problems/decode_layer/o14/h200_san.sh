#!/usr/bin/env bash
# Real-sm_90a sanitizers for the frozen o11a routes. cwd = repo root (remote_dev queue/run).
# Racecheck first. Kernel filter: mkw, the cold moe_gemm, and wv9. Other kernels stay fast.
# All three tools run. The script exits non-zero if any tool does.
# usage: bash problems/decode_layer/o14/h200_san.sh [cand.py]
set -u
cd "$(dirname "$0")/../../.."
export O11_SKIP_LAB=1
export O11_CAND=${1:-problems/decode_layer/cand_o11a_cz_frozen.py}
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export PATH="$CUDA_HOME/bin:$PATH"
SAN=${SAN:-$CUDA_HOME/bin/compute-sanitizer}
PY=${PY:-python3}
F=problems/decode_layer/o14/h200_routes.py
VERDICT=problems/decode_layer/o14/gate/h200_san_frozen.txt
FILT=(--kernel-name 'regex=mkw|moe_gemm|wv9')
rc=0
mkdir -p "$(dirname "$VERDICT")"
{
  echo "cand $O11_CAND"
  echo "started $(date -u +%FT%TZ)"
} > "$VERDICT"
run() {
  local name="$1"
  shift
  echo "== $name $(date -u +%T)"
  "$SAN" "$@" "${FILT[@]}" "$PY" "$F"
  local e=$?
  echo "$name exit $e"
  echo "$name exit $e" >> "$VERDICT"
  if [[ $e -ne 0 ]]; then rc=$e; fi
}
run racecheck --tool racecheck --racecheck-report hazard
run memcheck --tool memcheck
run synccheck --tool synccheck
echo "script exit $rc" | tee -a "$VERDICT"
exit $rc
