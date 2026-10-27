#!/usr/bin/env bash
# Racecheck only. cuBLASLt's prepare check aborts racecheck with an internal
# hardware-exception before the WV9 gate. Memcheck already ran that check
# without an illegal access. Skipping it lets racecheck reach mkw and WV9.
# usage: bash problems/decode_layer/o14/h200_san_rc.sh [cand.py]
set -u
cd "$(dirname "$0")/../../.."
export O11_CAND=${1:-problems/decode_layer/cand_o11a_cz_frozen.py}
export O11_SAN_SKIP_LT=1
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export PATH="$CUDA_HOME/bin:$PATH"
SAN=${SAN:-$CUDA_HOME/bin/compute-sanitizer}
PY=${PY:-python3}
F=problems/decode_layer/o14/h200_san_a.py
VERDICT=problems/decode_layer/o14/gate/h200_san_rc.txt
FILT=(--kernel-name 'regex=mkw|moe_gemm|wv9')
mkdir -p "$(dirname "$VERDICT")"
{
  echo "cand $O11_CAND"
  echo "tool racecheck, lt setup skipped"
  echo "started $(date -u +%FT%TZ)"
} > "$VERDICT"
echo "== racecheck $(date -u +%T)"
"$SAN" --tool racecheck --racecheck-report hazard "${FILT[@]}" "$PY" "$F"
e=$?
echo "racecheck exit $e" | tee -a "$VERDICT"
echo "script exit $e" | tee -a "$VERDICT"
exit $e
