#!/usr/bin/env bash
# One sanitizer, one kernel filter, on the forced-route wrapper.
# Racecheck skips the cuBLASLt prepare check (it aborts the tool before WV9).
# usage: bash problems/decode_layer/o14/h200_san_filt.sh racecheck mkw
#        bash problems/decode_layer/o14/h200_san_filt.sh racecheck wv9
#        bash problems/decode_layer/o14/h200_san_filt.sh memcheck 'mkw|wv9'
set -u
cd "$(dirname "$0")/../../.."
TOOL=${1:?tool}
FILT=${2:?kernel regex}
export O11_CAND=${O11_CAND:-problems/decode_layer/cand_o11a_cz_frozen.py}
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export PATH="$CUDA_HOME/bin:$PATH"
if [[ "$TOOL" == racecheck ]]; then
  export O11_SAN_SKIP_LT=1
fi
SAN=${SAN:-$CUDA_HOME/bin/compute-sanitizer}
PY=${PY:-python3}
F=problems/decode_layer/o14/h200_san_a.py
echo "== $TOOL filter=$FILT skip_lt=${O11_SAN_SKIP_LT:-0} $(date -u +%T)"
if [[ "$TOOL" == racecheck ]]; then
  "$SAN" --tool racecheck --racecheck-report hazard --racecheck-memcpy-async no \
    --kernel-name "regex=$FILT" "$PY" "$F"
else
  "$SAN" --tool "$TOOL" --kernel-name "regex=$FILT" "$PY" "$F"
fi
e=$?
echo "$TOOL exit $e"
exit $e
