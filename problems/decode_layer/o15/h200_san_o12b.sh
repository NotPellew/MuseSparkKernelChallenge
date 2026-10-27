#!/usr/bin/env bash
# Exclusive-lane memcheck or synccheck of one o12b route. No racecheck.
# cwd ends up at the repo root. One tool, one route, one process.
# usage: bash problems/decode_layer/o15/h200_san_o12b.sh memcheck|synccheck wsk|t32s|t256s
set -u
cd "$(dirname "$0")/../../.."
TOOL=${1:?tool memcheck or synccheck}
ROUTE=${2:?route wsk, t32s, or t256s}
export O12B_ROUTE=$ROUTE
export O12B_CAND=${O12B_CAND:-problems/decode_layer/cand_o12b_frozen.py}
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export PATH="$CUDA_HOME/bin:$PATH"
SAN=${SAN:-$CUDA_HOME/bin/compute-sanitizer}
PY=${PY:-python3}
case "$ROUTE" in
  wsk) FILT=(--kernel-name 'regex=wsk') ;;
  t32s) FILT=(--kernel-name 'regex=sl_') ;;
  t256s) FILT=(--kernel-name 'regex=wv9') ;;
  *) echo "route must be wsk, t32s, or t256s" >&2; exit 2 ;;
esac
case "$TOOL" in
  memcheck) ARGS=(--tool memcheck) ;;
  synccheck) ARGS=(--tool synccheck) ;;
  *) echo "tool must be memcheck or synccheck; racecheck is skipped" >&2; exit 2 ;;
esac
exec "$SAN" "${ARGS[@]}" "${FILT[@]}" "$PY" problems/decode_layer/o15/h200_san_o12b.py
