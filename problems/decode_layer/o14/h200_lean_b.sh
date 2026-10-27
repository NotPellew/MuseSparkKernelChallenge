#!/usr/bin/env bash
# (b) Exclusive-lane memcheck of the lean board path. cwd = repo root.
# No kernel filter: the fault, if real, is in c1 / lsk / sl / the board MoE.
# Caching allocator stays on (warm captures a graph). One short T1, no mkw, no WV9, no cz.
# usage: bash problems/decode_layer/o14/h200_lean_b.sh [cand.py]
set -u
cd "$(dirname "$0")/../../.."
export O11_CAND=${1:-problems/decode_layer/cand_o11a_cz_frozen.py}
# Leave the caching allocator on. Warm captures a CUDA graph, and a raw
# cudaMalloc during capture is illegal. Short T1 is what keeps this under 140 GiB.
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export PATH="$CUDA_HOME/bin:$PATH"
SAN=${SAN:-$CUDA_HOME/bin/compute-sanitizer}
PY=${PY:-python3}
F=problems/decode_layer/o14/h200_lean_b.py
VERDICT=problems/decode_layer/o14/gate/h200_lean_mem.txt
mkdir -p "$(dirname "$VERDICT")"
{
  echo "cand $O11_CAND"
  echo "tool memcheck only"
  echo "started $(date -u +%FT%TZ)"
} > "$VERDICT"
echo "== memcheck $(date -u +%T)"
"$SAN" --tool memcheck "$PY" "$F"
e=$?
echo "memcheck exit $e" | tee -a "$VERDICT"
echo "script exit $e" | tee -a "$VERDICT"
exit $e
