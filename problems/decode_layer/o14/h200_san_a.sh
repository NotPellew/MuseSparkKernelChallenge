#!/usr/bin/env bash
# (a) Exclusive-lane sanitizer of mkw256 and WV9 15136. cwd = repo root.
# Kernel filter: mkw, the cold moe_gemm, and wv9. Three tools, short contexts.
# Caching allocator stays on so mkw's self-test graph and the warm-up graph can
# allocate. The 0023 memcheck held ~134 GiB through an 80k-token gate plus cz.
# usage: bash problems/decode_layer/o14/h200_san_a.sh [cand.py]
set -u
cd "$(dirname "$0")/../../.."
export O11_CAND=${1:-problems/decode_layer/cand_o11a_cz_frozen.py}
# Leave the caching allocator on. mkw's self-test and the warm-up capture CUDA
# graphs; PYTORCH_NO_CUDA_MEMORY_CACHING makes those cudaMalloc calls fail and
# the bucket is then dropped. Short contexts (128/512/600) are what keep this
# under 140 GiB. 0023's 135 GiB was the 80k-token gate plus cz.
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export PATH="$CUDA_HOME/bin:$PATH"
SAN=${SAN:-$CUDA_HOME/bin/compute-sanitizer}
PY=${PY:-python3}
F=problems/decode_layer/o14/h200_san_a.py
VERDICT=problems/decode_layer/o14/gate/h200_san_routes.txt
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
  echo "$name exit $e" | tee -a "$VERDICT"
  if [[ $e -ne 0 ]]; then rc=$e; fi
}
run racecheck --tool racecheck --racecheck-report hazard
run memcheck --tool memcheck
run synccheck --tool synccheck
echo "script exit $rc" | tee -a "$VERDICT"
exit $rc
