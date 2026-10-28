#!/usr/bin/env bash
# Correctness gate, changing-input soak, empty-chunk regression, and MoE sanitizers.
set -uo pipefail
C=${1:?candidate path required}
TAG=${2:-$(basename "$C" .py)}
ROOT=$(cd "$(dirname "$0")/../../.." && pwd)
cd "$ROOT"
R=problems/decode_layer/rebase
OUT=problems/decode_layer/moegap/results/$TAG
mkdir -p "$OUT"
run() {
  local name=$1; shift
  echo "GATESTEP $name $(date -u +%FT%TZ)"
  "$@" > "$OUT/$name.log" 2>&1
  local rc=$?
  grep -E "GATE|SOAK|guards|ALL OK|FAIL|BAD|ERROR SUMMARY|error detected|SAN DRIVER DONE" "$OUT/$name.log" | tail -20 || true
  if (( rc != 0 )); then
    tail -60 "$OUT/$name.log"
    exit "$rc"
  fi
}
run gate python3 $R/gate_vj.py "$C"
run soak env SOAK_REPS=300 python3 $R/soak_vj.py "$C"
run change python3 $R/lab/soak_change.py "$C" 150
run empty python3 $R/lab/moe_empty_chunk.py "$C"
for tool in synccheck memcheck; do
  run "san_$tool" compute-sanitizer --tool "$tool" --print-limit 10 --kernel-name regex=moe_fused \
    python3 $R/san_vj.py "$C" moe 1,4,8,16,32,64,256
done
echo "MOEGAP GATE ALL OK $C"
