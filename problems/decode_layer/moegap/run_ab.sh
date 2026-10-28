#!/usr/bin/env bash
# Paired decode A/B: chosen base versus one moegap candidate, six blocks plus six A/A blocks.
set -uo pipefail
C=${1:?candidate path required}
TAG=${2:-$(basename "$C" .py)}
BASE=${3:-cand_vj_np2c.py}
AACOPY=${4:-v_aa_np2c.py}
ROOT=$(cd "$(dirname "$0")/../../.." && pwd)
cd "$ROOT"
R=problems/decode_layer/rebase
M=problems/decode_layer/moegap
A=$R/$BASE
if [[ "$AACOPY" == */* ]]; then AA=$AACOPY; else AA=$R/lab/$AACOPY; fi
OUT=$M/results/$TAG
mkdir -p "$OUT/aa" "$OUT/ab"
for i in 1 2 3 4 5 6; do
  if (( i % 2 )); then ord=AB; else ord=BA; fi
  echo "AA block $i $ord $(date -u +%FT%TZ)"
  python3 $R/lab/ab_block.py "$A" "$AA" "$OUT/aa/block_$i.json" "$ord" 40 > "$OUT/aa/block_$i.log" 2>&1 || {
    tail -40 "$OUT/aa/block_$i.log"; exit 1;
  }
  grep -E "BAD|BLOCK DONE" "$OUT/aa/block_$i.log" | tail -2
  echo "AB block $i $ord $(date -u +%FT%TZ)"
  python3 $R/lab/ab_block.py "$A" "$C" "$OUT/ab/block_$i.json" "$ord" 40 > "$OUT/ab/block_$i.log" 2>&1 || {
    tail -40 "$OUT/ab/block_$i.log"; exit 1;
  }
  grep -E "BAD|BLOCK DONE" "$OUT/ab/block_$i.log" | tail -2
done
python3 $R/lab/merge_ab.py "$OUT/ab" "$OUT/aa" > "$OUT/abstat.json"
python3 dev/tools/abstat.py "$OUT/abstat.json" | tee "$OUT/verdict.txt"
