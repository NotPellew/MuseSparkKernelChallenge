#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export MAX_JOBS=4
lane=problems/attention_decode/sliding
failed=0
for candidate in dist8 dist8s; do
  python3 "$lane/ab.py" run "$lane/cand_${candidate}.py" --sliding-only --blocks 5 --reps 24 --outdir "$lane/results/ab_${candidate}" || { echo "AB_FAILED $candidate"; failed=1; }
done
exit "$failed"
