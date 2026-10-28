#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export MAX_JOBS=4
lane=problems/attention_decode/sliding
failed=0
for candidate in last fin4; do
  python3 "$lane/ab.py" run "$lane/cand_${candidate}.py" --sliding-only --blocks 5 --reps 24 --outdir "$lane/results/ab_${candidate}" || failed=1
done
# Mechanism isolation: does grouping four passes help with the same finalizer?
python3 "$lane/ab.py" run "$lane/cand_fin4.py" --base-file "$lane/cand_last.py" --sliding-only --blocks 5 --reps 24 --outdir "$lane/results/fin4_vs_last" || failed=1
exit "$failed"
