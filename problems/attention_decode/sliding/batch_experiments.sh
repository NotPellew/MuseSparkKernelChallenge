#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export MAX_JOBS=4
lane=problems/attention_decode/sliding
python3 "$lane/screen.py" || echo SCREEN_FAILURE_SEE_LOG
failed=0
# Every proposed fix gets the team block verdict, including screened losses.
for candidate in ring4 ring6 ready; do
  python3 "$lane/ab.py" run "$lane/cand_${candidate}.py" --sliding-only --blocks 5 --reps 24 --outdir "$lane/results/ab_${candidate}" || { echo "AB_FAILED $candidate"; failed=1; }
done
exit "$failed"
