#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export MAX_JOBS=4
lane=problems/attention_decode/sliding
name=$1
parent=$2
failed=0
python3 "$lane/ab.py" run "$lane/cand_${name}.py" --sliding-only --blocks 5 --reps 24 --outdir "$lane/results/ab_${name}" || failed=1
python3 "$lane/ab.py" run "$lane/cand_${name}.py" --base-file "$lane/cand_${parent}.py" --sliding-only --blocks 5 --reps 24 --outdir "$lane/results/${name}_vs_${parent}" || failed=1
exit "$failed"
