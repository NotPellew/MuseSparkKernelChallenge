#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export MAX_JOBS=4
lane=problems/attention_decode/sliding
python3 "$lane/ab.py" run "$lane/cand_gatepre.py" --sliding-only --blocks 5 --reps 24 --outdir "$lane/results/ab_gatepre"
