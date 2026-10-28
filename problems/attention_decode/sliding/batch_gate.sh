#!/usr/bin/env bash
# Runs after experiments, selects only statistically qualified candidates.
set -euo pipefail
cd "$(dirname "$0")/../../.."
export MAX_JOBS=4
lane=problems/attention_decode/sliding
if (($#)); then winner=$1; else winner=$(python3 "$lane/qualify.py" select ring4 ring6 ready last fin4 gatepre dist8 dist8s st4 st6); fi
if [[ -z "$winner" ]]; then echo 'GATE_NO_STATISTICALLY_QUALIFIED_CANDIDATE'; exit 0; fi
file="$lane/cand_${winner}.py"
echo "GATE_SELECTED $winner"
mkdir -p "$lane/results/gate_${winner}"
# Full scored shapes and nearby shape performance: same 5-block A/A protocol.
python3 "$lane/ab.py" run "$file" --nearby --blocks 5 --reps 24 --outdir "$lane/results/full_${winner}"
python3 "$lane/qualify.py" full "$winner"
python3 "$lane/gate.py" "$file" --mode reference > "$lane/results/gate_${winner}/reference.log" 2>&1
python3 "$lane/gate.py" "$file" --mode soak --reps 2000 > "$lane/results/gate_${winner}/soak.log" 2>&1
# Test changed sliding routes separately from the documented upstream flat-q8 barrier report.
compute-sanitizer --tool synccheck --error-exitcode 42 --print-limit 30 python3 "$lane/gate.py" "$file" --mode san > "$lane/results/gate_${winner}/synccheck.log" 2>&1
compute-sanitizer --tool memcheck --error-exitcode 43 --print-limit 30 python3 "$lane/gate.py" "$file" --mode san > "$lane/results/gate_${winner}/memcheck.log" 2>&1
echo "GATE_ALL_STAGES_PASS $winner"
md5sum "$file"
# No okc check here: preserve quota and let the implementation owner review all results first.
