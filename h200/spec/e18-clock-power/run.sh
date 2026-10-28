#!/usr/bin/env bash
# E18 driver: sample clocks/power while replaying vjeux's decode-layer graph and our board row.
#
#   bash h200/spec/e18-clock-power/run.sh            # both files, shape index 2 (batch 16 sliding)
#   INDEX=1 JUDGE_S=60 HOT_S=30 bash .../run.sh      # a different shape / longer sampling
#
# One process per file: decode prepare holds >100 GiB, so the two files must never share a process.
# A global budget (BUDGET_S, default 18 min) keeps the job inside the queue timeout; the report at
# the end reads only the JSONs, so a killed run still prints whatever was measured.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.." || exit 1
OUT=${OUT:-h200/results/spec/e18-clock-power}
PY=${PY:-$(command -v python3 || command -v python)}
SELF=h200/spec/e18-clock-power/e18_clock_power.py
INDEX=${INDEX:-2}
DEADLINE=$((SECONDS + ${BUDGET_S:-1080}))
mkdir -p "$OUT"

run_one() {
  local label=$1 file=$2 rem rc
  rem=$((DEADLINE - SECONDS))
  if [[ $rem -lt 240 ]]; then echo "[e18] skip $label: only ${rem}s of budget left"; return 0; fi
  echo "[e18] ======== $label: $file (budget ${rem}s, index $INDEX) ========"
  timeout -k 15 $((rem - 60)) "$PY" "$SELF" --file "$file" --label "$label" --index "$INDEX" \
      --judge-seconds "${JUDGE_S:-40}" --hot-seconds "${HOT_S:-20}" \
      --max-s $((rem - 75)) --out "$OUT" > "$OUT/$label.log" 2>&1
  rc=$?
  grep -vE '^\[(budget|plans|plans_cz|cz)\]' "$OUT/$label.log" | tail -60
  echo "[e18] $label exit=$rc (full log: $OUT/$label.log)"
}

# ours first: if the budget runs out, at least our row (the one we would change) is measured
run_one ours problems/decode_layer/cand_o11a_cz_frozen.py
run_one vjeux h200/vjeux_cmp/vjeux/muse_decode_layer.py

echo
"$PY" "$SELF" --report "$OUT" | tee "$OUT/e18_report.txt"
exit 0
