#!/usr/bin/env bash
# Next H200 session: FAIL-CLOSED compute-sanitizer synccheck gate for cand_hard3_pf3.py (Sol pf2 review, should-fix 1).
# Run from the repo root on the box:
#   bash problems/attention_decode/finalpush_20261102/synccheck/run_synccheck_pf3.sh
# PASS requires ALL of: the candidate md5 below; the unsanitized warm run completes with ok=True; for each of the 7
# shapes (pf2_sync.py 0..6: flat q_len 8 B16 / B32, flat q_len 1 B16, four per-request controls) the sanitized process
# exits 0, prints "SYNC_DONE <i> ok=True" and "ERROR SUMMARY: 0 errors". Anything else (a report, a failed reference
# check, a crash, a missing / unparsed log) is FAIL, exit 1. classify_synccheck.py then runs on FAIL as triage only.
# Expected for pf3: 0 errors everywhere (the WS flat kernels' role-split CTA barriers are non-aligned barrier.sync 0;
# local reproducer synccheck/role_barrier_repro_v2.cu: hard3 pattern 1472 errors, pf3 helper 0).
set -uo pipefail
CAND=${1:-problems/attention_decode/finalpush_20261102/cand_hard3_pf3.py}
WANT_MD5=${WANT_MD5:-69bc91ed5172cf83d85e0d78cb9bcdca}
OUT=${2:-h200/results/synccheck_pf3_$(date -u +%Y%m%dT%H%M%SZ)}
SAN=${OKC_SAN:-compute-sanitizer}
HERE=problems/attention_decode/finalpush_20261102/synccheck
mkdir -p "$OUT"
export TORCH_EXTENSIONS_DIR=${TORCH_EXTENSIONS_DIR:-$OUT/ext}
fail=0
got=$(md5sum "$CAND" | cut -d' ' -f1)
echo "cand $CAND md5 $got (want $WANT_MD5)" | tee "$OUT/summary.txt"
[ "$got" = "$WANT_MD5" ] || { echo "SYNC_GATE FAIL md5 mismatch" | tee -a "$OUT/summary.txt"; exit 1; }
"$SAN" --version > "$OUT/sanitizer_version.txt" 2>&1 || { echo "SYNC_GATE FAIL no compute-sanitizer" | tee -a "$OUT/summary.txt"; exit 1; }
python3 "$HERE/pf2_sync.py" "$CAND" 3 > "$OUT/warm.log" 2>&1   # build the extension once, outside the sanitizer
grep -q "SYNC_DONE 3 ok=True" "$OUT/warm.log" || { echo "SYNC_GATE FAIL warm run" | tee -a "$OUT/summary.txt"; exit 1; }
for i in 0 1 2 3 4 5 6; do
  "$SAN" --tool synccheck --error-exitcode 99 --kernel-name regex=attn_kernel --print-limit 200 \
    python3 "$HERE/pf2_sync.py" "$CAND" "$i" > "$OUT/sync_$i.log" 2>&1
  rc=$?
  done_ok=$(grep -c "SYNC_DONE $i ok=True" "$OUT/sync_$i.log")
  zero=$(grep -c "ERROR SUMMARY: 0 errors" "$OUT/sync_$i.log")
  verdict=PASS
  if [ "$rc" -ne 0 ] || [ "$done_ok" -ne 1 ] || [ "$zero" -ne 1 ]; then verdict=FAIL; fail=1; fi
  echo "shape $i rc $rc SYNC_DONE_ok $done_ok ERROR_SUMMARY_0 $zero -> $verdict" | tee -a "$OUT/summary.txt"
done
if [ "$fail" -ne 0 ]; then
  cat "$OUT"/sync_*.log > "$OUT/all.log"
  SO=$(ls "$TORCH_EXTENSIONS_DIR"/okc_attn_v298h3pf3*/okc_attn_v298h3pf3*.so 2>/dev/null | head -1)
  [ -n "$SO" ] && python3 "$HERE/classify_synccheck.py" "$OUT/all.log" "$SO" | tee -a "$OUT/summary.txt"
  echo "SYNC_GATE FAIL" | tee -a "$OUT/summary.txt"
  exit 1
fi
echo "SYNC_GATE PASS (7/7 shapes: exit 0, reference ok, 0 synccheck errors)" | tee -a "$OUT/summary.txt"
