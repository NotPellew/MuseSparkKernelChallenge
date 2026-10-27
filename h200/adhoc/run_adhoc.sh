#!/usr/bin/env bash
# 2026-10-27 rental follow-ups, run INSIDE the judge image after go.sh finished (see NOTES.md 09:3x UTC):
#  A) decode board file prepare under faulthandler, COLD caches (judge-like): where did warm T1's 220 s go?
#  B) racecheck + memcheck on the REAL sm_90a ckw path via the standalone driver (no fx prepare in the way)
#  C) localize the fx crash under racecheck: CUDA_LAUNCH_BLOCKING=1, same command as the failed experiment
set -uo pipefail
REPO=/home/okc/MuseSparkKernelChallenge; cd "$REPO"
OUT=$REPO/h200/results/adhoc_1027; mkdir -p "$OUT"
CS=$(command -v compute-sanitizer || ls /usr/local/cuda*/bin/compute-sanitizer 2>/dev/null | head -1)
PRE=h200/candidates/prefill_layer/round10/10_cand_r10_f4.py
DEC=h200/candidates/decode_layer/round12/cand_o10h_cz_frozen.py
echo "[adhoc] A decode prepare trace (cold caches) $(date -u +%T)"
mkdir -p /tmp/cold/tr /tmp/cold/te /tmp/cold/tmp
TRITON_CACHE_DIR=/tmp/cold/tr TORCH_EXTENSIONS_DIR=/tmp/cold/te TMPDIR=/tmp/cold/tmp timeout 600 \
  python3 -u h200/adhoc/prep_trace.py "$DEC" decode > "$OUT/A_decode_prep_trace.log" 2>&1
grep -E "^\[trace\]|\[budget\] warm" "$OUT/A_decode_prep_trace.log" | head -20
echo "[adhoc] B ckw racecheck + memcheck (real sm_90a) $(date -u +%T)"
SETS=A,E,H timeout 900 "$CS" --tool racecheck --kernel-name kns=ckw --racecheck-report hazard --print-limit 30 \
  python3 -u h200/adhoc/san_ckw_h200.py "$PRE" > "$OUT/B_ckw_racecheck.log" 2>&1
grep -E "^set |ALL OK|BAD|RACECHECK SUMMARY|Error|error" "$OUT/B_ckw_racecheck.log" | head -20
PYTORCH_NO_CUDA_MEMORY_CACHING=1 SETS=A,B,C,D,E,F,G,H timeout 600 "$CS" --tool memcheck --kernel-name kns=ckw \
  --print-limit 30 python3 -u h200/adhoc/san_ckw_h200.py "$PRE" > "$OUT/B_ckw_memcheck.log" 2>&1
grep -E "^set |ALL OK|BAD|ERROR SUMMARY|Invalid" "$OUT/B_ckw_memcheck.log" | head -20
echo "[adhoc] C fx crash under racecheck, CUDA_LAUNCH_BLOCKING=1 $(date -u +%T)"
CUDA_LAUNCH_BLOCKING=1 timeout 600 "$CS" --tool racecheck --kernel-name kns=ckw --print-limit 10 \
  python3 -u h200/profile_one.py "$PRE" --mode eager --warmup 0 --iters 1 --no-flush --problem prefill --index 0 \
  > "$OUT/C_fx_racecheck_blocking.log" 2>&1
grep -E "fx\]|illegal|Error|error|kernel|RACECHECK SUMMARY" "$OUT/C_fx_racecheck_blocking.log" | head -25
echo "[adhoc] done $(date -u +%T)"
