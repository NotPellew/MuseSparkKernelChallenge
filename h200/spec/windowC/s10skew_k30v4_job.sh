#!/usr/bin/env bash
# stack10 K=30 skew rate test RERUN under PRE-REGISTRATION v4 (KernelLab, dev/research/skew_ratetest_prereg_2026-10-31_v4.md md5 0ec461cf, sealed
# 08:36 CET before any v4 data; scorer dev/research/kl_skew_ratetest_v4.py md5 4b3b46ec = v3 statistics + validity gates G1-G3).
# Yannic 2026-10-31 08:33 CET (card, via KernelLab): "Option b: waive d32, rerun K=30 under new prereg with path gate + warm-up, submit if it passes."
#   bash h200/spec/windowC/s10skew_k30v4_job.sh SEED     (box job, repo root, inside okc_dev, flat-clock lane; the queue line prints the md5s first)
# Same 8 sides x 6 cases x K=30 eager calls, interleaved, reference check on every call, as window C's job 0758 (s10skew_k30_job.sh, prereg v3).
# What v4 adds (window C lost its s10on side to a cold first prepare: moe vs Marlin check 209 s > NP_CHECK_S, RR + O1 checks skipped):
#   G3 warm-up: skew10_rr.py v2 first runs ONE throwaway child process that loads + prepares all 8 sides (nothing measured) and writes
#      $OUT/warmup.log with a '[warmup] OK <side>' line per side; the scored process starts after it (warm caches).
#   G1 path gate: skew10_rr.py v2 fails fast after each side's prepare if its state is off its designed path (RR on everywhere; O1 on at
#      T <= 8 for s10on / s10def / s9on / s8d / s9onB, off for s10off / s9off / s8doff), and its compare phase makes every off-path call
#      INVALID (window B's skew10.py:288 check, restored). The v4 scorer checks the same from the pt records.
#   G2: the v4 scorer reads $OUT/run.log: a 'skipped at' / 'prepare deadline' / 'stopped at' line before a side's '[skewrr] <side>: loaded'
#      line makes that side INVALID.
# Yannic's standing per-kernel nsys rule (2026-10-31) is NOT applied here: this is a numerics run with no timing claim, and an nsys pass would
#   need a ninth load of all 8 sides in another process (minutes) or a change to the scored process. Stated in the queue line, as he allowed.
# Verdict line: "S10SKEWK30V4 VERDICT PASS|FAIL|INVALID ...". Exit 0 when a verdict (PASS or FAIL) was reached, 3 for INVALID, 1 for a setup failure.
# Results: h200/results/s10_skew_k30v4/ (warmup.log, run.log, compare.log, scorer.log, schedule.json, pt/). The job never deletes or reuses a
#   results dir: a non-empty $OUT is a setup failure (a rerun after INVALID needs Yannic's GO and a fresh S10K30_OUT).
# Timeouts (KernelLab review nit 0852): warm_build <= 900 s + run <= 1800 s (warm-up child <= 1200 s inside it) + compare / scorer ~1 min
# < the queue line's 60m, so a hang still ends with a VERDICT line (INVALID).
# Test hooks (CPU test only): S10K30_TEST=1 skips the box-only setup (MD5SUMS, ext_cache installs, nvidia-smi, warm builds); S10K30_FAKE="0.05,0.05"
# runs the driver on fabricated CPU sides (no warm-up child: the fake path returns first); S10K30_OUT / S10K30_TIMEOUT move the output dir /
# the run timeout. The md5 pins always apply.
set -uo pipefail
cd "$(dirname "$0")/../../.."
export PYTHONDONTWRITEBYTECODE=1
SEED=${1:?usage: s10skew_k30v4_job.sh SEED}
L=problems/decode_layer; S=$L/stack; SK=$S/stack10
P=dev/research/skew_ratetest_prereg_2026-10-31_v4.md; SC=dev/research/kl_skew_ratetest_v4.py; DR=h200/spec/windowC/skew10_rr.py
AA=$S/repro/v_aa_s9on.py; SUB=$SK/cand_stack10.py
OUT=${S10K30_OUT:-h200/results/s10_skew_k30v4}
echo "S10SKEWK30V4 start $(date -u +%FT%TZ) seed=$SEED K=30 sides=8 (prereg v4)"
[ "$(md5sum $P | cut -c1-8)" = 0ec461cf ] || { echo "S10SKEWK30V4 SETUP FAIL: pre-registration md5 is not 0ec461cf (prereg v4)"; exit 1; }
[ "$(md5sum $SC | cut -c1-8)" = 4b3b46ec ] || { echo "S10SKEWK30V4 SETUP FAIL: scorer md5 is not 4b3b46ec (scorer v4)"; exit 1; }
[ "$(md5sum $AA | cut -c1-8)" = dcc59e65 ] || { echo "S10SKEWK30V4 SETUP FAIL: A/A copy $AA md5 is not dcc59e65"; exit 1; }
[ "$(md5sum $SUB | cut -d' ' -f1)" = 1c7a451ee56156b7d8ca58f37b3cdf97 ] || { echo "S10SKEWK30V4 SETUP FAIL: $SUB md5 is not 1c7a451e (the submit file)"; exit 1; }
if [ -e "$OUT" ] && [ -n "$(ls -A "$OUT" 2>/dev/null)" ]; then
  echo "S10SKEWK30V4 SETUP FAIL: $OUT exists and is not empty (never overwritten; a rerun needs a fresh S10K30_OUT)"; exit 1
fi
if [ "${S10K30_TEST:-0}" != 1 ]; then
  (cd h200/spec/windowC && md5sum -c --quiet MD5SUMS) || { echo "S10SKEWK30V4 SETUP FAIL: windowC MD5SUMS mismatch (stale sync?)"; exit 1; }
  (cd $SK && md5sum -c --quiet MD5SUMS) || { echo "S10SKEWK30V4 SETUP FAIL: MD5 MISMATCH vs stack10/MD5SUMS"; exit 1; }
  (cd $SK && md5sum -c --quiet MD5SUMS_skew) || { echo "S10SKEWK30V4 SETUP FAIL: MD5 MISMATCH vs stack10/MD5SUMS_skew"; exit 1; }
  D=${TORCH_EXTENSIONS_DIR:-/okc_cache/torch_ext}
  export TORCH_EXTENSIONS_DIR=$D
  for d in $S/stack10/ext_cache/*/ $S/stack9/ext_cache/*/ $S/ext_cache/*/ $S/repro/ext_cache/*/ $L/v2b_t16/ext_cache/*/ $L/o1_nobarrier/ext_cache/*/ $L/np2rr_v2b/ext_cache/*/; do
    [ -d "$d" ] || continue
    n=$(basename $d); [ -d $D/$n ] || { cp -a $d $D/$n && rm -f $D/$n/lock && echo "installed $n"; }
  done
  md5sum $SUB $SK/skewlib.py $SK/skew10.py $DR $S/repro/s10_o1on.py $S/repro/s10_o1off.py $S/repro/s9_o1on.py $S/repro/s9_o1off.py \
    $S/cand_stack8d.py $S/repro/s8d_o1off.py $AA
  nvidia-smi --query-gpu=name,clocks.sm,clocks.max.sm,power.limit,memory.used --format=csv,noheader 2>/dev/null | head -1
fi
mkdir -p "$OUT"
# step 0 (box only, as in window C): the A/A copy's own extension builds (aas9onb_*; CPU nvcc, only what is missing).
if [ "${S10K30_TEST:-0}" != 1 ]; then
  W=$L/rebase/lab/warm_build.py; [ -f $W ] || { echo "S10SKEWK30V4 SETUP FAIL: $W missing (not synced)"; exit 1; }
  echo "== warm A/A builds $(date -u +%T)"
  wout=$(timeout 900 python3 $W $AA att moe bfp 2>&1); echo "$wout" | tail -3 | cut -c1-200
  echo "$wout" | grep -q "^WARM BUILD OK" || { echo "S10SKEWK30V4 SETUP FAIL: warm_build of the A/A copy did not finish OK"; exit 1; }
  [ "$(ls -d $D/aas9onb_* 2>/dev/null | wc -l)" -ge 6 ] || { echo "S10SKEWK30V4 SETUP FAIL: fewer than 6 aas9onb_ extension dirs in $D after the warm step"; exit 1; }
fi
# the driver: warm-up child (G3, -> $OUT/warmup.log), then the scored process (fail-fast path check after every prepare), 48 files
echo "== run $(date -u +%T)"
timeout ${S10K30_TIMEOUT:-1800} python3 -u $DR --out "$OUT" --seed "$SEED" --k 30 --phase run ${S10K30_FAKE:+--fake-run $S10K30_FAKE} > "$OUT/run.log" 2>&1; rr=$?
echo "run rc=$rr $(date -u +%T)"; grep -E "^\[skewrr\]" "$OUT/run.log" | cut -c1-260 | tail -40
[ -f "$OUT/warmup.log" ] && { echo "-- warmup.log:"; grep -E "^\[warmup\]" "$OUT/warmup.log" | cut -c1-220; }
[ $rr = 124 ] && echo "run TIMEOUT: missing files make the run INVALID"
[ $rr = 0 ] && grep -q Traceback "$OUT/run.log" && echo "note: Traceback in run.log"
python3 $DR --out "$OUT" --k 30 --phase compare --ref-info h200/results/s10_skew/cases/pt > "$OUT/compare.log" 2>&1; rc_cmp=$?
cut -c1-260 "$OUT/compare.log" | tail -30
python3 $SC "$OUT/pt" --runlog "$OUT/run.log" --warmup-log "$OUT/warmup.log" --k 30 > "$OUT/scorer.log" 2>&1; rc_sc=$?
cut -c1-300 "$OUT/scorer.log"
md5sum "$OUT/schedule.json" "$OUT/warmup.log" "$OUT/run.log" 2>/dev/null
# a Python crash also exits 1, which must never read as FAIL: rc 1 counts only with the tool's own final line in its log
grep -q "^SKEWRR COMPARE \(OK\|T3FAIL\|INVALID\) " "$OUT/compare.log" || rc_cmp=9
grep -q "^RATETEST \(PASS\|FAIL\|INVALID\)" "$OUT/scorer.log" || rc_sc=9
if [ $rr -ne 0 ] || [ $rc_cmp = 3 ] || [ $rc_sc = 3 ] || [ $rc_cmp = 9 ] || [ $rc_sc = 9 ]; then V=INVALID
elif [ $rc_sc = 1 ] || [ $rc_cmp = 1 ]; then V=FAIL
elif [ $rc_sc = 0 ] && [ $rc_cmp = 0 ]; then V=PASS
else V=INVALID; fi
echo "S10SKEWK30V4 VERDICT $V run_rc=$rr compare_rc=$rc_cmp (0 ok, 1 reference check failed, 3 invalid, 9 no result line) scorer_rc=$rc_sc (0 PASS, 1 FAIL, 3 INVALID, 9 no result line) seed=$SEED $(date -u +%FT%TZ)"
[ $V = INVALID ] && exit 3
exit 0
