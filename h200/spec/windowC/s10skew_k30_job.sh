#!/usr/bin/env bash
# Window C optional group wc-s10-skew-k30: the PRE-REGISTERED K=30 stack10-vs-old router-row skew rate test (KernelLab, prereg v3
# dev/research/skew_ratetest_prereg_2026-10-31_v3.md md5 449a9ce4, scorer dev/research/kl_skew_ratetest_v3.py md5 cf72aa22; v3 amends v2 / v1 BEFORE any K=30 data, KernelLab 31s).
#   bash h200/spec/windowC/s10skew_k30_job.sh SEED          (box job, repo root, inside okc_dev, the flat-clock lane; the queue line prints the md5s and the seed first)
# 8 sides (the 7 window-B sides + the A/A side s9onB = repro/v_aa_s9on.py, md5 dcc59e65, a renamed-extension copy of s9_o1on) x 6 cases x K=30 EAGER calls,
# interleaved (all sides resident, per-round shuffled order, SEED fixed in the queue line), the harness reference check on every call.
# Then the v3 scorer. No rule, n, alpha or side is decided here: a change = a new pre-registration (the pins below enforce it).
# Step 0 warms the A/A copy's own extension builds (aas9onb_*: attention, 4 MoE, bf16_proj; staged in repro/ext_cache, built by CPU nvcc on the box if
# missing) because a cold build inside prepare could miss the stack's prepare deadlines and change the copy's path (the A/A would then be no A/A).
# Verdict line: "S10SKEWK30 VERDICT PASS|FAIL|INVALID ...". Exit 0 when a verdict (PASS or FAIL) was reached, 3 for INVALID, 1 for a setup failure.
# Results: h200/results/s10_skew_k30/ (run.log, compare.log, scorer.log, schedule.json, pt/). A rerun starts from an empty directory (no salvage).
# Test hooks (CPU test only): S10K30_TEST=1 skips the box-only setup (windowC / stack10 MD5SUMS, ext_cache installs, nvidia-smi); S10K30_FAKE="0.05,0.05"
# runs the driver on fabricated CPU sides; S10K30_OUT / S10K30_TIMEOUT move the output dir / the run timeout. The two md5 pins always apply.
set -uo pipefail
cd "$(dirname "$0")/../../.."
export PYTHONDONTWRITEBYTECODE=1
SEED=${1:?usage: s10skew_k30_job.sh SEED}
L=problems/decode_layer; S=$L/stack; SK=$S/stack10
P=dev/research/skew_ratetest_prereg_2026-10-31_v3.md; SC=dev/research/kl_skew_ratetest_v3.py; DR=h200/spec/windowC/skew10_rr.py
AA=$S/repro/v_aa_s9on.py
OUT=${S10K30_OUT:-h200/results/s10_skew_k30}
echo "S10SKEWK30 start $(date -u +%FT%TZ) seed=$SEED K=30 sides=8 (prereg v3)"
[ "$(md5sum $P | cut -c1-8)" = 449a9ce4 ] || { echo "S10SKEWK30 SETUP FAIL: pre-registration md5 is not 449a9ce4 (prereg v3)"; exit 1; }
[ "$(md5sum $SC | cut -c1-8)" = cf72aa22 ] || { echo "S10SKEWK30 SETUP FAIL: scorer md5 is not cf72aa22 (scorer v3)"; exit 1; }
[ "$(md5sum $AA | cut -c1-8)" = dcc59e65 ] || { echo "S10SKEWK30 SETUP FAIL: A/A copy $AA md5 is not dcc59e65"; exit 1; }
if [ "${S10K30_TEST:-0}" != 1 ]; then
  (cd h200/spec/windowC && md5sum -c --quiet MD5SUMS) || { echo "S10SKEWK30 SETUP FAIL: windowC MD5SUMS mismatch (stale sync?)"; exit 1; }
  (cd $SK && md5sum -c --quiet MD5SUMS) || { echo "S10SKEWK30 SETUP FAIL: MD5 MISMATCH vs stack10/MD5SUMS"; exit 1; }
  (cd $SK && md5sum -c --quiet MD5SUMS_skew) || { echo "S10SKEWK30 SETUP FAIL: MD5 MISMATCH vs stack10/MD5SUMS_skew"; exit 1; }
  D=${TORCH_EXTENSIONS_DIR:-/okc_cache/torch_ext}
  export TORCH_EXTENSIONS_DIR=$D
  for d in $S/stack10/ext_cache/*/ $S/stack9/ext_cache/*/ $S/ext_cache/*/ $S/repro/ext_cache/*/ $L/v2b_t16/ext_cache/*/ $L/o1_nobarrier/ext_cache/*/ $L/np2rr_v2b/ext_cache/*/; do
    [ -d "$d" ] || continue
    n=$(basename $d); [ -d $D/$n ] || { cp -a $d $D/$n && rm -f $D/$n/lock && echo "installed $n"; }
  done
  md5sum $SK/cand_stack10.py $SK/skewlib.py $SK/skew10.py $S/repro/s10_o1on.py $S/repro/s10_o1off.py $S/repro/s9_o1on.py $S/repro/s9_o1off.py \
    $S/cand_stack8d.py $S/repro/s8d_o1off.py $AA
  nvidia-smi --query-gpu=name,clocks.sm,clocks.max.sm,power.limit,memory.used --format=csv,noheader 2>/dev/null | head -1
fi
rm -rf "$OUT"; mkdir -p "$OUT"
# step 0 (box only): the A/A copy's extension builds. Every aas9onb_ dir was staged above; this finds them in TORCH_EXTENSIONS_DIR and only compiles (CPU nvcc,
# sequential, ~3-6 min cold ESTIMATE) what is missing. Its failure is a setup failure (a cold prepare could change the copy's path).
if [ "${S10K30_TEST:-0}" != 1 ]; then
  W=$L/rebase/lab/warm_build.py; [ -f $W ] || { echo "S10SKEWK30 SETUP FAIL: $W missing (not synced)"; exit 1; }
  echo "== warm A/A builds $(date -u +%T)"
  wout=$(timeout 900 python3 $W $AA att moe bfp 2>&1); echo "$wout" | tail -3 | cut -c1-200
  echo "$wout" | grep -q "^WARM BUILD OK" || { echo "S10SKEWK30 SETUP FAIL: warm_build of the A/A copy did not finish OK"; exit 1; }
  [ "$(ls -d $D/aas9onb_* 2>/dev/null | wc -l)" -ge 6 ] || { echo "S10SKEWK30 SETUP FAIL: fewer than 6 aas9onb_ extension dirs in $D after the warm step"; exit 1; }
fi
timeout ${S10K30_TIMEOUT:-1200} python3 -u $DR --out "$OUT" --seed "$SEED" --k 30 --phase run ${S10K30_FAKE:+--fake-run $S10K30_FAKE} > "$OUT/run.log" 2>&1; rr=$?
echo "run rc=$rr"; grep -E "^\[skewrr\]" "$OUT/run.log" | cut -c1-260 | tail -40
[ $rr = 124 ] && echo "run TIMEOUT: missing files make the run INVALID"
[ $rr = 0 ] && grep -q Traceback "$OUT/run.log" && echo "note: Traceback in run.log"
python3 $DR --out "$OUT" --k 30 --phase compare --ref-info h200/results/s10_skew/cases/pt > "$OUT/compare.log" 2>&1; rc_cmp=$?
cut -c1-260 "$OUT/compare.log" | tail -30
python3 $SC "$OUT/pt" --k 30 > "$OUT/scorer.log" 2>&1; rc_sc=$?
cut -c1-300 "$OUT/scorer.log"
md5sum "$OUT/schedule.json" 2>/dev/null
# a Python crash also exits 1, which must never read as FAIL: rc 1 counts only with the tool's own final line in its log
grep -q "^SKEWRR COMPARE \(OK\|T3FAIL\|INVALID\) " "$OUT/compare.log" || rc_cmp=9
grep -q "^RATETEST \(PASS\|FAIL\|INVALID\)" "$OUT/scorer.log" || rc_sc=9
if [ $rr -ne 0 ] || [ $rc_cmp = 3 ] || [ $rc_sc = 3 ] || [ $rc_cmp = 9 ] || [ $rc_sc = 9 ]; then V=INVALID
elif [ $rc_sc = 1 ] || [ $rc_cmp = 1 ]; then V=FAIL
elif [ $rc_sc = 0 ] && [ $rc_cmp = 0 ]; then V=PASS
else V=INVALID; fi
echo "S10SKEWK30 VERDICT $V run_rc=$rr compare_rc=$rc_cmp (0 ok, 1 reference check failed, 3 invalid, 9 no result line) scorer_rc=$rc_sc (0 PASS, 1 FAIL, 3 INVALID, 9 no result line) seed=$SEED $(date -u +%FT%TZ)"
[ $V = INVALID ] && exit 3
exit 0
