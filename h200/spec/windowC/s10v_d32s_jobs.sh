#!/usr/bin/env bash
# Window C optional group wc-s10v-d32s-bal: BALANCED d32-sliding-ONLY A/B, stack10 (B) vs the board file v2bw4 (A), plus the renamed-copy A/A.
#   bash h200/spec/windowC/s10v_d32s_jobs.sh run          (box job, repo root, inside okc_dev, the flat-clock lane)
# Pre-registered: h200/spec/windowC/s10v_d32s_README.md (copied next to the results). Same method as problems/decode_layer/stack/stack10/s10v_jobs.sh (ab_block.py's own
# timing code through ab_block_d32s.py, merge_ab.py, abstat v2.1) with ONE shape and BLOCKS blocks per arm, half AB and half BA, and the A/A arm run in the SAME
# balanced pattern. Which arm goes first in a pair alternates every second pair, so (order x arm-first) is balanced too (BLOCKS is a multiple of 4).
# Results: h200/results/s10v_d32s_bal/ {ab,aa}/block_<i>.json, ab.json (merged), verdict.json (abstat), analysis.json + analysis.txt (the pre-registered reading).
# Last line: "S10VD32S JOB DONE fail=<0|1> verdict=<...>". Exit 0 when the reading is a verdict, 1 for a failed block / setup, 3 for INVALID.
# Test hooks (CPU test only): S10V_TEST=1 skips the box-only setup (MD5 pins, ext_cache installs, nvidia-smi); S10V_DRIVER replaces ab_block_d32s.py; S10V_OUT, S10V_BLOCKS,
# S10V_REPS. Without S10V_TEST the pins always apply.
set -uo pipefail
cd "$(dirname "$0")/../../.."
export PYTHONDONTWRITEBYTECODE=1
[ "${1:-}" = run ] || { echo "usage: $0 run"; exit 2; }
FAIL=0
L=problems/decode_layer; S=$L/stack; R=$L/rebase; W=h200/spec/windowC
B=$L/np2rr_v2b/cand_v2bw4.py; AA=$L/o1_nobarrier/v_aa_v2bw4.py; C=$S/stack10/cand_stack10.py
DRV=${S10V_DRIVER:-$W/ab_block_d32s.py}
BLOCKS=${S10V_BLOCKS:-12}; REPS=${S10V_REPS:-100}
OUT=${S10V_OUT:-h200/results/s10v_d32s_bal}
{ (( BLOCKS >= 8 )) && (( BLOCKS % 4 == 0 )); } || { echo "S10VD32S SETUP FAIL: BLOCKS=$BLOCKS must be >= 8 and a multiple of 4 (equal AB / BA, balanced arm-first)"; exit 1; }
echo "S10VD32S start $(date -u +%FT%TZ) blocks=$BLOCKS reps=$REPS driver=$DRV"
if [ "${S10V_TEST:-0}" != 1 ]; then
  (cd $W && md5sum -c --quiet MD5SUMS) || { echo "S10VD32S SETUP FAIL: windowC MD5SUMS mismatch (stale sync?)"; exit 1; }
  (cd $S/stack10 && md5sum -c --quiet MD5SUMS) || { echo "S10VD32S SETUP FAIL: MD5 MISMATCH vs stack10/MD5SUMS"; exit 1; }
  [ "$(md5sum $B | cut -c1-8)" = 7e60888d ] || { echo "S10VD32S SETUP FAIL: board file md5 is not 7e60888d"; exit 1; }
  [ "$(md5sum $C | cut -c1-8)" = 1c7a451e ] || { echo "S10VD32S SETUP FAIL: stack10 default file md5 is not 1c7a451e (the file window B timed)"; exit 1; }
  D=${TORCH_EXTENSIONS_DIR:-/okc_cache/torch_ext}
  for d in $S/stack10/ext_cache/*/ $S/stack9/ext_cache/*/ $S/ext_cache/*/ $L/v2b_t16/ext_cache/*/ $L/o1_nobarrier/ext_cache/*/ $L/np2rr_v2b/ext_cache/*/; do
    [ -d "$d" ] || continue; n=$(basename $d); [ -d $D/$n ] || { cp -a $d $D/$n && rm -f $D/$n/lock && echo "installed $n"; }
  done
  md5sum $C $B $AA $R/lab/ab_block.py $R/lab/merge_ab.py dev/tools/abstat.py
  nvidia-smi --query-gpu=name,clocks.sm,clocks.max.sm,power.limit --format=csv,noheader 2>/dev/null | head -1
  G=h200/results/s10_def_gate/gate.log
  if [ -f $G ]; then grep -E "GATE ALL OK|SOAKS OK|\[o1\] O1 on" $G | head -3
  else echo "note: no $G on this box (results are not synced): the per-block reference check (ok flag, BAD) is this job's correctness gate; window B's gates are in the KB"; fi
fi
rm -rf "$OUT"; mkdir -p $OUT/aa $OUT/ab
cp $W/s10v_d32s_README.md $OUT/README.md 2>/dev/null || echo "note: README not found next to the job"
if [ "${S10V_TEST:-0}" != 1 ]; then   # warm builds / first-load costs, as s10v_jobs.sh does (results discarded)
  python3 $DRV $B $AA /tmp/s10vd_warm_aa.json AB 2 2>&1 | grep -E "^prepare|Error" | head -4
  python3 $DRV $B $C /tmp/s10vd_warm_ab.json AB 2 2>&1 | grep -E "^prepare|\[path\]|Error" | head -4
fi
run_block() {  # run_block ARM I ORDER
  local arm=$1 i=$2 ord=$3 cand=$AA lg r
  [ "$arm" = ab ] && cand=$C
  lg=$OUT/${arm}_$i.log
  python3 $DRV $B $cand $OUT/$arm/block_$i.json $ord $REPS > $lg 2>&1; r=$?
  echo "[$arm $i $ord] $(grep -E 'B/A|BAD|BLOCK DONE|Error' $lg | tr '\n' ' ' | cut -c1-240)"
  { [ $r = 0 ] && grep -q "BLOCK DONE" $lg && ! grep -q "BAD" $lg; } || { echo "$arm block $i FAILED (rc $r)"; FAIL=1; }
}
for i in $(seq 1 $BLOCKS); do
  if (( i % 2 )); then ord=AB; else ord=BA; fi
  if (( ((i - 1) / 2) % 2 )); then run_block ab $i $ord; run_block aa $i $ord; else run_block aa $i $ord; run_block ab $i $ord; fi
done
echo "===== merge + abstat v2.1 (one shape; context for the pre-registered reading, not the decision rule)"
python3 $R/lab/merge_ab.py $OUT/ab $OUT/aa > $OUT/ab.json && python3 dev/tools/abstat.py $OUT/ab.json --json $OUT/verdict.json 2>&1 | tail -18
[ -s $OUT/verdict.json ] || { echo "abstat produced no verdict"; FAIL=1; }
echo "===== pre-registered reading (s10v_d32s_README.md)"
python3 $W/s10v_d32s_analyze.py $OUT --json $OUT/analysis.json | tee $OUT/analysis.txt; ra=${PIPESTATUS[0]}
V=$(sed -n 's/^S10VD32S VERDICT \([A-Z_0-9]*\).*/\1/p' $OUT/analysis.txt | tail -1); V=${V:-NONE}
echo "S10VD32S JOB DONE fail=$FAIL verdict=$V"
if [ "$V" = INVALID ] || [ "$V" = NONE ]; then exit 3; fi
exit $FAIL
