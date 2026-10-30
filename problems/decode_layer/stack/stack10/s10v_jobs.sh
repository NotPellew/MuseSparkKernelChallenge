#!/usr/bin/env bash
# Window B, B1 item 1 (Yannic's stack10 submit hold, 2026-10-30 21:32 CET): DIRECT A/B stack10 vs the BOARD FILE v2bw4.
#   bash problems/decode_layer/stack/stack10/s10v_jobs.sh abv def          (exit 1 on any failed step)
# Same method as s10_jobs.sh ab (6 blocks, order-alternating, 40 reps per block, abstat v2.1), with B = the board file
# np2rr_v2b/cand_v2bw4.py (md5 7e60888d, the BOARD.json decode pin) and A/A = o1_nobarrier/v_aa_v2bw4.py (a renamed copy).
# Needs the s10 def gate (h200/results/s10_def_gate/gate.log: GATE ALL OK + SOAKS OK + the [path] line + [o1] O1 on), as s10_jobs.sh.
set -uo pipefail
FAIL=0
L=problems/decode_layer; S=$L/stack; R=$L/rebase
B=$L/np2rr_v2b/cand_v2bw4.py; AA=$L/o1_nobarrier/v_aa_v2bw4.py; C=$S/stack10/cand_stack10.py
[ "${1:-}" = abv ] && [ "${2:-}" = def ] || { echo "usage: $0 abv def"; exit 2; }
(cd $S/stack10 && md5sum -c --quiet MD5SUMS) || { echo "MD5 MISMATCH vs stack10/MD5SUMS"; exit 1; }
[ "$(md5sum $B | cut -c1-8)" = 7e60888d ] || { echo "board file md5 is not 7e60888d"; exit 1; }
D=${TORCH_EXTENSIONS_DIR:-/okc_cache/torch_ext}
for d in $S/stack10/ext_cache/*/ $S/stack9/ext_cache/*/ $S/ext_cache/*/ $L/v2b_t16/ext_cache/*/ $L/o1_nobarrier/ext_cache/*/ $L/np2rr_v2b/ext_cache/*/; do
  [ -d "$d" ] || continue; n=$(basename $d); [ -d $D/$n ] || { cp -a $d $D/$n && rm -f $D/$n/lock && echo "installed $n"; }
done
md5sum $C $B $AA
G=h200/results/s10_def_gate; CMD5=$(md5sum $C | cut -c1-32)
grep -q "\[cand\] $C md5 $CMD5" $G/gate.log 2>/dev/null && grep -q "GATE ALL OK" $G/gate.log && grep -q "SOAKS OK" $G/gate.log \
  && grep -q "\[path\] T <= 8: O1 ON" $G/gate.log && grep -q "\[o1\] O1 on (" $G/gate.log \
  || { echo "s10 def gate / soaks / [path] / [o1] missing or failed: abv skipped"; grep -E "\[path\]|\[o1\]|GATE|SOAKS" $G/gate.log 2>/dev/null | head -5; exit 3; }
OUT=$S/results/ab_s10v_def; mkdir -p $OUT/aa $OUT/ab
python3 $R/lab/ab_block.py $B $AA /tmp/s10v_warm_aa.json AB 2 2>&1 | grep -E "^prepare|Error" | head -4
python3 $R/lab/ab_block.py $B $C /tmp/s10v_warm_ab.json AB 2 2>&1 | grep -E "^prepare|\[path\]|Error" | head -4
for i in 1 2 3 4 5 6; do
  if (( i % 2 )); then ord=AB; else ord=BA; fi
  python3 $R/lab/ab_block.py $B $AA $OUT/aa/block_$i.json $ord 40 > $OUT/aa_$i.log 2>&1; r=$?; grep -E "^prepare|BAD|BLOCK DONE|Error" $OUT/aa_$i.log
  { [ $r = 0 ] && grep -q "BLOCK DONE" $OUT/aa_$i.log && ! grep -q "BAD" $OUT/aa_$i.log; } || { echo "aa block $i FAILED"; FAIL=1; }
  python3 $R/lab/ab_block.py $B $C $OUT/ab/block_$i.json $ord 40 > $OUT/ab_$i.log 2>&1; r=$?; grep -E "^prepare|BAD|BLOCK DONE|Error" $OUT/ab_$i.log
  { [ $r = 0 ] && grep -q "BLOCK DONE" $OUT/ab_$i.log && ! grep -q "BAD" $OUT/ab_$i.log; } || { echo "ab block $i FAILED"; FAIL=1; }
done
echo "===== s10 def vs v2bw4 (BOARD FILE, direct)"
python3 $R/lab/merge_ab.py $OUT/ab $OUT/aa > $OUT/ab.json && python3 dev/tools/abstat.py $OUT/ab.json --json $OUT/verdict.json 2>&1 | tail -18
[ -s $OUT/verdict.json ] || { echo "A/B produced no verdict"; FAIL=1; }
mkdir -p h200/results/s10v_def_ab && cp -a $OUT/. h200/results/s10v_def_ab/
echo "S10V JOB abv def DONE fail=$FAIL"
exit $FAIL
