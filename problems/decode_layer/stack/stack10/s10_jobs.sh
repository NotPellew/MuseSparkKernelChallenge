#!/usr/bin/env bash
# stack10 two-state gate (stack9 + V1z, stack10/make_stack10.py), H200 dev box. From the repo root:
#   bash problems/decode_layer/stack/stack10/s10_jobs.sh smoke|bitid|gate|judge|b2bv1f|san|ab on|off|def [reps]   (exit 1 on any failed step)
#   bitid = stack10 vs stack9 bit-identity in BOTH O1 states in one process + tokens-per-local-expert histogram at T8 / T16 (stack10/bitid10.py)
#   on  = repro/s10_o1on.py  (stack10, O1 forced ON after the check)
#   off = repro/s10_o1off.py (stack10, O1 forced OFF)
#   def = stack10/cand_stack10.py (the default file)
# A/B: per block three arms: A/A (stack8d vs v_aa_s8d.py), stack10 vs stack8d, and stack10 vs stack9 DIRECT (paired, the
# V1z increment; T8 / T16 are its shapes). abstat on both, each against the same A/A.
# judge / b2bv1f / san / ab need that key's gate.log with GATE ALL OK + SOAKS OK + the expected [path] line, and (on, def)
# the O1 check's own "[o1] O1 on (" line (the check passed by itself, not only the force).
set -uo pipefail
FAIL=0   # fail loudly: any step with a non-zero rc or a Traceback in its log makes the job exit 1
chk() {  # chk <rc> <log>
  if [ "$1" != 0 ] || grep -q "Traceback" "$2"; then echo "STEP FAILED rc=$1 ($2)"; grep -A3 "Traceback\|Error" "$2" | tail -6; FAIL=1; fi
}
L=problems/decode_layer; S=$L/stack; P=$S/repro; R=$L/rebase
B=$S/cand_stack8d.py; AA=$S/v_aa_s8d.py; B9=$S/stack9/cand_stack9.py
(cd $S/stack10 && md5sum -c --quiet MD5SUMS) || { echo "MD5 MISMATCH vs stack10/MD5SUMS"; exit 1; }
K=${2:?key on|off|def}
case $K in
  on) C=$P/s10_o1on.py; WANT="O1 ON" ;;
  off) C=$P/s10_o1off.py; WANT="O1 OFF" ;;
  def) C=$S/stack10/cand_stack10.py; WANT="O1 ON" ;;
  *) echo "unknown key $K"; exit 2 ;;
esac
D=${TORCH_EXTENSIONS_DIR:-/okc_cache/torch_ext}
for d in $S/stack10/ext_cache/*/ $S/stack9/ext_cache/*/ $S/ext_cache/*/ $L/v2b_t16/ext_cache/*/ $L/o1_nobarrier/ext_cache/*/ $L/np2rr_v2b/ext_cache/*/; do
  n=$(basename $d); [ -d $D/$n ] || { cp -a $d $D/$n && rm -f $D/$n/lock && echo "installed $n"; }
done
md5sum $C $S/stack10/cand_stack10.py $S/stack10/bitid10.py $B9 $B $AA $P/judge_soak.py 2>/dev/null
G=h200/results/s10_${K}_gate; mkdir -p $G
CMD5=$(md5sum $C | cut -c1-32)
if [ "$1" != gate ] && [ "$1" != smoke ] && [ "$1" != bitid ]; then
  grep -q "\[cand\] $C md5 $CMD5" $G/gate.log 2>/dev/null && grep -q "GATE ALL OK" $G/gate.log && grep -q "SOAKS OK" $G/gate.log && grep -q "\[path\] T <= 8: $WANT" $G/gate.log \
    && { [ "$K" = off ] || grep -q "\[o1\] O1 on (" $G/gate.log; } \
    || { echo "$K gate / soaks / [path] $WANT / (on, def) the check's own [o1] O1 on line missing or failed: $1 skipped"; grep -E "\[path\]|\[o1\]|GATE|SOAKS" $G/gate.log 2>/dev/null | head -5; exit 3; }
fi
case $1 in
  gate)
    echo "== gate_vj $(date -u +%T)"
    { echo "[cand] $C md5 $CMD5"; python3 $R/gate_vj.py $C; } > $G/gate.log 2>&1; r=$?; echo "rc=$r"; chk $r $G/gate.log
    grep -E "\[path\]|o1\]|np2rr\]|np1b\] prepare|guards|GATE|FAIL|BAD|Error|error" $G/gate.log | tail -16
    echo "== soak_vj (300 reps) $(date -u +%T)"
    SOAK_REPS=300 python3 $R/soak_vj.py $C > $G/soak.log 2>&1; r=$?; echo "rc=$r"; chk $r $G/soak.log
    grep -E "^shape|interleaved|guards|SOAK|FAIL|Error|\[path\]" $G/soak.log | cut -c1-200
    echo "== soak_change (150 reps) $(date -u +%T)"
    python3 $R/lab/soak_change.py $C 150 > $G/soak_change.log 2>&1; r=$?; echo "rc=$r"; chk $r $G/soak_change.log
    grep -E "^shape|guards|SOAK|FAIL|Error|\[path\]" $G/soak_change.log | cut -c1-200
    grep -q "^SOAK ALL OK" $G/soak.log && grep -q "^CHANGE SOAK ALL OK" $G/soak_change.log && echo "SOAKS OK" >> $G/gate.log
    grep -q "SOAKS OK" $G/gate.log && echo "SOAKS OK" || { echo "SOAKS FAILED"; FAIL=1; }
    grep -q "GATE ALL OK" $G/gate.log || { echo "GATE NOT OK"; FAIL=1; } ;;
  judge) N=${3:-1000}   # judge-like soak, d1 + v1 (4 shapes), synchronized then back to back
    for m in sync b2b; do
      echo "== judge soak $m $N reps $(date -u +%T)"
      timeout 2400 python3 $P/judge_soak.py $C $N $m all4 > $G/judge_$m.log 2>&1; r=$?; echo "rc=$r"; chk $r $G/judge_$m.log
      grep -q "JUDGE SOAK $m ALL OK" $G/judge_$m.log || { echo "JUDGE SOAK $m not OK"; FAIL=1; }
      grep -E "^prepare|^shape|JUDGE SOAK|FAILS|Error|\[path\]" $G/judge_$m.log | cut -c1-230
    done ;;
  bitid)   # stack10 vs stack9, both O1 states, one process: ids bit-identical, outputs within stack9's own noise; + HIST
    timeout 1500 python3 $S/stack10/bitid10.py > $G/bitid.log 2>&1; r=$?; echo "rc=$r"; chk $r $G/bitid.log
    grep -E "^\[bitid10\]|^OK|^FAIL|^BITID|^HIST|\[path\]" $G/bitid.log | cut -c1-300
    grep -q "^BITID OK" $G/bitid.log || { echo "BITID not OK"; FAIL=1; } ;;
  smoke)   # harness smoke: 2 back-to-back reps at verify 1 full (a harness crash costs seconds, not a batch); no gate needed
    timeout 900 python3 $P/judge_soak.py $C 2 b2b v1f > $G/smoke.log 2>&1; r=$?; echo "rc=$r"; chk $r $G/smoke.log
    grep -E "^prepare|^shape|JUDGE SOAK|\[path\]" $G/smoke.log | cut -c1-200
    grep -q "JUDGE SOAK b2b ALL OK" $G/smoke.log || { echo "SMOKE not OK"; FAIL=1; } ;;
  b2bv1f) N=${3:-3000}   # back-to-back soak at verify 1 full only
    echo "== b2b soak v1 full $N reps $(date -u +%T)"
    timeout 2400 python3 $P/judge_soak.py $C $N b2b v1f > $G/b2b_v1f.log 2>&1; r=$?; echo "rc=$r"; chk $r $G/b2b_v1f.log
    grep -q "JUDGE SOAK b2b ALL OK" $G/b2b_v1f.log || { echo "JUDGE SOAK b2b v1f not OK"; FAIL=1; }
    grep -E "^prepare|^shape|JUDGE SOAK|FAILS|Error|\[path\]" $G/b2b_v1f.log | cut -c1-230 ;;
  san)   # synccheck sk2_kernel + moe_fused at T 1/2/3/5/8/12/16 (light driver np2rr_v2b/san_w4.py)
    SC="batch 1, ctx 8000, layer sliding, page 1, dist soft;batch 2, ctx 8000, layer full, page 1, spread agentic;batch 3, ctx 8000, layer sliding, page 1, spread agentic;batch 5, ctx 8000, layer full, page 1, spread agentic, dist soft;batch 1, ctx 8000, layer full, page 1, q_len 8, dist soft;batch 12, ctx 8000, layer sliding, page 1, spread agentic;batch 16, ctx 8000, layer full, page 1, spread agentic, dist soft"
    for k in sk2_kernel moe_fused; do
      echo "== synccheck kns=$k $(date -u +%T)"
      timeout 600 compute-sanitizer --tool synccheck --print-limit 20 --kernel-name kns=$k python3 $L/np2rr_v2b/san_w4.py $C "$SC" > $G/san_sync_$k.log 2>&1
      r=$?; chk $r $G/san_sync_$k.log; grep -q "ERROR SUMMARY: 0 errors" $G/san_sync_$k.log || { echo "synccheck $k errors"; FAIL=1; }
      grep -qE "^(FAIL|ERROR)" $G/san_sync_$k.log && { echo "synccheck $k: FAIL lines"; FAIL=1; }
      [ "$(grep -c "^PASS rr=True" $G/san_sync_$k.log)" -ge 7 ] || { echo "synccheck $k: fewer than 7 PASS-with-RR"; FAIL=1; }
      echo "rc=$r $(grep -c '^PASS rr=True' $G/san_sync_$k.log) PASS-with-RR $(grep -cE '^(FAIL|ERROR)' $G/san_sync_$k.log) FAIL"
      grep -E "SAN |ERROR SUMMARY|error detected|Barrier|Program hit|\[path\]|o1\]" $G/san_sync_$k.log | sort | uniq -c | head -8
    done ;;
  ab) OUT=$S/results/ab_s10_$K; mkdir -p $OUT/aa $OUT/ab $OUT/ab9   # 6 blocks, order-alternating, A/A = a renamed copy of v2bw4
    python3 $R/lab/ab_block.py $B $AA /tmp/s10_warm_aa.json AB 2 2>&1 | grep -E "^prepare|Error" | head -4
    python3 $R/lab/ab_block.py $B $C /tmp/s10_warm_ab.json AB 2 2>&1 | grep -E "^prepare|\[path\]|Error" | head -4
    for i in 1 2 3 4 5 6; do
      if (( i % 2 )); then ord=AB; else ord=BA; fi
      python3 $R/lab/ab_block.py $B $AA $OUT/aa/block_$i.json $ord 40 > $OUT/aa_$i.log 2>&1; r=$?; grep -E "^prepare|BAD|BLOCK DONE|Error" $OUT/aa_$i.log
      { [ $r = 0 ] && grep -q "BLOCK DONE" $OUT/aa_$i.log && ! grep -q "BAD" $OUT/aa_$i.log; } || { echo "aa block $i FAILED"; FAIL=1; }
      python3 $R/lab/ab_block.py $B $C $OUT/ab/block_$i.json $ord 40 > $OUT/ab_$i.log 2>&1; r=$?; grep -E "^prepare|BAD|BLOCK DONE|Error" $OUT/ab_$i.log
      { [ $r = 0 ] && grep -q "BLOCK DONE" $OUT/ab_$i.log && ! grep -q "BAD" $OUT/ab_$i.log; } || { echo "ab block $i FAILED"; FAIL=1; }
      python3 $R/lab/ab_block.py $B9 $C $OUT/ab9/block_$i.json $ord 40 > $OUT/ab9_$i.log 2>&1; r=$?; grep -E "^prepare|BAD|BLOCK DONE|Error" $OUT/ab9_$i.log
      { [ $r = 0 ] && grep -q "BLOCK DONE" $OUT/ab9_$i.log && ! grep -q "BAD" $OUT/ab9_$i.log; } || { echo "ab9 block $i FAILED"; FAIL=1; }
    done
    echo "===== s10 $K vs stack8d"
    python3 $R/lab/merge_ab.py $OUT/ab $OUT/aa > $OUT/ab.json && python3 dev/tools/abstat.py $OUT/ab.json --json $OUT/verdict.json 2>&1 | tail -18
    [ -s $OUT/verdict.json ] || { echo "A/B produced no verdict"; FAIL=1; }
    echo "===== s10 $K vs stack9 (direct, paired in the same blocks; same A/A)"
    python3 $R/lab/merge_ab.py $OUT/ab9 $OUT/aa > $OUT/ab9.json && python3 dev/tools/abstat.py $OUT/ab9.json --json $OUT/verdict9.json 2>&1 | tail -18
    [ -s $OUT/verdict9.json ] || { echo "A/B vs stack9 produced no verdict"; FAIL=1; }
    mkdir -p h200/results/s10_${K}_ab && cp -a $OUT/. h200/results/s10_${K}_ab/ ;;
esac
echo "S10 JOB $1 $K DONE fail=$FAIL"
exit $FAIL
