#!/usr/bin/env bash
# item A "rw" (router epilogue on the routing warps, v2b_t16/make_rw.py) on an O1 base, H200 dev box. From the repo root:
#   bash problems/decode_layer/v2b_t16/rw_jobs.sh gate|spans|ab o1c|o1b
set -uo pipefail
V=problems/decode_layer/v2b_t16; O=problems/decode_layer/o1_nobarrier; R=problems/decode_layer/rebase; F=$R/lab/results/fusion
BV=${2:-o1c}; C=$V/cand_rw_$BV.py; OB=$O/cand_$BV.py; B=problems/decode_layer/np2rr_v2b/cand_v2bw4.py; AA=$O/v_aa_v2bw4.py
D=${TORCH_EXTENSIONS_DIR:-/okc_cache/torch_ext}
for d in $V/ext_cache/*/ $O/ext_cache/*/ problems/decode_layer/np2rr_v2b/ext_cache/*/; do
  n=$(basename $d); [ -d $D/$n ] || { cp -a $d $D/$n && rm -f $D/$n/lock && echo "installed $n"; }
done
md5sum $C $OB $B $AA 2>/dev/null
G=h200/results/rw_${BV}_gate; mkdir -p $G
if [ "$1" = gate ]; then   # the rw gate only on a base whose own gate passed (KernelLab 29w ask 1)
  grep -q "GATE ALL OK" h200/results/${BV}_gate/gate.log 2>/dev/null && grep -q "SOAKS OK" h200/results/${BV}_gate/gate.log \
    || { echo "base $BV gate / soaks missing or failed: rw gate skipped"; exit 3; }
fi
if [ "$1" != gate ]; then   # spans / ab only after a passing gate (O1 + RR on, both soaks)
  grep -q "GATE ALL OK" $G/gate.log 2>/dev/null && grep -q "\[o1\] O1 on" $G/gate.log && grep -q "\[np2rr\] RR on" $G/gate.log && grep -q "SOAKS OK" $G/gate.log \
    || { echo "rw gate / soaks missing / failed / O1 or RR off: $1 skipped"; grep -E "o1\]|np2rr\]|GATE|SOAKS" $G/gate.log 2>/dev/null | head -5; exit 3; }
fi
case $1 in
  gate)   # gate_vj (tests, scored, nearby, extra; eager + graph) with the [o1] / [np2rr] prepare lines, then both soaks
    echo "== gate_vj $(date -u +%T)"
    python3 $R/gate_vj.py $C > $G/gate.log 2>&1; echo "rc=$?"
    grep -E "o1\]|np2rr\]|guards|GATE|FAIL|BAD|Error|error" $G/gate.log | tail -16
    echo "== soak_vj (300 reps, interleaved T, guards) $(date -u +%T)"
    SOAK_REPS=300 python3 $R/soak_vj.py $C > $G/soak.log 2>&1; echo "rc=$?"
    grep -E "^shape|interleaved|guards|SOAK|FAIL|Error|o1\]" $G/soak.log | cut -c1-200
    echo "== soak_change (changing inputs / routing, 150 reps) $(date -u +%T)"
    python3 $R/lab/soak_change.py $C 150 > $G/soak_change.log 2>&1; echo "rc=$?"
    grep -E "^shape|guards|SOAK|FAIL|Error|o1\]" $G/soak_change.log | cut -c1-200
    grep -q "^SOAK ALL OK" $G/soak.log && grep -q "^CHANGE SOAK ALL OK" $G/soak_change.log && echo "SOAKS OK" >> $G/gate.log
    grep -q "SOAKS OK" $G/gate.log && echo "SOAKS OK" || echo "SOAKS FAILED" ;;
  spans) NSYS=$(command -v nsys); tags=(); i=0   # v2bw4 / O1 base / rw / v2bw4, one session, all 12 scored shapes
    for V2 in $B $OB $C $B; do
      i=$((i+1)); tag=rw${BV}_${i}_$(basename $V2 .py)
      $NSYS profile -t cuda --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop \
        --force-overwrite true -o $F/${tag}_nsys python3 $R/lab/fusion_driver.py $V2 $F/${tag}_nsys nsys 20 > $F/${tag}_nsys.log 2>&1
      echo "$tag rc=$? $(grep -E 'OUTPUT CHECK' $F/${tag}_nsys.log | head -1) bad: $(grep -c 'ok=False' $F/${tag}_nsys.log) $(grep -E 'o1\]' $F/${tag}_nsys.log | head -1)"
      $NSYS stats --report cuda_gpu_trace --format csv --force-export true -o $F/${tag}_nsys $F/${tag}_nsys.nsys-rep > /dev/null 2>&1
      rm -f $F/${tag}_nsys.sqlite; tags+=($tag)
    done
    python3 $R/lab/ablate_compare.py $F "${tags[@]}" 2>&1 | tail -18
    for t in "${tags[@]}"; do echo "== $t"; python3 $R/lab/fusion_analyze.py $F $t 2>&1 | grep -A15 "^| shape | span" | grep -E "decode|verify" | head -12; done ;;
  ab) OUT=$V/results/ab_rw_$BV; mkdir -p $OUT/aa $OUT/ab   # 6 blocks, order-alternating, A/A = a renamed copy of v2bw4
    python3 $R/lab/ab_block.py $B $AA /tmp/rw_warm_aa.json AB 2 2>&1 | grep -E "^prepare|o1\]|Error" | head -4   # warm
    python3 $R/lab/ab_block.py $B $C /tmp/rw_warm_ab.json AB 2 2>&1 | grep -E "^prepare|o1\]|Error" | head -4
    for i in 1 2 3 4 5 6; do
      if (( i % 2 )); then ord=AB; else ord=BA; fi
      python3 $R/lab/ab_block.py $B $AA $OUT/aa/block_$i.json $ord 40 2>&1 | grep -E "^prepare|BAD|BLOCK DONE|Error" || echo "aa block $i FAILED"
      python3 $R/lab/ab_block.py $B $C $OUT/ab/block_$i.json $ord 40 2>&1 | grep -E "^prepare|BAD|BLOCK DONE|Error" || echo "ab block $i FAILED"
    done
    echo "===== rw_$BV vs v2bw4"
    python3 $R/lab/merge_ab.py $OUT/ab $OUT/aa > $OUT/ab.json && python3 dev/tools/abstat.py $OUT/ab.json --json $OUT/verdict.json 2>&1 | tail -18
    mkdir -p h200/results/rw_${BV}_ab && cp -a $OUT/. h200/results/rw_${BV}_ab/ ;;
esac
echo "RW JOB $1 DONE"
