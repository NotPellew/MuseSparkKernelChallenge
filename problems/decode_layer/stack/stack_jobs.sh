#!/usr/bin/env bash
# The stacked decode candidates on the H200 dev box (judge image). From the repo root:
#   bash problems/decode_layer/stack/stack_jobs.sh gate|spans|ab|san rw8|stack8|fb|s8b
#   rw8    = v2b_t16/cand_rw8_o1c.py               (o1c + rw at <= 8 tokens)
#   stack8 = stack/cand_stack_rw8_o1c_tgfinpf.py   (o1c + rw8 + Grok's TG / FINPF)
#   fb     = stack/cand_stack_o1c_tgfinpf.py       (fallback: o1c + TG / FINPF; A/B only)
#   s8b    = stack/cand_stack8b.py                 (stack8 + Astra's P2 fixes: MoE wgs_split guard, full O1 check)
# spans / ab / san need the candidate's own gate (GATE ALL OK, O1 on, RR on, SOAKS OK); fb's A/B runs without a gate.
set -uo pipefail
L=problems/decode_layer; S=$L/stack; R=$L/rebase; F=$R/lab/results/fusion
B=$L/np2rr_v2b/cand_v2bw4.py; AA=$L/o1_nobarrier/v_aa_v2bw4.py; O1C=$L/o1_nobarrier/cand_o1c.py
K=${2:?candidate key rw8|stack8|fb|s8b}
case $K in
  rw8) C=$L/v2b_t16/cand_rw8_o1c.py ;;
  stack8) C=$S/cand_stack_rw8_o1c_tgfinpf.py ;;
  fb) C=$S/cand_stack_o1c_tgfinpf.py ;;
  s8b) C=$S/cand_stack8b.py ;;
  *) echo "unknown candidate $K"; exit 2 ;;
esac
D=${TORCH_EXTENSIONS_DIR:-/okc_cache/torch_ext}
for d in $S/ext_cache/*/ $L/v2b_t16/ext_cache/*/ $L/o1_nobarrier/ext_cache/*/ $L/np2rr_v2b/ext_cache/*/; do
  n=$(basename $d); [ -d $D/$n ] || { cp -a $d $D/$n && rm -f $D/$n/lock && echo "installed $n"; }
done
md5sum $C $B $AA $O1C 2>/dev/null
G=h200/results/stk_${K}_gate; mkdir -p $G
if [ "$1" != gate ] && ! { [ "$1" = ab ] && [ "$K" = fb ]; }; then
  grep -q "GATE ALL OK" $G/gate.log 2>/dev/null && grep -q "\[o1\] O1 on" $G/gate.log && grep -q "\[np2rr\] RR on" $G/gate.log \
    && grep -q "SOAKS OK" $G/gate.log \
    || { echo "$K gate / soaks missing / failed / O1 or RR off: $1 skipped"; grep -E "o1\]|np2rr\]|GATE|SOAKS" $G/gate.log 2>/dev/null | head -5; exit 3; }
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
  spans) NSYS=$(command -v nsys); tags=(); i=0   # v2bw4 / o1c / candidate / v2bw4, one session, all 12 scored shapes
    for V2 in $B $O1C $C $B; do
      i=$((i+1)); tag=stk${K}_${i}_$(basename $V2 .py)
      $NSYS profile -t cuda --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop \
        --force-overwrite true -o $F/${tag}_nsys python3 $R/lab/fusion_driver.py $V2 $F/${tag}_nsys nsys 20 > $F/${tag}_nsys.log 2>&1
      echo "$tag rc=$? $(grep -E 'OUTPUT CHECK' $F/${tag}_nsys.log | head -1) bad: $(grep -c 'ok=False' $F/${tag}_nsys.log) $(grep -E 'o1\]' $F/${tag}_nsys.log | head -1)"
      $NSYS stats --report cuda_gpu_trace --format csv --force-export true -o $F/${tag}_nsys $F/${tag}_nsys.nsys-rep > /dev/null 2>&1
      rm -f $F/${tag}_nsys.sqlite; tags+=($tag)
    done
    python3 $R/lab/ablate_compare.py $F "${tags[@]}" 2>&1 | tail -18
    for t in "${tags[@]}"; do echo "== $t"; python3 $R/lab/fusion_analyze.py $F $t 2>&1 | grep -A15 "^| shape | span" | grep -E "decode|verify" | head -12; done ;;
  ab) OUT=$S/results/ab_$K; mkdir -p $OUT/aa $OUT/ab   # 6 blocks, order-alternating, A/A = a renamed copy of v2bw4
    python3 $R/lab/ab_block.py $B $AA /tmp/stk_warm_aa.json AB 2 2>&1 | grep -E "^prepare|o1\]|Error" | head -4   # warm
    python3 $R/lab/ab_block.py $B $C /tmp/stk_warm_ab.json AB 2 2>&1 | grep -E "^prepare|o1\]|np2rr\]|Error" | head -4
    for i in 1 2 3 4 5 6; do
      if (( i % 2 )); then ord=AB; else ord=BA; fi
      python3 $R/lab/ab_block.py $B $AA $OUT/aa/block_$i.json $ord 40 2>&1 | grep -E "^prepare|BAD|BLOCK DONE|Error" || echo "aa block $i FAILED"
      python3 $R/lab/ab_block.py $B $C $OUT/ab/block_$i.json $ord 40 2>&1 | grep -E "^prepare|BAD|BLOCK DONE|Error" || echo "ab block $i FAILED"
    done
    echo "===== $K vs v2bw4"
    python3 $R/lab/merge_ab.py $OUT/ab $OUT/aa > $OUT/ab.json && python3 dev/tools/abstat.py $OUT/ab.json --json $OUT/verdict.json 2>&1 | tail -18
    mkdir -p h200/results/stk_${K}_ab && cp -a $OUT/. h200/results/stk_${K}_ab/ ;;
  san)   # = the reviewed o1c / rw sanitizer body (np2rr_v2b/san_w4.py, kns sk2_kernel and moe_fused, 360 s each), with
         # T 12 / 16 added (rw8's 9..16 path, the 16-token routing); moe_fused covers TG / FINPF's TINY build
    V=$L/np2rr_v2b; W=$C
    SC="batch 1, ctx 8000, layer sliding, page 1, dist soft;batch 2, ctx 8000, layer full, page 1, spread agentic;batch 3, ctx 8000, layer sliding, page 1, spread agentic;batch 5, ctx 8000, layer full, page 1, spread agentic, dist soft;batch 1, ctx 8000, layer full, page 1, q_len 8, dist soft;batch 12, ctx 8000, layer sliding, page 1, spread agentic;batch 16, ctx 8000, layer full, page 1, spread agentic, dist soft"
    echo "== nsys launch census (same cases, eager) $(date -u +%T)"
    NSYS=$(command -v nsys)
    timeout 400 $NSYS profile -t cuda --capture-range=cudaProfilerApi --capture-range-end=stop --force-overwrite true -o $G/census python3 $V/san_w4.py $W "$SC" > $G/census.log 2>&1
    echo "rc=$? $(grep -c '^PASS rr=True' $G/census.log) PASS-with-RR $(grep -c '^PASS' $G/census.log) PASS"; grep -E "^(PASS|FAIL)" $G/census.log | cut -c1-90
    $NSYS stats --report cuda_gpu_trace --format csv --force-export true -o $G/census $G/census.nsys-rep > /dev/null 2>&1
    python3 - $G/census_cuda_gpu_trace.csv <<'PY'
import csv, sys, collections
c = collections.Counter()
for r in csv.DictReader(open(sys.argv[1])):
    n = r.get("Name", "")
    for key in ("sk2_kernel", "route_split", "moe_fused", "_boundary1"):
        if key in n:
            c[(key, r.get("BlkX"), r.get("GrdX"))] += 1
for k, v in sorted(c.items()):
    print("launches", v, "kernel", k[0], "block", k[1], "grid", k[2])
PY
    rm -f $G/census.sqlite
    for k in sk2_kernel moe_fused; do for tool in synccheck memcheck; do
      echo "== $tool kns=$k $(date -u +%T)"
      timeout 360 compute-sanitizer --tool $tool --print-limit 20 --kernel-name kns=$k python3 $V/san_w4.py $W "$SC" > $G/san2_${tool}_$k.log 2>&1
      echo "rc=$? $(grep -c '^PASS rr=True' $G/san2_${tool}_$k.log) PASS-with-RR $(grep -c '^PASS' $G/san2_${tool}_$k.log) PASS $(grep -cE '^(FAIL|ERROR)' $G/san2_${tool}_$k.log) FAIL"
      grep -E "SAN |ERROR SUMMARY|error detected|Invalid|Barrier|Program hit|np2rr\]|o1\]" $G/san2_${tool}_$k.log | sort | uniq -c | head -10
    done; done
    md5sum $W ;;
esac
echo "STACK JOB $1 $K DONE"
