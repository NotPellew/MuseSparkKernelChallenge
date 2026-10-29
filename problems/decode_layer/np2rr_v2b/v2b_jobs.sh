#!/usr/bin/env bash
# np2rr v2b validation on the H200 dev box (judge image). From the repo root:
#   bash problems/decode_layer/np2rr_v2b/v2b_jobs.sh gate|spans|ab|spans2|ab2|gatew4|abnp2b|sanw4
# Every mode first installs the locally built extension dirs (ext_cache/, judge-image builds) if missing.
set -uo pipefail
V=problems/decode_layer/np2rr_v2b; R=problems/decode_layer/rebase; F=$R/lab/results/fusion
C=$V/cand_v2b.py; B=problems/decode_layer/gemm_largeT/cand_gld_hw2.py; AA=$V/v_aa_gldhw2.py
D=${TORCH_EXTENSIONS_DIR:-/okc_cache/torch_ext}
for d in $V/ext_cache/*/; do n=$(basename $d); [ -d $D/$n ] || { cp -a $d $D/$n && rm -f $D/$n/lock && echo "installed $n"; }; done
md5sum $C $B $AA $V/cand_v2b8.py $V/cand_v2bw4.py 2>/dev/null
case $1 in
  gate) python3 $R/gate_vj.py $C 2>&1 | grep -E "np2rr\]|glt\]|gld\]|np2\]|guards|GATE|FAIL|BAD|Error|error" | tail -16 ;;
  spans) NSYS=$(command -v nsys); tags=(); i=0
    for V2 in $B $C $B; do
      i=$((i+1)); tag=v2b_${i}_$(basename $V2 .py)
      $NSYS profile -t cuda --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop \
        --force-overwrite true -o $F/${tag}_nsys python3 $R/lab/fusion_driver.py $V2 $F/${tag}_nsys nsys 20 > $F/${tag}_nsys.log 2>&1
      echo "$tag rc=$? $(grep -E 'OUTPUT CHECK' $F/${tag}_nsys.log | head -1) bad: $(grep -c 'ok=False' $F/${tag}_nsys.log) $(grep -E 'np2rr\]' $F/${tag}_nsys.log | head -1)"
      $NSYS stats --report cuda_gpu_trace --format csv --force-export true -o $F/${tag}_nsys $F/${tag}_nsys.nsys-rep > /dev/null 2>&1
      rm -f $F/${tag}_nsys.sqlite; tags+=($tag)
    done
    python3 $R/lab/ablate_compare.py $F "${tags[@]}" 2>&1 | tail -18
    for t in "${tags[@]}"; do echo "== $t"; python3 $R/lab/fusion_analyze.py $F $t 2>&1 | grep -A15 "^| shape | span" | grep -E "decode|verify" | head -12; done ;;
  spans2) NSYS=$(command -v nsys); tags=(); i=0   # 0562 follow-ups: v2b8 (rr at T <= 8) and v2bw4 (4 routing warps)
    for V2 in $B $V/cand_v2b8.py $V/cand_v2bw4.py $B; do
      i=$((i+1)); tag=v2c_${i}_$(basename $V2 .py)
      $NSYS profile -t cuda --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop \
        --force-overwrite true -o $F/${tag}_nsys python3 $R/lab/fusion_driver.py $V2 $F/${tag}_nsys nsys 20 > $F/${tag}_nsys.log 2>&1
      echo "$tag rc=$? $(grep -E 'OUTPUT CHECK' $F/${tag}_nsys.log | head -1) bad: $(grep -c 'ok=False' $F/${tag}_nsys.log) $(grep -E 'np2rr\]' $F/${tag}_nsys.log | head -1)"
      $NSYS stats --report cuda_gpu_trace --format csv --force-export true -o $F/${tag}_nsys $F/${tag}_nsys.nsys-rep > /dev/null 2>&1
      rm -f $F/${tag}_nsys.sqlite; tags+=($tag)
    done
    python3 $R/lab/ablate_compare.py $F "${tags[@]}" 2>&1 | tail -18
    for t in "${tags[@]}"; do echo "== $t"; python3 $R/lab/fusion_analyze.py $F $t 2>&1 | grep -A15 "^| shape | span" | grep -E "decode (1|16)|verify 1 " | head -6; done ;;
  ab2) OUT=$V/results/ab2; mkdir -p $OUT/aa $OUT/v2b8 $OUT/v2bw4   # shared A/A, both follow-ups
    for i in 1 2 3 4 5 6; do
      if (( i % 2 )); then ord=AB; else ord=BA; fi
      python3 $R/lab/ab_block.py $B $AA $OUT/aa/block_$i.json $ord 40 2>&1 | grep -E "BAD|BLOCK DONE|Error" || echo "aa block $i FAILED"
      for n in v2b8 v2bw4; do
        python3 $R/lab/ab_block.py $B $V/cand_$n.py $OUT/$n/block_$i.json $ord 40 2>&1 | grep -E "BAD|BLOCK DONE|Error" || echo "$n block $i FAILED"
      done
    done
    for n in v2b8 v2bw4; do echo "===== $n vs gld_hw2"; python3 $R/lab/merge_ab.py $OUT/$n $OUT/aa > $OUT/$n.json && python3 dev/tools/abstat.py $OUT/$n.json --json $OUT/$n.verdict.json 2>&1 | tail -18; done ;;
  gatew4) W=$V/cand_v2bw4.py; G=h200/results/v2bw4_gate; mkdir -p $G   # promotion gate of cand_v2bw4.py (7e60888d)
    echo "== gate_vj (tests, scored, nearby, extra; eager + graph) $(date -u +%T)"
    python3 $R/gate_vj.py $W > $G/gate.log 2>&1; echo "rc=$?"
    grep -E "np2rr\]|glt\]|gld\]|np2\]|guards|GATE|FAIL|BAD|Error|error" $G/gate.log | tail -16
    echo "== soak_vj (300 reps, interleaved T, guards) $(date -u +%T)"
    SOAK_REPS=300 python3 $R/soak_vj.py $W > $G/soak.log 2>&1; echo "rc=$?"
    grep -E "^shape|interleaved|guards|SOAK|FAIL|Error" $G/soak.log | cut -c1-200
    echo "== soak_change (changing inputs / routing, 150 reps) $(date -u +%T)"
    python3 $R/lab/soak_change.py $W 150 > $G/soak_change.log 2>&1; echo "rc=$?"
    grep -E "^shape|guards|SOAK|FAIL|Error" $G/soak_change.log | cut -c1-200
    # sanitizers: whole eager kernel_fn (incl. the RR prologue fed by real sk2f slots) at T 1 / 8 / 12 / 16, only the
    # changed kernels instrumented; each call capped at 900 s (0455's unfiltered whole-kernel_fn memcheck hung)
    SC="batch 1, ctx 8000, layer sliding, page 1, dist soft;batch 1, ctx 8000, layer full, page 1, q_len 8, dist soft;batch 8, ctx 8000, layer full, page 1, spread agentic;batch 12, ctx 8000, layer sliding, page 1, spread agentic;batch 16, ctx 8000, layer full, page 1, spread agentic, dist soft;batch 2, ctx 8000, layer sliding, page 1, q_len 8"
    for k in sk2f moe_fused; do for tool in memcheck synccheck; do
      echo "== $tool kns=$k $(date -u +%T)"
      timeout 900 compute-sanitizer --tool $tool --print-limit 20 --kernel-name kns=$k python3 problems/decode_layer/local_check.py $W --cases "$SC" > $G/san_${tool}_$k.log 2>&1
      echo "rc=$? $(grep -c '^PASS' $G/san_${tool}_$k.log) PASS $(grep -cE '^(FAIL|ERROR)' $G/san_${tool}_$k.log) FAIL"
      grep -E "ERROR SUMMARY|error detected|Invalid|Barrier|Program hit|np2rr\]" $G/san_${tool}_$k.log | sort | uniq -c | head -8
    done; done
    md5sum $W ;;
  sanw4) W=$V/cand_v2bw4.py; G=h200/results/v2bw4_gate; mkdir -p $G   # 0567 fix: the device kernel is sk2_kernel (sk2f = host launcher)
    SC="batch 1, ctx 8000, layer sliding, page 1, dist soft;batch 1, ctx 8000, layer full, page 1, q_len 8, dist soft;batch 8, ctx 8000, layer full, page 1, spread agentic;batch 12, ctx 8000, layer sliding, page 1, spread agentic;batch 16, ctx 8000, layer full, page 1, spread agentic, dist soft;batch 2, ctx 8000, layer sliding, page 1, q_len 8"
    # 1. which kernels the eager run launches (no sanitizer): sk2_kernel block sizes (544 = fused + 4 routing warps),
    #    _route_split count (0 expected: only the cases are captured, all T <= 16; _route_split's grid = T)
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
    for key in ("sk2_kernel", "route_split", "moe_fused"):
        if key in n:
            c[(key, r.get("BlkX"), r.get("GrdX"))] += 1
for k, v in sorted(c.items()):
    print("launches", v, "kernel", k[0], "block", k[1], "grid", k[2])
PY
    rm -f $G/census.sqlite
    # 2. sanitizers through the light driver san_w4.py (0567's full prepare under the sanitizer hit 900 s), 360 s each
    for k in sk2_kernel moe_fused; do for tool in synccheck memcheck; do
      echo "== $tool kns=$k $(date -u +%T)"
      timeout 360 compute-sanitizer --tool $tool --print-limit 20 --kernel-name kns=$k python3 $V/san_w4.py $W "$SC" > $G/san2_${tool}_$k.log 2>&1
      echo "rc=$? $(grep -c '^PASS rr=True' $G/san2_${tool}_$k.log) PASS-with-RR $(grep -c '^PASS' $G/san2_${tool}_$k.log) PASS $(grep -cE '^(FAIL|ERROR)' $G/san2_${tool}_$k.log) FAIL"
      grep -E "SAN |ERROR SUMMARY|error detected|Invalid|Barrier|Program hit|np2rr\]" $G/san2_${tool}_$k.log | sort | uniq -c | head -10
    done; done
    md5sum $W ;;
  abnp2b) A0=$R/cand_vj_np2b.py; AA0=$R/lab/v_aa_np2b.py; W=$V/cand_v2bw4.py; OUT=$V/results/ab_np2b
    mkdir -p $OUT/aa $OUT/ab; md5sum $A0 $AA0 $W   # v2bw4 vs the board file (np2b, job e617b3e2), A/A = np2b copy
    # warm: a throwaway 2-rep block of each pair, so every build is cached before block 1 (deadline-admitted paths)
    python3 $R/lab/ab_block.py $A0 $AA0 /tmp/warm_aa.json AB 2 2>&1 | grep -E "^prepare|np2\]|Error" | head -4
    python3 $R/lab/ab_block.py $A0 $W /tmp/warm_ab.json AB 2 2>&1 | grep -E "^prepare|np2\]|np2rr\]|Error" | head -4
    for i in 1 2 3 4 5 6; do
      if (( i % 2 )); then ord=AB; else ord=BA; fi
      python3 $R/lab/ab_block.py $A0 $AA0 $OUT/aa/block_$i.json $ord 40 2>&1 | grep -E "^prepare|BAD|BLOCK DONE|Error" || echo "aa block $i FAILED"
      python3 $R/lab/ab_block.py $A0 $W $OUT/ab/block_$i.json $ord 40 2>&1 | grep -E "^prepare|BAD|BLOCK DONE|Error" || echo "ab block $i FAILED"
    done
    echo "===== v2bw4 vs np2b (board file)"
    python3 $R/lab/merge_ab.py $OUT/ab $OUT/aa > $OUT/ab.json && python3 dev/tools/abstat.py $OUT/ab.json --json $OUT/verdict.json 2>&1 | tail -18
    mkdir -p h200/results/v2bw4_ab_np2b && cp -a $OUT/. h200/results/v2bw4_ab_np2b/ ;;
  ab) OUT=$V/results/ab; mkdir -p $OUT/aa $OUT/ab
    for i in 1 2 3 4 5 6; do
      if (( i % 2 )); then ord=AB; else ord=BA; fi
      python3 $R/lab/ab_block.py $B $AA $OUT/aa/block_$i.json $ord 40 2>&1 | grep -E "BAD|BLOCK DONE|Error" || echo "aa block $i FAILED"
      python3 $R/lab/ab_block.py $B $C $OUT/ab/block_$i.json $ord 40 2>&1 | grep -E "BAD|BLOCK DONE|Error" || echo "ab block $i FAILED"
    done
    python3 $R/lab/merge_ab.py $OUT/ab $OUT/aa > $OUT/ab.json && python3 dev/tools/abstat.py $OUT/ab.json --json $OUT/verdict.json 2>&1 | tail -22 ;;
esac
echo "V2B JOB $1 DONE"
