#!/usr/bin/env bash
# rw (item A) sanitizers (box, judge image) = o1_san.sh (0576, reviewed) with only cand_o1c.py / o1c_gate changed = job 0570 (np2rr_v2b/v2b_jobs.sh sanw4) with only the candidate (cand_o1.py) and the
# cases (T 1 / 2 / 3 / 5 / 8) changed (KernelLab pre-approved, mailbox 0916). Runs only after a passing O1 gate.
#   bash problems/decode_layer/o1_nobarrier/rw_san.sh (v2b_t16)
set -uo pipefail
O=problems/decode_layer/o1_nobarrier; V=problems/decode_layer/np2rr_v2b; W=problems/decode_layer/v2b_t16/cand_rw_o1c.py; G=h200/results/rw_o1c_gate
D=${TORCH_EXTENSIONS_DIR:-/okc_cache/torch_ext}
for d in problems/decode_layer/v2b_t16/ext_cache/*/ $O/ext_cache/*/ $V/ext_cache/*/; do
  n=$(basename $d); [ -d $D/$n ] || { cp -a $d $D/$n && rm -f $D/$n/lock && echo "installed $n"; }
done
grep -q "GATE ALL OK" $G/gate.log 2>/dev/null && grep -q "\[o1\] O1 on" $G/gate.log && grep -q "SOAKS OK" $G/gate.log && grep -q "\[np2rr\] RR on" $G/gate.log || { echo "o1 gate missing / failed: skipped"; exit 3; }
md5sum $W
    SC="batch 1, ctx 8000, layer sliding, page 1, dist soft;batch 2, ctx 8000, layer full, page 1, spread agentic;batch 3, ctx 8000, layer sliding, page 1, spread agentic;batch 5, ctx 8000, layer full, page 1, spread agentic, dist soft;batch 1, ctx 8000, layer full, page 1, q_len 8, dist soft"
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
md5sum $W
echo "RW SAN DONE"
