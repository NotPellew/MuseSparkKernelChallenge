#!/usr/bin/env bash
set -euo pipefail
R=problems/decode_layer
N=$R/nearby
A=$R/baseline.py
B=$R/rebase/cand_vj_np2w.py
OUT=$N/results
mkdir -p "$OUT/ab" "$OUT/profile"

echo "== candidate hashes"
md5sum "$A" "$B"
echo "== SGLang / np2w paired nearby A/B"
for i in 1 2 3 4; do
    if (( i % 2 )); then order=AB; else order=BA; fi
    echo "== block $i $order"
    timeout 900 python3 "$N/ab_nearby.py" "$A" "$B" "$OUT/ab/block_$i.json" "$order" 40
 done
timeout 120 python3 "$N/summarize_ab.py" "$OUT/ab" | tee "$OUT/ab_summary.md"

echo "== np2w nsys T=32/33 sliding+full"
NSYS=${OKC_NSYS:-$(command -v nsys)}
timeout 900 "$NSYS" profile -t cuda,nvtx --cuda-graph-trace=node \
    --capture-range=cudaProfilerApi --capture-range-end=stop --force-overwrite true \
    -o "$OUT/profile/np2w_t32_33_nsys" \
    python3 "$N/profile_driver.py" "$B" "$OUT/profile/np2w_t32_33_nsys" nsys 20 \
    > "$OUT/profile/np2w_t32_33_nsys.log" 2>&1
timeout 300 "$NSYS" stats --report cuda_gpu_trace --format csv --force-export true \
    -o "$OUT/profile/np2w_t32_33_nsys" "$OUT/profile/np2w_t32_33_nsys.nsys-rep" \
    > "$OUT/profile/np2w_t32_33_stats.log" 2>&1
timeout 120 python3 "$R/rebase/lab/fusion_analyze.py" "$OUT/profile" np2w_t32_33 \
    --md "$OUT/profile/spans.md" > "$OUT/profile/analyze.log" 2>&1

echo "NEARBY STEP1 DONE"
