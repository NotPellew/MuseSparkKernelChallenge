#!/usr/bin/env bash
# LAB repro of the stack8b submit failure (29d5090c35d64521), ONE job (box, judge image). From the repo root:
#   bash problems/decode_layer/stack/repro/repro_jobs.sh
# v1 = stack8b with O1 forced off (the judge run's path); v2 = v1 with rw8 only when O1 is on (= v2bw4's O1-off path).
set -uo pipefail
P=problems/decode_layer/stack/repro; L=problems/decode_layer; R=$L/rebase
D=${TORCH_EXTENSIONS_DIR:-/okc_cache/torch_ext}
for d in $P/ext_cache/*/ $L/stack/ext_cache/*/ $L/v2b_t16/ext_cache/*/ $L/o1_nobarrier/ext_cache/*/ $L/np2rr_v2b/ext_cache/*/; do
  n=$(basename $d); [ -d $D/$n ] || { cp -a $d $D/$n && rm -f $D/$n/lock && echo "installed $n"; }
done
md5sum $P/v1_o1off.py $P/v2_o1off_norw.py $P/repro_soak.py
G=h200/results/repro_s8b; mkdir -p $G
echo "== v1 (O1 off = the judge path): judge-like repro soak, 3000 reps x 4 shapes $(date -u +%T)"
timeout 1500 python3 $P/repro_soak.py $P/v1_o1off.py 3000 > $G/v1_soak.log 2>&1; echo "rc=$?"; grep -E "prepare|shape|REPRO|FAILS|Error" $G/v1_soak.log | cut -c1-230
echo "== v2 (O1 off, rw8 only with O1 on): same soak $(date -u +%T)"
timeout 1500 python3 $P/repro_soak.py $P/v2_o1off_norw.py 3000 > $G/v2_soak.log 2>&1; echo "rc=$?"; grep -E "prepare|shape|REPRO|FAILS|Error" $G/v2_soak.log | cut -c1-230
echo "== v1 gate_vj (O1 off) $(date -u +%T)"
python3 $R/gate_vj.py $P/v1_o1off.py > $G/v1_gate.log 2>&1; echo "rc=$?"; grep -E "o1\]|np2rr\]|guards|GATE|FAIL|BAD|Error" $G/v1_gate.log | tail -8
SC="batch 1, ctx 8000, layer sliding, page 1, dist soft;batch 3, ctx 8000, layer sliding, page 1, spread agentic;batch 1, ctx 8000, layer full, page 1, q_len 8, dist soft;batch 8, ctx 8000, layer full, page 1, spread agentic"
for tool in synccheck racecheck; do
  echo "== v1 $tool kns=sk2_kernel $(date -u +%T)"
  timeout 600 compute-sanitizer --tool $tool --print-limit 20 --kernel-name kns=sk2_kernel python3 $L/np2rr_v2b/san_w4.py $P/v1_o1off.py "$SC" > $G/v1_$tool.log 2>&1
  echo "rc=$? $(grep -c '^PASS rr=True' $G/v1_$tool.log) PASS-with-RR $(grep -cE '^(FAIL|ERROR)' $G/v1_$tool.log) FAIL"
  grep -E "SAN |ERROR SUMMARY|RACECHECK SUMMARY|hazard|error detected|Barrier|Program hit" $G/v1_$tool.log | sort | uniq -c | head -10
done
echo "REPRO JOB DONE"
