#!/usr/bin/env bash
# r10 local gate (run under ONE dev/gpurun): harness all + graph on the merge_t candidate, the lab dry run, judge-like
# stress on the WV9 routes and neighbours, compute-sanitizer on merge_t.
set -u
cd "$(dirname "$0")/.."
export CUDA_HOME=/usr/local/cuda-13.4 PATH=/usr/local/cuda-13.4/bin:$PATH
PY=../../.venv-judge/bin/python
C=${1:-r10/cand_r10_t.py}
LAB=r10/cand_r10_lab3.py  # (2nd arg ignored: lab-3 supersedes lab-1)
echo "== harness all --graph $C"
$PY harness_ad.py "$C" --set all --graph 2>&1 | grep -E "FAIL|ALL OK|SOME|\[table\]|\[m1\]|\[m2\]"
echo "== lab dry run $LAB"
$PY -u r10/run_lab_local.py "$LAB" 2 2>&1 | grep -E "LAB10|import|Error|error" | cut -c1-600
echo "== stress"
$PY r4/stress_route.py "$C" 40 \
  "batch 16, ctx 80000, heads tp8, layer full, page 1, spread agentic, q_len 8, dist coherent" \
  "batch 32, ctx 80000, heads tp8, layer full, page 1, spread agentic, q_len 8, dist coherent" \
  "batch 16, ctx 64000, heads tp8, layer full, page 1, spread agentic, q_len 8, dist soft, kv_scale 0.015625" \
  "batch 32, ctx 96000, heads tp8, layer full, page 1, spread agentic, q_len 8, dist edges" \
  "batch 16, ctx 20000, heads tp8, layer full, page 1, spread mixed, q_len 8, dist soft" \
  "batch 32, ctx 25000, heads tp8, layer full, page 1, spread mixed, q_len 8, dist coherent" \
  "batch 1, ctx 80000, heads tp8, layer full, page 1, q_len 8, dist coherent" \
  "batch 1, ctx 20000, heads tp8, layer full, page 1, spread mixed, q_len 8, dist soft" 2>&1 | grep -E "FAIL|ALL OK|SOME|PASS" | cut -c1-200
echo "== sanitizer memcheck / synccheck / racecheck (merge_t)"
for tool in memcheck synccheck racecheck; do
  compute-sanitizer --tool $tool --kernel-name kns=merge_t $PY r10/san_mt.py "$C" 2>&1 | grep -E "ERROR SUMMARY|RACECHECK SUMMARY|done|Error" | head -3
done
echo "== local_all done"
