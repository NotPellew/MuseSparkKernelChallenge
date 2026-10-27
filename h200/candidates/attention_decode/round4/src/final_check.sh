#!/usr/bin/env bash
# Local pre-launch validation of a frozen r4 candidate: judge tests + scored + nearby (eager + graph replays), judge-like
# replays of its own routes (30 on nearby shapes, 120 on the B1 full / scored WV / push routes), WV emulation suite.
# usage: r4/final_check.sh <cand.py>
set -u
cd "$(dirname "$0")/.."
C=$1
export CUDA_HOME=/usr/local/cuda-13.4 PATH=/usr/local/cuda-13.4/bin:$PATH
R="../../dev/gpurun ../../.venv-judge/bin/python"
$R harness_ad.py "$C" --set all --graph 2>&1 | grep -E "FAIL|ALL OK|SOME|\[table\]"
$R r4/stress_route.py "$C" 30 2>&1 | grep -E "FAIL|ALL OK|SOME"
$R r4/stress_route.py "$C" 120 \
  "batch 1, ctx 80000, heads tp8, layer full, page 1, dist coherent" \
  "batch 1, ctx 80000, heads tp8, layer full, page 1, q_len 8, dist coherent" \
  "batch 1, ctx 80000, heads tp8, layer sliding, page 1, dist soft" \
  "batch 1, ctx 80000, heads tp8, layer sliding, page 1, q_len 8, dist soft" \
  "batch 16, ctx 80000, heads tp8, layer sliding, page 1, spread agentic, dist soft" \
  "batch 16, ctx 80000, heads tp8, layer sliding, page 1, spread agentic, q_len 8, dist soft" \
  "batch 32, ctx 80000, heads tp8, layer sliding, page 1, spread agentic, q_len 8, dist soft" \
  "batch 16, ctx 80000, heads tp8, layer full, page 1, spread agentic, q_len 8, dist coherent" \
  "batch 16, ctx 1250, heads tp8, layer sliding, page 1, q_len 8, dist soft" 2>&1 | grep -E "FAIL|ALL OK|SOME|PASS" | cut -c1-160
