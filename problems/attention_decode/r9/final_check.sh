#!/usr/bin/env bash
# Local pre-launch validation of a frozen r9 candidate (WV9 routes; emulation-equivalent configs on sm_120):
# judge tests + scored + nearby (eager + graph replays), judge-like replays of its own routes (30 on the default nearby
# list, 120 on the WV9 scored routes and their neighbours incl. kv_scale 1/64, ctx 70K/95K/100K, pages 16/64, edges).
# usage: r9/final_check.sh <cand.py>   (run under ONE dev/gpurun)
set -u
cd "$(dirname "$0")/.."
C=$1
export CUDA_HOME=/usr/local/cuda-13.4 PATH=/usr/local/cuda-13.4/bin:$PATH
PY=../../.venv-judge/bin/python
$PY harness_ad.py "$C" --set all --graph 2>&1 | grep -E "FAIL|ALL OK|SOME|\[table\]"
$PY r4/stress_route.py "$C" 30 2>&1 | grep -E "FAIL|ALL OK|SOME"
$PY r4/stress_route.py "$C" 120 \
  "batch 16, ctx 80000, heads tp8, layer full, page 1, spread agentic, q_len 8, dist coherent" \
  "batch 32, ctx 80000, heads tp8, layer full, page 1, spread agentic, q_len 8, dist coherent" \
  "batch 16, ctx 80000, heads tp8, layer full, page 1, spread agentic, q_len 8, dist soft, kv_scale 0.015625" \
  "batch 32, ctx 70000, heads tp8, layer full, page 1, spread agentic, q_len 8, dist edges" \
  "batch 16, ctx 95000, heads tp8, layer full, page 1, spread agentic, q_len 8, dist normal" \
  "batch 16, ctx 80000, heads tp8, layer full, page 16, spread agentic, q_len 8, dist coherent" \
  "batch 16, ctx 80000, heads tp8, layer sliding, page 1, spread agentic, q_len 8, dist soft" \
  "batch 32, ctx 80000, heads tp8, layer sliding, page 1, spread agentic, q_len 8, dist coherent" \
  "batch 16, ctx 80000, heads tp8, layer sliding, page 64, spread agentic, q_len 8, dist edges, kv_scale 0.015625" \
  "batch 1, ctx 80000, heads tp8, layer full, page 1, q_len 8, dist coherent" \
  "batch 1, ctx 100000, heads tp8, layer full, page 1, q_len 8, dist edges" \
  "batch 1, ctx 80000, heads tp8, layer sliding, page 1, q_len 8, dist soft" \
  "batch 1, ctx 3000, heads tp8, layer sliding, page 1, q_len 8, dist edges, kv_scale 0.015625" \
  "batch 16, ctx 80000, heads tp8, layer sliding, page 1, spread agentic, dist soft" \
  "batch 32, ctx 80000, heads tp8, layer sliding, page 1, spread agentic, dist coherent" \
  "batch 1, ctx 80000, heads tp8, layer sliding, page 1, dist soft" \
  "batch 1, ctx 80000, heads tp8, layer full, page 1, dist coherent" 2>&1 | grep -E "FAIL|ALL OK|SOME|PASS" | cut -c1-200
