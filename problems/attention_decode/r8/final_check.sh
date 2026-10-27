#!/usr/bin/env bash
# Local pre-launch validation of a frozen r8 candidate (WV8 on full verify B16/B32): judge tests + scored + nearby
# (eager + graph replays), judge-like replays of its own routes (30 on the default nearby list, 120 on the WV8 routes
# and their neighbours incl. kv_scale 1/64, ctx 70K/100K, page 16), WV8 emulation path locally.
# usage: r8/final_check.sh <cand.py>
set -u
cd "$(dirname "$0")/.."
C=$1
export CUDA_HOME=/usr/local/cuda-13.4 PATH=/usr/local/cuda-13.4/bin:$PATH
R="../../dev/gpurun ../../.venv-judge/bin/python"
$R harness_ad.py "$C" --set all --graph 2>&1 | grep -E "FAIL|ALL OK|SOME|\[table\]"
$R r4/stress_route.py "$C" 30 2>&1 | grep -E "FAIL|ALL OK|SOME"
$R r4/stress_route.py "$C" 120 \
  "batch 16, ctx 80000, heads tp8, layer full, page 1, spread agentic, q_len 8, dist coherent" \
  "batch 32, ctx 80000, heads tp8, layer full, page 1, spread agentic, q_len 8, dist coherent" \
  "batch 16, ctx 80000, heads tp8, layer full, page 1, spread agentic, q_len 8, dist soft, kv_scale 0.015625" \
  "batch 32, ctx 70000, heads tp8, layer full, page 1, spread agentic, q_len 8, dist edges" \
  "batch 16, ctx 95000, heads tp8, layer full, page 1, spread agentic, q_len 8, dist normal" \
  "batch 16, ctx 80000, heads tp8, layer full, page 16, spread agentic, q_len 8, dist coherent" \
  "batch 1, ctx 80000, heads tp8, layer full, page 1, q_len 8, dist coherent" \
  "batch 1, ctx 100000, heads tp8, layer full, page 1, q_len 8, dist edges" \
  "batch 1, ctx 80000, heads tp8, layer sliding, page 1, q_len 8, dist soft" \
  "batch 1, ctx 3000, heads tp8, layer sliding, page 1, q_len 8, dist edges, kv_scale 0.015625" \
  "batch 1, ctx 2100, heads tp8, layer sliding, page 1, q_len 8, dist soft" 2>&1 | grep -E "FAIL|ALL OK|SOME|PASS" | cut -c1-200
