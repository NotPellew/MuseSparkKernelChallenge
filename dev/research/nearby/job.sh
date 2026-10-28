#!/usr/bin/env bash
# Nearby-shape baseline for the decode base (np2w = np2b + WAR fix), KernelLab list 28j (orchestrator + KernelLab agreed).
# Correctness + graph safety on the 7 built-in nearby cases + 11 T-edge additions, plus CUPTI spans (sanity only) for
# discontinuities at the candidate's T switches; the scored shapes run in the same session as the speed reference.
set -uo pipefail
R=problems/decode_layer; C=${1:-$R/rebase/cand_vj_np2w.py}
ADD="batch 33, ctx 80000, layer sliding, page 1, spread agentic, dist soft;batch 32, ctx 40000, layer full, page 1, spread agentic, dist soft;batch 8, ctx 80000, layer full, page 1, q_len 8, dist soft;batch 9, ctx 60000, layer sliding, page 1, q_len 8, spread agentic, dist soft;batch 40, ctx 20000, layer sliding, page 1, q_len 8, spread agentic, dist soft;batch 5, ctx 80000, layer full, page 1, spread agentic, dist soft;batch 9, ctx 80000, layer sliding, page 1, spread agentic, dist soft;batch 17, ctx 80000, layer full, page 1, spread agentic, dist soft;batch 1, ctx 80000, layer full, page 64, dist soft;batch 1, ctx 80000, layer sliding, page 1, kv_scale 0.015625, dist soft;batch 16, ctx 120000, layer full, page 1, spread agentic, dist soft"
echo "== candidate $C $(md5sum $C | cut -c1-8)"
echo "== nearby (built-in 7)"; timeout 1200 python3 $R/local_check.py $C --cases nearby --graph --time 2>&1 | grep -vE "^\s*$" | tail -40
echo "== additions (11, KernelLab 28j)"; timeout 1200 python3 $R/local_check.py $C --cases "$ADD" --graph --time 2>&1 | grep -vE "^\s*$" | tail -50
echo "== scored (same session, speed reference)"; timeout 1200 python3 $R/local_check.py $C --cases scored --time 2>&1 | grep -vE "^\s*$" | tail -30
echo "NEARBY DONE"
