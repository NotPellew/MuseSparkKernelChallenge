#!/usr/bin/env bash
# Nearby-case timing sweeps (off the board, timing only) for the roof report: the batch curve on each problem, and
# routing skew on the MoE. One job.
#   bash h200/dev_roof/batch_cases.sh
set -uo pipefail
H200="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$H200/.." || exit 1
PY="${PY:-python3}"
OUT="h200/results/dev_roof/time"
mkdir -p "$OUT"
MOE_CASES="bs 2, sharding ep8;bs 4, sharding ep8;bs 12, sharding ep8;bs 24, sharding ep8;bs 64, sharding ep8;bs 96, sharding ep8;bs 192, sharding ep8;bs 300, sharding ep8;bs 512, sharding ep8;bs 1, sharding ep8, dist skewed;bs 128, sharding ep8, dist skewed;bs 256, sharding ep8, dist skewed"
ATTN_CASES="batch 8, ctx 80000, heads tp8, layer sliding, page 1, spread agentic, dist soft;batch 8, ctx 80000, heads tp8, layer full, page 1, spread agentic, dist coherent;batch 24, ctx 60000, heads tp8, layer full, page 1, spread agentic, dist soft;batch 48, ctx 40000, heads tp8, layer full, page 1, spread agentic, dist soft;batch 16, ctx 80000, heads tp8, layer sliding, page 1, q_len 8, spread agentic, dist soft"
echo "=== cases: moe $(date -u +%H:%M:%S)"
"$PY" h200/dev_roof/roof_time.py problems/moe_w4a16/rebase/cand_vj_hard3.py --problem muse_moe_w4a16 \
      --indices none --cases "$MOE_CASES" --reps 15 --out "$OUT/moe_cases.json"
echo "=== cases: attn $(date -u +%H:%M:%S)"
"$PY" h200/dev_roof/roof_time.py problems/attention_decode/rebase/cand_vj_hard3.py --problem muse_attention_decode \
      --indices none --cases "$ATTN_CASES" --reps 15 --out "$OUT/attn_cases.json"
echo "=== cases: done $(date -u +%H:%M:%S)"
