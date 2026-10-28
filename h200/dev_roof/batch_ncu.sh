#!/usr/bin/env bash
# NCU sweep for the roof report: per shape, h200/ncu.sh's fast metric set (per kernel node of the graph) plus the
# whole-replay graph totals. Batched so the shared queue sees one job per problem.
#   bash h200/dev_roof/batch_ncu.sh moe|attn [indices] [count]
set -uo pipefail
H200="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$H200/.." || exit 1
WHICH="${1:-moe}"; LIST="${2:-}"; COUNT="${3:-3}"
OUT="h200/results/dev_roof/ncu"
mkdir -p "$OUT"
case "$WHICH" in
  moe) PROB="muse_moe_w4a16"; CAND="problems/moe_w4a16/rebase/cand_vj_hard3.py"; LIST="${LIST:-0 1 2 3 4 5}" ;;
  attn) PROB="muse_attention_decode"; CAND="problems/attention_decode/rebase/cand_vj_hard3.py"; LIST="${LIST:-0 1 2 3 4 5 6 7 8 9 10 11}" ;;
  *) echo "batch_ncu: which must be moe|attn"; exit 2 ;;
esac
rc_all=0
for i in $LIST; do
  echo "=== batch_ncu: $WHICH index $i (count $COUNT) $(date -u +%H:%M:%S)"
  bash h200/ncu.sh --cand "$CAND" --problem "$PROB" --index "$i" --set fast --count "$COUNT" \
       --out "$OUT" --name "${WHICH}_i${i}" || rc_all=$?
done
echo "=== batch_ncu: $WHICH done rc=$rc_all $(date -u +%H:%M:%S)"
ls -la "$OUT" | grep "${WHICH}_i" | tail -40
exit $rc_all
