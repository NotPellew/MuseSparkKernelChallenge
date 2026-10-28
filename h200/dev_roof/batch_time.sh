#!/usr/bin/env bash
# Graph-replay timing sweep for the roof report. One process for a problem's scored shapes.
#   bash h200/dev_roof/batch_time.sh moe|attn [indices] [tag]
set -uo pipefail
H200="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$H200/.." || exit 1
PY="${PY:-python3}"
WHICH="${1:-moe}"; IDX="${2:-}"; TAG="${3:-a}"
OUT="h200/results/dev_roof/time"
mkdir -p "$OUT"
case "$WHICH" in
  moe)  PROB="muse_moe_w4a16"; CAND="problems/moe_w4a16/rebase/cand_vj_hard3.py"; IDX="${IDX:-0,1,2,3,4,5}" ;;
  attn) PROB="muse_attention_decode"; CAND="problems/attention_decode/rebase/cand_vj_hard3.py"; IDX="${IDX:-0,1,2,3,4,5,6,7,8,9,10,11}" ;;
  *) echo "batch_time: which must be moe|attn"; exit 2 ;;
esac
echo "batch_time: $WHICH $CAND indices $IDX tag $TAG"
"$PY" h200/dev_roof/roof_time.py "$CAND" --problem "$PROB" --indices "$IDX" --reps 21 \
      --out "$OUT/${WHICH}_${TAG}.json"
rc=$?
echo "batch_time: rc=$rc"
exit $rc
