#!/bin/bash
set -e
cd "$(dirname "$0")/../../.."
CAND="$PWD/problems/moe_w4a16/constant/cand_const_wgsbalance.py"
python3 -u problems/moe_w4a16/rebase/soak_change.py "$CAND"
python3 -u problems/moe_w4a16/rebase/gate_m385.py "$CAND"
compute-sanitizer --tool synccheck --print-limit 40 --kernel-name regex=moe_fused \
  python3 -u problems/moe_w4a16/rebase/vj_sync.py "$CAND" \
  > /tmp/moe_wgsbalance_sync.log 2>&1
python3 -u problems/moe_w4a16/rebase/vj_sync.py --sync-log /tmp/moe_wgsbalance_sync.log
