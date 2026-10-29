#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
CAND="$PWD/problems/moe_w4a16/push/cand_mp1.py"
mkdir -p problems/moe_w4a16/push/results
python3 -u problems/moe_w4a16/rebase/soak_change.py "$CAND"
python3 -u problems/moe_w4a16/rebase/gate_m385.py "$CAND"
compute-sanitizer --tool synccheck --print-limit 40 --kernel-name regex=moe_fused \
  python3 -u problems/moe_w4a16/rebase/vj_sync.py "$CAND" \
  > problems/moe_w4a16/push/results/mp1_sync.log 2>&1
python3 -u problems/moe_w4a16/rebase/vj_sync.py --sync-log problems/moe_w4a16/push/results/mp1_sync.log
