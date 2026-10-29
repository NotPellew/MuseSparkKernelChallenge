#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
CAND="$PWD/problems/moe_w4a16/push/cand_mp6.py"
mkdir -p problems/moe_w4a16/push/results
python3 -u problems/moe_w4a16/rebase/gate_m385.py "$CAND" | tee problems/moe_w4a16/push/results/mp6_smoke.log
python3 -u problems/moe_w4a16/rebase/soak_change.py "$CAND" | tee -a problems/moe_w4a16/push/results/mp6_smoke.log
