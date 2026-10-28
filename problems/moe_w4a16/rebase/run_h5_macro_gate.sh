#!/bin/bash
# MoE hard5 macro gate. No set -e. No twin. A/B is versus the base.
# Queued as: bash problems/moe_w4a16/rebase/run_h5_macro_gate.sh
cd "$(dirname "$0")/../../.."
date -u
echo "H5MACRO_GATE_START $(date -u +%FT%TZ)"

python3 -u problems/moe_w4a16/rebase/soak_change.py problems/moe_w4a16/rebase/cand_vj_hard5.py
echo "SOAK_RC:$?"
python3 -u problems/moe_w4a16/rebase/gate_m385.py problems/moe_w4a16/rebase/cand_vj_hard5.py
echo "M385_RC:$?"

mkdir -p /tmp
compute-sanitizer --tool synccheck --print-limit 40 --kernel-name regex=moe_fused \
  python3 -u problems/moe_w4a16/rebase/vj_sync.py problems/moe_w4a16/rebase/cand_vj_hard5.py \
  > /tmp/moe_h5macro_sync.log 2>&1
echo "SYNC_SAN_RC:$?"
python3 -u problems/moe_w4a16/rebase/vj_sync.py --sync-log /tmp/moe_h5macro_sync.log
echo "SYNC_RC:$?"

mkdir -p problems/moe_w4a16/rebase/ab_hard5
unset AB_A_PATH AB_B_PATH AB_AA_OLD AB_AA_NEW
export AB_B_PATH="$PWD/problems/moe_w4a16/rebase/cand_vj_hard5.py"
python3 -u dev/tools/vj_ab.py run moe --blocks 5 --reps 24 --out problems/moe_w4a16/rebase/ab_hard5/h5macro_vs_base.json
echo "AB_BASE_RC:$?"
unset AB_A_PATH AB_B_PATH AB_AA_OLD AB_AA_NEW

echo "H5MACRO_GATE_END $(date -u +%FT%TZ)"
date -u
