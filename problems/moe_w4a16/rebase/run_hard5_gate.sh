#!/bin/bash
# MoE hard5 gate plus the no-fence twin A/B. No set -e.
# Queued as: bash problems/moe_w4a16/rebase/run_hard5_gate.sh
cd "$(dirname "$0")/../../.."
date -u
echo "HARD5_GATE_START $(date -u +%FT%TZ)"

python3 -u problems/moe_w4a16/rebase/soak_change.py problems/moe_w4a16/rebase/cand_vj_hard5.py
echo "SOAK_RC:$?"
python3 -u problems/moe_w4a16/rebase/gate_m385.py problems/moe_w4a16/rebase/cand_vj_hard5.py
echo "M385_RC:$?"

mkdir -p /tmp
compute-sanitizer --tool synccheck --print-limit 40 --kernel-name regex=moe_fused \
  python3 -u problems/moe_w4a16/rebase/vj_sync.py problems/moe_w4a16/rebase/cand_vj_hard5.py \
  > /tmp/moe_hard5_sync.log 2>&1
echo "SYNC_SAN_RC:$?"
python3 -u problems/moe_w4a16/rebase/vj_sync.py --sync-log /tmp/moe_hard5_sync.log
echo "SYNC_RC:$?"

unset AB_A_PATH AB_B_PATH AB_AA_OLD AB_AA_NEW
export AB_B_PATH="$PWD/problems/moe_w4a16/rebase/cand_vj_hard5.py"
python3 -u dev/tools/vj_ab.py run moe --blocks 5 --reps 24 --out problems/moe_w4a16/rebase/ab_hard5/h5_vs_base.json
echo "AB_BASE_RC:$?"

unset AB_A_PATH AB_B_PATH AB_AA_OLD AB_AA_NEW
export AB_A_PATH="$PWD/problems/moe_w4a16/rebase/cand_vj_hard5.py"
export AB_B_PATH="$PWD/problems/moe_w4a16/rebase/cand_vj_h5_nofence.py"
export AB_AA_OLD="okc_moe_w4a16_v216h5_"
export AB_AA_NEW="okc_moe_w4a16_v216h5aa_"
python3 -u dev/tools/vj_ab.py run moe --blocks 5 --reps 24 --out problems/moe_w4a16/rebase/ab_hard5/h5_nofence.json
echo "AB_NF_RC:$?"
unset AB_A_PATH AB_B_PATH AB_AA_OLD AB_AA_NEW

echo "HARD5_GATE_END $(date -u +%FT%TZ)"
date -u
