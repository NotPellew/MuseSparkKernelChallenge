#!/bin/bash
# MoE hard5 elect.sync A/B versus hard5. No set -e. Labs only. Does not exact-check.
# Queued as: bash problems/moe_w4a16/rebase/lab/run_h5_elect.sh
cd "$(dirname "$0")/../../../.."
date -u
echo "H5_ELECT_START $(date -u +%FT%TZ)"
python3 -u problems/moe_w4a16/rebase/lab/h5_elect.py
gen=$?
echo "GEN_RC:$gen"
if [ "$gen" != 0 ]; then exit "$gen"; fi
md5sum problems/moe_w4a16/rebase/cand_vj_hard5.py problems/moe_w4a16/rebase/lab/h5elect/elect.py

mkdir -p problems/moe_w4a16/rebase/ab_hard5/elect
unset AB_A_PATH AB_B_PATH AB_AA_OLD AB_AA_NEW
export AB_A_PATH="$PWD/problems/moe_w4a16/rebase/cand_vj_hard5.py"
export AB_B_PATH="$PWD/problems/moe_w4a16/rebase/lab/h5elect/elect.py"
export AB_AA_OLD="okc_moe_w4a16_v216h5_"
export AB_AA_NEW="okc_moe_w4a16_v216h5aa_"
python3 -u dev/tools/vj_ab.py run moe --blocks 5 --reps 24 --out problems/moe_w4a16/rebase/ab_hard5/elect/elect_vs_hard5.json
ab=$?
echo "AB_RC:$ab"
unset AB_A_PATH AB_B_PATH AB_AA_OLD AB_AA_NEW
echo "H5_ELECT_END $(date -u +%FT%TZ)"
date -u
exit "$ab"
