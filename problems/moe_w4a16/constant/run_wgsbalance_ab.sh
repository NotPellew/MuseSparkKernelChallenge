#!/bin/bash
set -e
cd "$(dirname "$0")/../../.."
unset AB_A_PATH AB_B_PATH AB_AA_OLD AB_AA_NEW
export AB_A_PATH="$PWD/problems/moe_w4a16/constant/cand_const_base.py"
export AB_B_PATH="$PWD/problems/moe_w4a16/constant/cand_const_wgsbalance.py"
export AB_AA_OLD="okc_moe_w4a16_v216h5_"
export AB_AA_NEW="okc_moe_w4a16_constaa_"
python3 -u dev/tools/vj_ab.py run moe --blocks 5 --reps 24 \
  --out problems/moe_w4a16/constant/results/wgsbalance_ab.json
