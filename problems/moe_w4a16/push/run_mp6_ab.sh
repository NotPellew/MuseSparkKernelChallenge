#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
mkdir -p problems/moe_w4a16/push/results
unset AB_A_PATH AB_B_PATH AB_AA_OLD AB_AA_NEW
export AB_A_PATH="$PWD/problems/moe_w4a16/rebase/cand_vj_hard5.py"
export AB_B_PATH="$PWD/problems/moe_w4a16/push/cand_mp6.py"
export AB_AA_OLD="okc_moe_w4a16_v216h5_"
export AB_AA_NEW="okc_moe_w4a16_mp6aa_"
python3 -u dev/tools/vj_ab.py run moe --blocks 6 --reps 24 \
  --out problems/moe_w4a16/push/results/mp6_ab.json
python3 dev/tools/abstat.py problems/moe_w4a16/push/results/mp6_ab.json | tee problems/moe_w4a16/push/results/mp6_verdict.txt
