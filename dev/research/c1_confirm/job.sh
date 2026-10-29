#!/usr/bin/env bash
# c1 confirmation on the judge's own case seeds (okc check 77a118a3 gave 2.303 vs best 2.3197; bs1 judge +2 %).
set -uo pipefail
O=h200/results/c1_confirm; mkdir -p $O
export AB_A_PATH=problems/moe_w4a16/rebase/cand_vj_hard5.py AB_B_PATH=problems/moe_w4a16/unitready/cand_push_c1.py AB_SEEDS=judge
md5sum $AB_A_PATH $AB_B_PATH dev/tools/vj_ab.py | cut -c1-8
timeout 1500 python3 -u dev/tools/vj_ab.py run moe --blocks 8 --out $O/c1_judgeseeds.json 2>&1 | grep -E "AB_SHAPE|Error|Traceback" | tail -60
python3 dev/tools/abstat.py $O/c1_judgeseeds.json | head -14
echo C1_CONFIRM_DONE
