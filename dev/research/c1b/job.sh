#!/usr/bin/env bash
# c1b (hard5 + TG in the M<=4 build only; MID_MAX_M stays 16) vs hard5, on the judge case seeds + the default seeds
# + 2 extra routings each for bs1/bs8. 8 blocks + A/A (anchor = hard5's extension prefix). Results under h200/results.
set -uo pipefail
O=h200/results/c1b; mkdir -p $O
export AB_A_PATH=problems/moe_w4a16/rebase/cand_vj_hard5.py AB_B_PATH=problems/moe_w4a16/unitready/cand_push_c1b.py
export AB_AA_OLD="okc_moe_w4a16_v216h5_" AB_AA_NEW="okc_moe_w4a16_c1baa_"
export AB_SEEDS="judge,1:4243,8:4250,16:4258,32:4274,128:4370,256:4498,1:777001,1:777002,8:777008,8:777009"
md5sum $AB_A_PATH $AB_B_PATH dev/tools/vj_ab.py dev/tools/abstat.py | cut -c1-8
timeout 1500 python3 -u dev/tools/vj_ab.py run moe --blocks 8 --out $O/c1b_seeds.json 2>&1 | grep -E "AB_BLOCK_START|AB_SHAPE|AB_SEED|AB_WROTE|Error|Traceback|SystemExit|anchor" | tail -150
test -f $O/c1b_seeds.json && python3 dev/tools/abstat.py $O/c1b_seeds.json | head -24
echo C1B_AB_DONE
