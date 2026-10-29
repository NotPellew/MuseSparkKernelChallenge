#!/usr/bin/env bash
# RR (split-expert re-read reorder) cand_reread_sonnet.py vs the MoE board file c1b (832a2eae): smoke gate, then an 8-block A/B + A/A.
# Seeds: the judge's case seeds (6 shapes) + vj_ab default seeds at bs128 / 256 + split-expert routings found ON THIS GPU
# (bs16 x1, bs128 x3, bs256 x3: the RNG depends on the GPU). A/A = c1b against a renamed second build of itself (AB_AA_OLD = c1b's
# extension prefix, which occurs once in c1b). Results under h200/results/reread_sonnet/.
#   bash problems/moe_w4a16/reread_sonnet/job.sh
set -uo pipefail
cd "$(dirname "$0")/../../.."
P=problems/moe_w4a16/reread_sonnet
O=h200/results/reread_sonnet; mkdir -p $O
A=problems/moe_w4a16/unitready/cand_push_c1b.py
B=$P/cand_reread_sonnet.py
date -u
md5sum $A $B dev/tools/vj_ab.py dev/tools/abstat.py $P/find_seeds.py $P/smoke.py | cut -c1-8
echo "== 1. split seeds on this GPU"
timeout 400 python3 -u $P/find_seeds.py 7000 2>&1 | tee $O/seeds.log
SPLIT=$(grep '^AB_SEEDS_SPLIT=' $O/seeds.log | tail -1 | cut -d= -f2)
[[ -n "$SPLIT" ]] || { echo "RR_GATE_FAIL no split seeds"; exit 3; }
echo "== 2. smoke: reference check of c1b and RR on WGS shapes, hot-expert routings (3..6 chunks), max|RR - c1b|"
timeout 900 python3 -u $P/smoke.py $B 2>&1 | tee $O/smoke.log | grep -E "RR_SMOKE|BAD|Error|Traceback|bs[0-9]+ " | tail -40
grep -q "^RR_SMOKE OK" $O/smoke.log || { echo "RR_GATE_FAIL smoke"; exit 4; }
echo "== 3. A/B + A/A, 8 blocks"
unset AB_SEED_BASE
export AB_A_PATH=$A AB_B_PATH=$B AB_AA_OLD="okc_moe_w4a16_c1b_" AB_AA_NEW="okc_moe_w4a16_c1baa_"
export AB_SEEDS="judge,128:4370,256:4498,$SPLIT"
echo "AB_SEEDS=$AB_SEEDS"
timeout 1800 python3 -u dev/tools/vj_ab.py run moe --blocks 8 --out $O/rr_seeds.json 2>&1 | tee $O/ab.log | grep -E "AB_BLOCK_START|AB_SHAPE|AB_SEED|AB_WROTE|AB_CHECK .*ok=False|Error|Traceback|SystemExit|anchor" | tail -260
test -f $O/rr_seeds.json && python3 dev/tools/abstat.py $O/rr_seeds.json | head -60
echo RR_AB_DONE
date -u
