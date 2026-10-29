#!/usr/bin/env bash
# RR FINAL bounded round (orchestrator + KernelLab review). HARD CLOSE RULE is in HANDOFF.md ("FINAL ROUND"), written before the run.
#  v3  = v2 (RR + float wgs_cta_of) with the equal-chunk size computed without a runtime divide
#  v3b = v2's layout with c1b's 64 + rest chunks (no equal-chunk arithmetic at all)
#  1. smoke v3 / v3b   2. 6-block A/B + A/A vs c1b for each (judge + 128:4370 + 256:4498 + 128:135084 + 256:263009)
#  3. stamps: c1b vs v3 at 256:263009, 128:135084, 256:4498, 128:4370 (join time, A/B phase ends, phase-B doneAs wait per CTA)
# Results: h200/results/reread_sonnet/final/.
set -uo pipefail
cd "$(dirname "$0")/../../.."
P=problems/moe_w4a16/reread_sonnet
O=h200/results/reread_sonnet/final; mkdir -p $O
A=problems/moe_w4a16/unitready/cand_push_c1b.py
date -u; md5sum $A $P/cand_reread_sonnet3.py $P/cand_reread_sonnet3b.py $P/stx_c1b_rr.py $P/stx_rr3.py $P/stx_cmp.py $P/smoke.py | cut -c1-8
for v in 3 3b; do
  timeout 900 python3 -u $P/smoke.py $P/cand_reread_sonnet$v.py 2>&1 | tee $O/smoke_$v.log | grep -E "RR_SMOKE|BAD|Traceback" | tail -3
  grep -q "^RR_SMOKE OK" $O/smoke_$v.log || echo "RR_GATE_FAIL smoke $v"
done
unset AB_SEED_BASE
export AB_AA_OLD="okc_moe_w4a16_c1b_" AB_AA_NEW="okc_moe_w4a16_c1baa_" AB_A_PATH=$A
export AB_SEEDS="judge,128:4370,256:4498,128:135084,256:263009"
for v in 3 3b; do
  if grep -q "^RR_SMOKE OK" $O/smoke_$v.log; then
    AB_B_PATH=$P/cand_reread_sonnet$v.py timeout 1000 python3 -u dev/tools/vj_ab.py run moe --blocks 6 --out $O/ab_$v.json 2>&1 | tee $O/ab_$v.log | grep -E "AB_WROTE|Traceback|SystemExit" | tail -3
    echo "== ABSTAT v$v"; test -f $O/ab_$v.json && python3 dev/tools/abstat.py $O/ab_$v.json | head -24
  fi
done
echo "== STAMPS c1b vs v3"
timeout 700 python3 -u $P/stx_cmp.py 2>&1 | tee $O/stx.log | grep -E "STXC_DIFF|STXC_DONE|Traceback|Error" | cut -c1-900
echo RR_FINAL_DONE; date -u
