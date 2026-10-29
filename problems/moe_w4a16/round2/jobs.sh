#!/bin/bash
# MoE round 2 (Opus #1) box jobs, repo root on the box. Outputs under h200/results/round2_opus1. Every timed replay sits
# behind a READ-ONLY 256 MB flush (torch.sum: stp_run.py and dev/tools/vj_ab.py). Modes, in batch order:
#   warm      throwaway warm-up on the box-side build path (KB infra 0636): a 3-round stamp pass at bs 1 / 8 / 16 builds any
#             probe module not pushed and takes the cold first prepare. (warm_r2.py is the PC localwarm list: not run here.)
#   stp       the structure-split stamp probe: 2 processes x 150 rounds, bs 1 / 8 / 16, judge seeds, then --agree -> gate_c1.txt
#   c1smoke   C1 + its OFF control: reference checks, bs 1-16 + edge routings + WGS 32 / 33 / 128 / 256 (local_check --h200) } skipped (rc 0,
#   c1ab      vs c1b: A/A (c1b -> c1bxa_) + C1 (K=3) + C1 OFF control (same code, K=0)                                         } C1_SKIPPED) unless gate_c1.txt says GO
#   k2smoke   K2 (define-only WSB=0 + WSRF=1): the same reference checks
#   k2ab      vs c1b: A/B + A/A (c1b -> c1bxa_); K2's feature-OFF control is c1b itself (no device-code edit)
# A/B seeds (all A/B modes): AB_SEEDS = judge + 4242+bs + 2 extra seeds at each WGS shape; 8 blocks x 40 reps; abstat v2.1.
cd "$(dirname "$0")/../../.."
F=problems/moe_w4a16/round2
R=h200/results/round2_opus1; mkdir -p $R
MODE=$1
date -u
echo "R2_JOB $MODE md5:" $(md5sum $F/stp_c1b.py $F/stp_stream.py $F/stp_run.py $F/cand_c1pf.py $F/cand_c1pf_off.py $F/cand_k2.py \
  $F/warm_r2.py $F/jobs.sh problems/moe_w4a16/unitready/cand_push_c1b.py dev/tools/vj_ab.py dev/tools/abstat.py | cut -c1-8)
gate_go() {
  [[ -f $R/gate_c1.txt ]] || { echo "C1_SKIPPED: no $R/gate_c1.txt"; return 1; }
  cat $R/gate_c1.txt
  grep -q "^GATE_C1 GO" $R/gate_c1.txt || { echo "C1_SKIPPED: the stamp probe's gate is not GO"; return 1; }
}
ab_env() {
  unset AB_SEED_BASE
  export AB_A_PATH=problems/moe_w4a16/unitready/cand_push_c1b.py
  export AB_AA_OLD="okc_moe_w4a16_c1b_" AB_AA_NEW="okc_moe_w4a16_c1bxa_"
  export AB_SEEDS="judge,1:4243,8:4250,16:4258,32:4274,128:4370,256:4498,32:777032,32:777033,128:777128,128:777129,256:777256,256:777257"
}
rc=0
case $MODE in
  warm)  STP_ROUNDS=3 STP_PROC=warm timeout 1500 python3 -u $F/stp_run.py || rc=1 ;;
  stp)   rm -f $R/stp_h200_p[0-9].json $R/gate_c1.txt
         for k in 1 2; do STP_PROC=$k timeout 600 python3 -u $F/stp_run.py; r=$?; echo "STP_RC_P$k:$r"; [[ $r == 0 ]] || rc=1; done
         python3 -u $F/stp_run.py --agree || rc=1 ;;
  c1smoke) if gate_go; then
           for c in cand_c1pf cand_c1pf_off; do
             timeout 900 python3 -u problems/moe_w4a16/unitready/local_check.py $(readlink -f $F/$c.py) --h200 2>&1 | tee $R/smoke_$c.log
             r=${PIPESTATUS[0]}; echo "SMOKE_RC $c:$r"; [[ $r == 0 ]] || rc=1
           done; fi ;;
  c1ab)  if gate_go; then
           ab_env
           timeout 1500 python3 -u dev/tools/vj_ab.py hunks moe --blocks 8 --reps 40 --outdir $R \
             --hunk ab_c1pf=$F/cand_c1pf.py --hunk ab_c1pf_off=$F/cand_c1pf_off.py 2>&1 \
             | grep -E "AB_HUNK|AB_BLOCK_START|AB_SHAPE|AB_SEED|AB_CHECK|AB_WROTE|Error|Traceback|SystemExit|anchor|REAL|NOISE|verdict|Holm" | tail -400
           r=${PIPESTATUS[0]}; [[ $r == 0 ]] || rc=1
           for h in ab_c1pf ab_c1pf_off; do test -f $R/$h.json && python3 dev/tools/abstat.py $R/$h.json | head -40; done
         fi ;;
  k2smoke) timeout 900 python3 -u problems/moe_w4a16/unitready/local_check.py $(readlink -f $F/cand_k2.py) --h200 2>&1 | tee $R/smoke_cand_k2.log
         r=${PIPESTATUS[0]}; [[ $r == 0 ]] || rc=1 ;;
  k2ab)  ab_env
         export AB_B_PATH=$F/cand_k2.py
         timeout 1500 python3 -u dev/tools/vj_ab.py run moe --blocks 8 --reps 40 --out $R/ab_k2.json 2>&1 \
           | grep -E "AB_BLOCK_START|AB_SHAPE|AB_SEED|AB_CHECK|AB_WROTE|Error|Traceback|SystemExit|anchor" | tail -300
         r=${PIPESTATUS[0]}; [[ $r == 0 ]] || rc=1
         test -f $R/ab_k2.json && python3 dev/tools/abstat.py $R/ab_k2.json | head -40 ;;
  *) echo "mode: warm|stp|c1smoke|c1ab|k2smoke|k2ab"; exit 2 ;;
esac
echo "R2_RC $MODE:$rc"
date -u
exit $rc
