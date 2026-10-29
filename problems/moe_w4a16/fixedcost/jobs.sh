#!/bin/bash
# MoE fixed-cost lab box jobs (repo root on the box). Outputs under h200/results/opus_fixedcost.
#   bash problems/moe_w4a16/fixedcost/jobs.sh warm [stx_file] | stx [stx_file] | smoke [cand] | ab [cand]
cd "$(dirname "$0")/../../.."
F=problems/moe_w4a16/fixedcost
R=h200/results/opus_fixedcost; mkdir -p $R
MODE=$1
date -u
case $MODE in
  warm)  S=$(readlink -f "${2:-$F/stx_c1b.py}"); python3 -u $F/warm_stx.py "$S" ;;
  stx)   S=$(readlink -f "${2:-$F/stx_c1b.py}"); tag=$(basename "$S" .py)
         echo "FC_STX $S $(md5sum "$S" | cut -c1-8)"; python3 -u $F/stx_run.py "$S" | tee $R/${tag}.log
         [[ -f $R/stx.json ]] && mv $R/stx.json $R/${tag}.json ;;
  smoke) C=$(readlink -f "${2:-$F/cand_eg.py}"); echo "FC_SMOKE $C $(md5sum "$C" | cut -c1-8)"
         python3 -u problems/moe_w4a16/unitready/local_check.py "$C" --h200 | tee $R/smoke_$(basename "$C" .py).log ;;
  ab)    # vs c1b (the base this lane builds on): judge + default + 2 extra seeds at each WGS shape; 8 blocks + A/A
         C=$(readlink -f "${2:-$F/cand_eg.py}"); tag=$(basename "$C" .py)
         unset AB_SEED_BASE
         export AB_A_PATH=problems/moe_w4a16/unitready/cand_push_c1b.py AB_B_PATH="$C"
         export AB_AA_OLD="okc_moe_w4a16_c1b_" AB_AA_NEW="okc_moe_w4a16_c1bxa_"
         export AB_SEEDS="judge,1:4243,8:4250,16:4258,32:4274,128:4370,256:4498,32:777032,32:777033,128:777128,128:777129,256:777256,256:777257"
         md5sum $AB_A_PATH $AB_B_PATH dev/tools/vj_ab.py dev/tools/abstat.py | cut -c1-8
         timeout 1500 python3 -u dev/tools/vj_ab.py run moe --blocks 8 --out $R/ab_${tag}.json 2>&1 | grep -E "AB_BLOCK_START|AB_SHAPE|AB_SEED|AB_WROTE|Error|Traceback|SystemExit|anchor" | tail -200
         test -f $R/ab_${tag}.json && python3 dev/tools/abstat.py $R/ab_${tag}.json | head -30
         echo FC_AB_DONE ;;
  *) echo "mode: warm|stx|smoke|ab"; exit 2 ;;
esac
date -u
