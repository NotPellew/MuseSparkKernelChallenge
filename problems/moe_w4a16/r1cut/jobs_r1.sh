#!/bin/bash
# R1-lite (KernelLab zzg) box jobs, repo root on the box; outputs under h200/results/r1cut. Measurement only (no okc).
#   arms    r1_run.py arms in 2 processes x 150 rounds, bs 8 / 16, read-only flush, interleaved arms
#           V1n c1b | V1s stamps | V1r R1-lite (OKC_R1C=1) | V1rs stamps, then r1_run.py --decide -> decide.txt
#           (pre-registered rules in r1_run.py's docstring)
#   decide  only the decision step
# Clock sampled every 200 ms (clocks_arms.csv); decide uses round 3's steady-clock rule. Fails loudly; data is kept.
cd "$(dirname "$0")/../../.."
F=problems/moe_w4a16/r1cut
R=h200/results/r1cut; mkdir -p $R
MODE=$1
date -u
echo "R1_JOB $MODE md5:" $(md5sum $F/r1_c1b.py $F/r1_run.py $F/jobs_r1.sh $F/make_r1.py problems/moe_w4a16/round3/r3_c1b.py \
  problems/moe_w4a16/round3/r3_run.py problems/moe_w4a16/round2/stp_run.py problems/moe_w4a16/round2/r2b_run.py | cut -c1-8)
nvidia-smi --query-gpu=name,clocks.sm,clocks.max.sm,clocks.mem,power.draw,temperature.gpu,clocks_throttle_reasons.active --format=csv
CLK=$R/clocks_${MODE}.csv
nvidia-smi --query-gpu=timestamp,clocks.sm,power.draw,temperature.gpu,clocks_throttle_reasons.active --format=csv,noheader -lms 200 > $CLK 2>/dev/null &
SAMPLER=$!
rc=0
case $MODE in
  arms)  rm -f $R/r1_h200_p[0-9].json $R/r1_cta_h200_p[0-9].npz
         for k in 1 2; do R1_PROC=$k R1_MD5=$(md5sum $F/r1_c1b.py | cut -c1-8) timeout 600 python3 -u $F/r1_run.py arms; r=$?
           echo "R1_RC_arms_P$k:$r"; [[ $r == 0 ]] || rc=1; done
         kill $SAMPLER 2>/dev/null; SAMPLER=
         python3 -u $F/r1_run.py --decide || rc=1 ;;
  decide) kill $SAMPLER 2>/dev/null; SAMPLER=; python3 -u $F/r1_run.py --decide || rc=1 ;;
  *) echo "mode: arms|decide"; kill $SAMPLER 2>/dev/null; exit 2 ;;
esac
[[ -n "$SAMPLER" ]] && kill $SAMPLER 2>/dev/null
echo "R1_RC $MODE:$rc"
date -u
exit $rc
