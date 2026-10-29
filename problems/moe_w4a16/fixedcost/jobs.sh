#!/bin/bash
# MoE fixed-cost lab box jobs (repo root on the box). usage: bash problems/moe_w4a16/fixedcost/jobs.sh warm|stx|smoke|ab|abseeds [cand]
cd "$(dirname "$0")/../../.."
F=problems/moe_w4a16/fixedcost
R=h200/results/opus_fixedcost; mkdir -p $R
MODE=$1
CAND=$(readlink -f "${2:-$F/stx_c1.py}")
date -u; echo "FC_JOB $MODE $CAND $(md5sum "$CAND" | cut -c1-8) start $(date -u +%FT%TZ)"
case $MODE in
  warm)  python3 -u $F/warm_stx.py "$CAND" ;;
  stx)   python3 -u $F/stx_run.py "$CAND" | tee $R/stx.log ;;
  *) echo "mode: warm|stx"; exit 2 ;;
esac
echo "FC_JOB $MODE end $(date -u +%FT%TZ)"
