#!/bin/bash
# MoE holes lab box jobs (repo root on the box). Outputs under h200/results/holes.
#   bash problems/moe_w4a16/holes/jobs.sh finx
cd "$(dirname "$0")/../../.."
H=problems/moe_w4a16/holes
R=h200/results/holes; mkdir -p $R
date -u
case $1 in
  finx) md5sum $H/finx_c1b.py $H/finx_run.py problems/moe_w4a16/fixedcost/stx_run.py | cut -c1-8
        timeout 600 python3 -u $H/finx_run.py $H/finx_c1b.py 2>&1 | tee $R/finx.log; echo "FINX_RC:${PIPESTATUS[0]}" ;;
  *) echo "mode: finx"; exit 2 ;;
esac
date -u
