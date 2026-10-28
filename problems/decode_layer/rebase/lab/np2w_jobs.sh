#!/usr/bin/env bash
# np2w (np2b + the skinny_tma_kernel WAR fix) validation: gate + soaks, then the block A/B vs np2b with A/A.
# usage: bash problems/decode_layer/rebase/lab/np2w_jobs.sh check|ab
set -uo pipefail
R=problems/decode_layer/rebase; C=$R/cand_vj_np2w.py
case $1 in
  check) python3 $R/gate_vj.py $C 2>&1 | grep -E "guards|GATE|FAIL|BAD|Error|error" | tail -8
         SOAK_REPS=300 python3 $R/soak_vj.py $C 2>&1 | grep -E "interleaved|guards|SOAK|FAIL|Error" | cut -c1-200 | tail -6
         python3 $R/lab/soak_change.py $C 150 2>&1 | grep -E "guards|SOAK|FAIL|Error" | cut -c1-200 | tail -6 ;;
  ab) bash $R/lab/ab_np2b.sh w $C ;;
esac
echo "NP2W JOB $1 DONE"
