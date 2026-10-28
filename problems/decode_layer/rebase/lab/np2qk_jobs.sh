#!/usr/bin/env bash
# np2qk (OP3: qkv sk2 configs from the lab sweep) validation, most important first.
# usage: bash problems/decode_layer/rebase/lab/np2qk_jobs.sh check|ab|soak|san <tool>
set -uo pipefail
R=problems/decode_layer/rebase; C=$R/cand_vj_np2qk.py
case $1 in
  check) python3 $R/lab/san_qk.py $C 2>&1 | grep -E "^QK|SAN QK|Error" | tail -16
         python3 $R/gate_vj.py $C 2>&1 | grep -E "guards|GATE|FAIL|BAD|Error|error" | tail -8 ;;
  ab) bash $R/lab/batch3_ab.sh qk $C
      python3 $R/lab/merge_ab.py $R/lab/out_qk_cand_vj_np2qk $R/lab/out_qk_aa > $R/lab/results/ab_qk_np2qk.json
      python3 dev/tools/abstat.py $R/lab/results/ab_qk_np2qk.json 2>&1 | grep -E "^blocks|VERDICT"
      (cd $R/lab && python3 pershape_aa.py out_qk_cand_vj_np2qk out_qk_aa 2>&1 | tail -13) ;;
  soak) SOAK_REPS=300 python3 $R/soak_vj.py $C 2>&1 | grep -E "^shape|interleaved|guards|SOAK|FAIL|Error" | cut -c1-200
        python3 $R/lab/soak_change.py $C 150 2>&1 | grep -E "^shape|guards|SOAK|FAIL|Error" | cut -c1-200 ;;
  san) compute-sanitizer --tool $2 --print-limit 10 --kernel-name regex=sk2_kernel python3 $R/lab/san_qk.py $C 2>&1 \
         | grep -E "ERROR SUMMARY|RACECHECK SUMMARY|error detected|hazard|SAN QK|BAD" | sort | uniq -c | head -12 ;;
esac
echo "NP2QK JOB $1 DONE"
