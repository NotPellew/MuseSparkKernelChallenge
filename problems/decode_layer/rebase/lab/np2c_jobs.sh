#!/usr/bin/env bash
# np2c validation pieces; usage: bash .../np2c_jobs.sh gate|soak|ab|sass|san_moe|san_sk2att
set -uo pipefail
R=problems/decode_layer/rebase; C=$R/cand_vj_np2c.py; B=$R/cand_vj_np2b.py
case $1 in
  gate) python3 $R/gate_vj.py $C 2>&1 | grep -E "np2\]|guards|GATE|FAIL|BAD|Error" ;;
  soak) SOAK_REPS=300 python3 $R/soak_vj.py $C 2>&1 | grep -E "^shape|interleaved|guards|SOAK|FAIL|Error" | cut -c1-200
        python3 $R/lab/soak_change.py $C 150 2>&1 | grep -E "^shape|guards|SOAK|FAIL|Error" | cut -c1-200 ;;
  ab) for i in 1 2 3 4 5 6; do
        if (( i % 2 )); then ord=AB; else ord=BA; fi
        python3 $R/lab/ab_block.py $B $R/lab/v_aa_np2b.py $R/lab/out_aa6/block_$i.json $ord 40 2>&1 | grep -E "^prepare|BAD|BLOCK DONE|Error" || echo "aa block $i FAILED"
        python3 $R/lab/ab_block.py $B $C $R/lab/out_np2c/block_$i.json $ord 40 2>&1 | grep -E "^prepare|BAD|BLOCK DONE|Error" || echo "np2c block $i FAILED"
      done ;;
  sass) D=/tmp/np2c_sass; rm -rf $D; mkdir -p $D
        if [ ! -d /tmp/np2b_sass/b/ext ]; then
          TORCH_EXTENSIONS_DIR=/tmp/np2b_sass/b/ext TRITON_CACHE_DIR=/tmp/np2b_sass/b/triton python3 $R/lab/np2b_build_sass.py $B 2>&1 | grep -E "^prepare|BUILD"
        fi
        TORCH_EXTENSIONS_DIR=$D/ext TRITON_CACHE_DIR=$D/triton python3 $R/lab/np2b_build_sass.py $C 2>&1 | grep -E "^prepare|BUILD"
        python3 $R/lab/fence_count.py /tmp/np2b_sass/b $D ;;
  san_moe) for tool in synccheck memcheck; do
        compute-sanitizer --tool $tool --print-limit 10 --kernel-name regex=moe_fused python3 $R/san_vj.py $C moe 1,4,8,16,32,64,256 2>&1 | grep -E "ERROR SUMMARY|error detected|SAN|Error" | sort | uniq -c | head -8
      done ;;
  san_sk2att) compute-sanitizer --tool synccheck --print-limit 10 --kernel-name regex=sk2_kernel python3 $R/san_vj.py $C sk2 1,8,16,32 2>&1 | grep -E "ERROR SUMMARY|error detected" | sort | uniq -c | head -6
        compute-sanitizer --tool memcheck --print-limit 10 --kernel-name regex=sk2_kernel python3 $R/san_vj.py $C sk2 1,8,16,32 2>&1 | grep -E "ERROR SUMMARY|error detected" | sort | uniq -c | head -6
        bash $R/san_att_cases.sh $C synccheck ;;
esac
echo "NP2C JOB $1 DONE"
