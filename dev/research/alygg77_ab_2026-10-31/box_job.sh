#!/usr/bin/env bash
# H200 dev box, exclusive lane. Paired interleaved A/B stack10 (A) vs alygg77 (B, comparison only, never check/submit)
# + byte-copy A/A arm, all 12 judge shapes (ab_block.py), then nsys per-kernel on both arms, interleaved.
# Results under h200/results/alygg77_ab. Draft by KernelLab 2026-10-31; not run.
set -uo pipefail
O=h200/results/alygg77_ab; mkdir -p $O/ab $O/aa
A=problems/decode_layer/stack/stack10/cand_stack10.py            # md5 1c7a451e
B=problems/decode_layer/ext/alygg77/cand_alygg77_decode.py       # md5 b0efa504, upstream 6cae49a
AA=$O/cand_stack10_aa.py; cp $A $AA                              # byte copy = A/A arm
md5sum $A $B $AA problems/decode_layer/rebase/lab/ab_block.py dev/tools/abstat.py | cut -c1-8
python3 -c "import tvm_ffi" || { echo "PREFLIGHT: alygg77 needs tvm_ffi (apache-tvm-ffi); install in a job-only venv"; exit 3; }
# 0) correctness on 3 seeds each, both files (local_check, judge-style check)
for f in $A $B; do for s in 1 2 3; do timeout 900 python3 problems/decode_layer/local_check.py $f --seed $s 2>&1 | tail -3; done; done
# 1) 6 blocks each of A/B and A/A, order alternated
for i in 1 2 3 4 5 6; do o=$([ $((i%2)) = 1 ] && echo AB || echo BA)
  timeout 1500 python3 -u problems/decode_layer/rebase/lab/ab_block.py $A $B  $O/ab/b$i.json $o 30
  timeout 1500 python3 -u problems/decode_layer/rebase/lab/ab_block.py $A $AA $O/aa/b$i.json $o 30
done
python3 problems/decode_layer/rebase/lab/merge_ab.py $O/ab $O/aa > $O/ab_all.json
python3 dev/tools/abstat.py $O/ab_all.json | tee $O/abstat.txt
# 2) nsys per-kernel, interleaved arms (A B A B), graph nodes traced
NSYS=$(ls -d /opt/nvidia/nsight-systems/*/bin/nsys 2>/dev/null | sort -V | tail -1)
for r in 1 2; do for t in A B; do f=$([ $t = A ] && echo $A || echo $B)
  timeout 1800 $NSYS profile -t cuda --cuda-graph-trace=node -o $O/nsys_${t}_$r -f true \
     python3 problems/decode_layer/local_check.py $f --time --graph
  $NSYS stats -r cuda_gpu_kern_sum,cuda_gpu_trace -f csv -o $O/nsys_${t}_$r $O/nsys_${t}_$r.nsys-rep >/dev/null
done; done
echo ALYGG77_AB_DONE
