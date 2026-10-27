#!/usr/bin/env bash
# DFL runtime tests of the a2 DFL kernels (r18 local test build: a2L2 at 16 / 32, a2L3 at 128): slow-producer poison
# + NOPOLL negative control, racecheck / synccheck
set -u
cd /home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16
export CUDA_HOME=/usr/local/cuda-13.4 PATH=/usr/local/cuda-13.4/bin:$PATH
PY=../../.venv-judge/bin/python
F=r18/cand_r18a_local.py
echo "== poison DFSLOW (a2 DFL at 16/32/128)"; MOE_DFSLOW=1 $PY r17/df_poison_x.py $F 9,12,16,24,32,33,48,100,128,160 2>&1 | grep "runs with\|df=\|table entry\|Error\|error" | head -40
echo "== poison DFSLOW NOPOLL (negative control: expect poisoned)"; MOE_DFSLOW=1 MOE_DFNOPOLL=1 $PY r17/df_poison_x.py $F 32,128 2>&1 | grep "runs with\|mode\|table entry\|df=" | head -12
echo "== racecheck a2 DFL bs 16,32,48,128"; compute-sanitizer --tool racecheck --print-limit 6 --kernel-name kns=moe_gemm $PY r17/san_drv.py $F 16,32,48,128 2>&1 | grep -v "^\[regs\]" | tail -6
echo "== synccheck a2 DFL bs 16,32,48,128"; compute-sanitizer --tool synccheck --print-limit 6 --kernel-name kns=moe_gemm $PY r17/san_drv.py $F 16,32,48,128 2>&1 | grep -v "^\[regs\]" | tail -6
echo "== gate r18a df done"
