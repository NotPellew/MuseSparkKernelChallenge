#!/usr/bin/env bash
set -u
cd /home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16
export CUDA_HOME=/usr/local/cuda-13.4 PATH=/usr/local/cuda-13.4/bin:$PATH
PY=../../.venv-judge/bin/python
F=r17/_fe_a4small.py
echo "== a4-forced eager (bs 4..33 incl skewed)"; $PY harness_local.py $F --shapes 4:normal,5:normal,8:normal,12:normal,24:normal,32:normal,33:normal,8:skewed,33:skewed,24:skewed --seeds 3 2>&1 | grep -v "^\[regs\]" | grep "FAIL\|ALL\|WARN\|fallback\|prepare\]" | head -8
echo "== a4-forced judge-like x50"; $PY r17/jl.py $F 50 4:normal,8:normal,8:skewed,24:normal,24:skewed,32:normal,33:normal,33:skewed 2>&1 | grep "pass\|ALL\|FAIL\|table_pdl"
echo "== a4-forced racecheck"; compute-sanitizer --tool racecheck --print-limit 6 --kernel-name kns=moe_gemm $PY r17/san_drv.py $F 8,24,33 2>&1 | grep -v "^\[regs\]" | tail -5
echo "== a4-forced synccheck"; compute-sanitizer --tool synccheck --print-limit 6 --kernel-name kns=moe_gemm $PY r17/san_drv.py $F 8,24,33 2>&1 | grep -v "^\[regs\]" | tail -5
echo "== a4-forced memcheck"; compute-sanitizer --tool memcheck --print-limit 6 $PY r17/san_drv.py $F 8,24,33 2>&1 | grep -v "^\[regs\]" | tail -5
echo "== gate a4 done"
