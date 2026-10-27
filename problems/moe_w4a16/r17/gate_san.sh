#!/usr/bin/env bash
# racecheck / synccheck / memcheck of the DFL kernels (r17c lab-local build: DFL at every bucket incl. bs1 on the FA
# K2; same DF == 2 kernels as FE) and of FE itself (a4 DFL K1 at 256 / 512)
set -u
cd /home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16
export CUDA_HOME=/usr/local/cuda-13.4 PATH=/usr/local/cuda-13.4/bin:$PATH
PY=../../.venv-judge/bin/python
CS=compute-sanitizer
echo "== racecheck DFL (r17c local1z) bs 1,16,33,130"; $CS --tool racecheck --print-limit 6 --kernel-name kns=moe_gemm $PY r17/san_drv.py r17/cand_r17c_local1z.py 1,16,33,130 2>&1 | grep -v "^\[regs\]" | tail -4
echo "== synccheck DFL bs 1,16,33,130"; $CS --tool synccheck --print-limit 6 --kernel-name kns=moe_gemm $PY r17/san_drv.py r17/cand_r17c_local1z.py 1,16,33,130 2>&1 | grep -v "^\[regs\]" | tail -4
echo "== racecheck FE bs 8,256,400"; $CS --tool racecheck --print-limit 6 --kernel-name kns=moe_gemm $PY r17/san_drv.py r17/cand_r17_fe.py 8,256,400 2>&1 | grep -v "^\[regs\]" | tail -4
echo "== memcheck FE bs 1,8,33,257,400"; $CS --tool memcheck --print-limit 6 $PY r17/san_drv.py r17/cand_r17_fe.py 1,8,33,257,400 2>&1 | grep -v "^\[regs\]" | tail -4
echo "== gate san done"
