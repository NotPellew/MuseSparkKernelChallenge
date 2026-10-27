#!/usr/bin/env bash
# local gate: frozen FB (eager all x2, graph all x2, judge-like replays) + DFL runtime tests on the r17c lab-local
# build (DFSLOW poison + NOPOLL negative control, racecheck / synccheck)
set -u
cd /home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16
export CUDA_HOME=/usr/local/cuda-13.4 PATH=/usr/local/cuda-13.4/bin:$PATH
PY=../../.venv-judge/bin/python
F=r17/cand_r17_fe.py   # stage A: FE is the candidate (the queued call passes FC); FE's kernels = FD's
echo "== FB eager all x2 ($F)"; $PY harness_local.py $F --shapes all --seeds 2 2>&1 | grep -v "^\[regs\]" | grep "FAIL\|ALL\|prepare\|WARN" | head -8
echo "== FB graph all x2"; $PY dev_graphcheck.py $F --shapes all --seeds 2 2>&1 | grep -v "^\[regs\]" | grep "FAIL\|ALL\|prepare\|WARN" | head -8
echo "== FB judge-like replays x20"; $PY r17/jl.py $F 20 2>&1 | grep -v "^\[regs\]" | grep -v "^\[prepare\] fused combine" | head -40
echo "== poison DFSLOW (lab-local, DFL at every bucket incl. bs1 FA K2)"; MOE_DFSLOW=1 $PY r17/df_poison.py r17/cand_r17c_local1z.py 1,2,3,8,16,33,130,257 2>&1 | grep "runs with\|df=" | head -20
echo "== poison DFSLOW NOPOLL (negative control: expect poisoned)"; MOE_DFSLOW=1 MOE_DFNOPOLL=1 $PY r17/df_poison.py r17/cand_r17c_local1z.py 16,130 2>&1 | grep "runs with\|mode\|table entry" | head -10
echo "== racecheck"; compute-sanitizer --tool racecheck --print-limit 6 --kernel-name kns=moe_gemm $PY r17/san_drv.py r17/cand_r17c_local1z.py 1,16,33,130 2>&1 | grep -v "^\[regs\]" | tail -8
echo "== synccheck"; compute-sanitizer --tool synccheck --print-limit 6 --kernel-name kns=moe_gemm $PY r17/san_drv.py r17/cand_r17c_local1z.py 1,16,33,130 2>&1 | grep -v "^\[regs\]" | tail -8
echo "== gate done"
