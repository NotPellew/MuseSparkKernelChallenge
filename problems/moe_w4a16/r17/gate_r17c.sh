#!/usr/bin/env bash
# local gate for r17c (one GPU-lock hold): eager all x2, graph all x2, DFSLOW poison (+ NOPOLL negative control),
# racecheck + synccheck on DFL at bs 1/16/33/130, tune path
set -u
cd /home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16
export CUDA_HOME=/usr/local/cuda-13.4 PATH=/usr/local/cuda-13.4/bin:$PATH
PY=../../.venv-judge/bin/python
echo "== eager all x2"; $PY harness_local.py r17/cand_r17c_local.py --shapes all --seeds 2 2>&1 | grep -v "^\[regs\]" | grep "FAIL\|ALL\|prepare" | head -5
echo "== graph all x2"; $PY dev_graphcheck.py r17/cand_r17c_local.py --shapes all --seeds 2 2>&1 | grep -v "^\[regs\]" | grep "FAIL\|ALL\|prepare" | head -5
echo "== eager all x2 (bs1 DFL on FA K2)"; $PY harness_local.py r17/cand_r17c_local1z.py --shapes all --seeds 1 2>&1 | grep -v "^\[regs\]" | grep "FAIL\|ALL" | head -5
echo "== poison DFSLOW"; MOE_DFSLOW=1 $PY r17/df_poison.py r17/cand_r17c_local1z.py 1,2,3,8,16,33,130,257 2>&1 | grep "runs with\|df=" | head -20
echo "== poison DFSLOW NOPOLL (negative control: expect poisoned)"; MOE_DFSLOW=1 MOE_DFNOPOLL=1 $PY r17/df_poison.py r17/cand_r17c_local1z.py 16,130 2>&1 | grep "runs with\|mode\|table entry" | head -10
echo "== racecheck"; compute-sanitizer --tool racecheck --print-limit 6 --kernel-name kns=moe_gemm $PY r17/san_drv.py r17/cand_r17c_local1z.py 1,16,33,130 2>&1 | grep -v "^\[regs\]" | tail -8
echo "== synccheck"; compute-sanitizer --tool synccheck --print-limit 6 --kernel-name kns=moe_gemm $PY r17/san_drv.py r17/cand_r17c_local1z.py 1,16,33,130 2>&1 | grep -v "^\[regs\]" | tail -8
echo "== tune path"; $PY harness_local.py r17/cand_r17c_tunetest.py --shapes scored --seeds 1 2>&1 | grep -v "^\[regs\]" | grep "FULL\|K1 alone\|eq max\|FAIL\|ALL\|tune\]" | cut -c1-400
echo "== gate done"
