#!/usr/bin/env bash
set -u
cd /home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16
export CUDA_HOME=/usr/local/cuda-13.4 PATH=/usr/local/cuda-13.4/bin:$PATH
PY=../../.venv-judge/bin/python
echo "== r17f tune path (16, 1, 12, 256)"; $PY harness_local.py r17/cand_r17f_tunetest.py --shapes scored --seeds 1 2>&1 | grep -v "^\[regs\]" | grep "FULL\|eq max\|FAIL\|ALL\|tune\]" | cut -c1-500
echo "== DFX eager all x1"; $PY harness_local.py r17/cand_r17f_localx.py --shapes all --seeds 1 2>&1 | grep -v "^\[regs\]" | grep "FAIL\|ALL" | head -5
echo "== DFX judge-like x10"; $PY r17/jl.py r17/cand_r17f_localx.py 10 2>&1 | grep "pass\|ALL\|FAIL"
echo "== DFX poison DFSLOW"; MOE_DFSLOW=1 $PY r17/df_poison_x.py r17/cand_r17f_localx.py 4,8,12,16,24,33,257 2>&1 | grep "runs with\|df=" | head -14
echo "== DFX racecheck"; compute-sanitizer --tool racecheck --print-limit 6 --kernel-name kns=moe_gemm $PY r17/san_drv.py r17/cand_r17f_localx.py 8,16,33 2>&1 | grep -v "^\[regs\]" | tail -6
echo "== gate r17f done"
