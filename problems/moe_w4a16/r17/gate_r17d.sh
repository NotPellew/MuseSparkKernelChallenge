#!/usr/bin/env bash
set -u
cd /home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16
export CUDA_HOME=/usr/local/cuda-13.4 PATH=/usr/local/cuda-13.4/bin:$PATH
PY=../../.venv-judge/bin/python
echo "== r17d tune path (16, 1, 12, 256; CR / DFE eq vs R1)"; $PY harness_local.py r17/cand_r17d_tunetest.py --shapes scored --seeds 1 2>&1 | grep -v "^\[regs\]" | grep "FULL\|K1 alone\|K2 alone\|eq max\|FAIL\|ALL\|tune\]\|U2\|lab\]" | cut -c1-600
echo "== CR eager all x1"; $PY harness_local.py r17/cand_r17d_localcr.py --shapes all --seeds 1 2>&1 | grep -v "^\[regs\]" | grep "FAIL\|ALL" | head -5
echo "== CR judge-like x10 (decode sizes)"; $PY r17/jl.py r17/cand_r17d_localcr.py 10 1:normal,2:normal,4:normal,8:normal,12:normal,16:normal,24:normal,32:normal,33:normal,48:normal,16:skewed 2>&1 | grep "pass\|ALL\|FAIL"
echo "== CR poison DFSLOW"; MOE_DFSLOW=1 $PY r17/df_poison.py r17/cand_r17d_localcr.py 1,4,8,16,24,33 2>&1 | grep "runs with\|df=" | head -14
echo "== gate r17d done"
