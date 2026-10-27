#!/usr/bin/env bash
set -u
cd /home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16/r19/rev
export CUDA_HOME=/usr/local/cuda-13.4 PATH=/usr/local/cuda-13.4/bin:$PATH
PY=/home/yannic/Documents/Repos/MuseSparkKernelChallenge/.venv-judge/bin/python
TW=fc_twin.py
echo "=== G1 eager + graph (3 fresh inputs) + vs board, FC twin, normal + skewed"
timeout 2400 $PY ../t_mkw.py $TW 1,2,3,4,5,8,11,12,16,20,24,32,33,40,48,64,96,128,129,181,182,256,257,300,384,512,700,724,725,1024,1025,1100,1536,2048 2>&1 | grep -v "^\[regs\]" | grep "mkw\]\|prepare\|ALL OK\|FAIL\|ok=False\|graph3=False\|Error"
echo "=== G2 judge-like replays (fresh inputs, cold L2, reference every replay, rdy 0 after each)"
SH="1:normal,8:normal,16:normal,32:normal,33:normal,64:normal,128:normal,129:normal,256:normal,257:normal,384:normal,512:normal,700:normal,1024:normal,1100:normal,1:skewed,16:skewed,32:skewed,128:skewed,256:skewed,1024:skewed,8:all8,33:dup,128:hot1,257:nolocal,700:all8"
timeout 3000 $PY ../../r18/rev/jl_rev.py $TW 6 "$SH" 2>&1 | grep -v "^\["
echo "=== G3 late failures (prepare must finish on the board path)"
timeout 600 $PY latefail.py $TW build 45 2>&1 | grep -v "^\[regs\]\|^\[build\]\|^\[prepare\]"
timeout 600 $PY latefail.py $TW repack 2>&1 | grep -v "^\[regs\]\|^\[build\]\|^\[prepare\]"
timeout 600 $PY latefail.py $TW selftest 2>&1 | grep -v "^\[regs\]\|^\[build\]\|^\[prepare\]"
echo GATE_FB_DONE
