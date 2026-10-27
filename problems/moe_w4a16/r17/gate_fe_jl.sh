#!/usr/bin/env bash
set -u
cd /home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16
export CUDA_HOME=/usr/local/cuda-13.4 PATH=/usr/local/cuda-13.4/bin:$PATH
PY=../../.venv-judge/bin/python
echo "== FE judge-like replays x20"; $PY r17/jl.py r17/cand_r17_fe.py 20 2>&1 | grep -v "^\[regs\]" | grep -v "^\[prepare\] fused combine" | head -40
echo "== FE judge-like replays x100 risky (8, 16, 128, 256 skewed, 257, 512)"; $PY r17/jl.py r17/cand_r17_fe.py 100 8:normal,16:normal,128:normal,128:skewed,256:normal,257:normal,512:normal 2>&1 | grep "pass\|ALL\|FAIL"
echo "== gate fe jl done"
