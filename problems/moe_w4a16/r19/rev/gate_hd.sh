#!/usr/bin/env bash
set -u
cd /home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16/r19/rev
export CUDA_HOME=/usr/local/cuda-13.4 PATH=/usr/local/cuda-13.4/bin:$PATH
PY=/home/yannic/Documents/Repos/MuseSparkKernelChallenge/.venv-judge/bin/python
TW=c_local_hook2.py
IT="12:normal:4,24:normal:4,33:skewed:4,40:all8:4,32:dup:2,128:normal:16,128:skewed:16,160:normal:32,181:hot4:16,128:normal:0"
echo "=== HD1 slow board K1 + slow mkw K1, real waits (expect 0 poisoned, rdy 0)"
MOE_REVSLOW=1 MKW_REVSLOW=1 timeout 1200 $PY poison_hd.py $TW 4 "$IT" 2>&1 | grep -v "^\["
echo "=== HD2 NEGATIVE CONTROL: board K2 without its poll (expect poisoned)"
MOE_REVSLOW=1 MOE_REVNOPOLL=1 timeout 1200 $PY poison_hd.py $TW 4 "24:normal:4,128:normal:16,160:normal:32" 2>&1 | grep "TOTAL\|poisoned"
echo "=== HD3 NEGATIVE CONTROL: mkw kernels under PDL without any wait (expect poisoned)"
MOE_REVSLOW=1 MODES=2,2 timeout 1200 $PY poison_hd.py $TW 4 "24:normal:4,128:normal:16,160:normal:32" 2>&1 | grep "TOTAL\|poisoned"
echo GATE_HD_DONE
