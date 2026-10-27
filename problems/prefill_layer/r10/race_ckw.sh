#!/bin/bash
# racecheck + memcheck of the ckw kernels (sm_120 emulation path of the F4 twin): T=40 and T=300, thr 128 / all
cd /home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/prefill_layer
export CUDA_HOME=/usr/local/cuda-13.4
PY=/home/yannic/Documents/Repos/MuseSparkKernelChallenge/.venv-judge/bin/python
SAN=/usr/local/cuda-13.4/bin/compute-sanitizer
ONLY_T=40,300 $SAN --tool racecheck --racecheck-report hazard --kernel-name regex=ckw --error-exitcode 92 $PY r10/t_ckw.py "$1" 2>&1 | grep -v Warn | tail -15
echo "racecheck rc ${PIPESTATUS[0]}"
ONLY_T=40,300 $SAN --tool memcheck --kernel-name regex=ckw --error-exitcode 91 $PY r10/t_ckw.py "$1" 2>&1 | grep -v Warn | tail -8
echo "memcheck rc ${PIPESTATUS[0]}"
