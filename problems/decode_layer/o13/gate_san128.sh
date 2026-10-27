#!/usr/bin/env bash
# o13: sanitizers on the T128 (a2, FL 3) and T8 (K1 KS2) MoE buckets, one case each (the GPU is shared)
set -u
cd "$(dirname "$0")/.."
export CUDA_HOME=/usr/local/cuda-13.4 PATH=/usr/local/cuda-13.4/bin:$PATH
PY=/home/yannic/Documents/Repos/MuseSparkKernelChallenge/.venv-judge/bin/python
GR=../../dev/gpurun
SAN=/usr/local/cuda-13.4/bin/compute-sanitizer
O=o13/gate
SC="batch 16, ctx 3000, layer full, page 1, q_len 8, spread agentic;batch 1, ctx 3000, layer full, page 1, q_len 8"
$GR timeout 6000 $SAN --tool racecheck --racecheck-report hazard --kernel-name regex=moe_gemm $PY local_check.py cand_o10i_frozen.py --cases "$SC" > $O/san_racecheck_moe128.log 2>&1; echo "racecheck exit $?"; grep "RACECHECK SUMMARY" $O/san_racecheck_moe128.log
$GR timeout 6000 $SAN --tool memcheck --kernel-name regex=moe $PY local_check.py cand_o10i_frozen.py --cases "$SC" > $O/san_memcheck_moe128.log 2>&1; echo "memcheck exit $?"; grep "ERROR SUMMARY\|Invalid\|Program hit" $O/san_memcheck_moe128.log | sort | uniq -c | head
$GR timeout 6000 $SAN --tool synccheck --kernel-name regex=moe $PY local_check.py cand_o10i_frozen.py --cases "$SC" > $O/san_synccheck_moe128.log 2>&1; echo "synccheck exit $?"; grep "ERROR SUMMARY" $O/san_synccheck_moe128.log
echo SAN128 DONE
