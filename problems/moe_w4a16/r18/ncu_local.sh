#!/usr/bin/env bash
# local (sm_120, RTX 5070 Ti) warp-stall probe of FB's decode GEMMs; architecture differs from H200 -> hints only
set -u
cd /home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16
export CUDA_HOME=/usr/local/cuda-13.4 PATH=/usr/local/cuda-13.4/bin:$PATH
PY=../../.venv-judge/bin/python
for bs in 16 32; do
echo "=== bs$bs FB"
timeout 600 ncu --profile-from-start off --kernel-name regex:moe_gemm --section WarpStateStats --section SchedulerStats --section ComputeWorkloadAnalysis --section MemoryWorkloadAnalysis --section SpeedOfLight $PY r18/ncu_drv.py r18/cand_r18_fb.py $bs 2>&1 | grep -v "^\[regs\]" | grep -E "moe_gemm|Stall|stall|Issue|Eligible|Active Warps|Warp Cycles|Pipe|Throughput|Memory|DRAM|ERR|rror|Duration|Executed Ipc|No Eligible|One or More" | head -80
done
echo NCU_DONE
