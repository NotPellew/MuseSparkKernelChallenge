#!/usr/bin/env bash
set -u
cd /home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16/r18/rev
export CUDA_HOME=/usr/local/cuda-13.4 PATH=/usr/local/cuda-13.4/bin:$PATH
PY=/home/yannic/Documents/Repos/MuseSparkKernelChallenge/.venv-judge/bin/python
FB=/home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16/r18/cand_r18_fb.py
CS="compute-sanitizer --print-limit 4"
RC="--tool racecheck --kernel-name kns=moe_gemm --racecheck-filter-cluster-id 3 --racecheck-num-workers 2"
for bs in 16 32; do
echo "=== C1a racecheck (CTA 3 only), exact FB, bs $bs (expect 0)"
timeout 600 $CS $RC $PY san_rev.py $FB $bs 2>&1 | grep -v "^\[regs\]" | tail -2
echo "=== C1b POSITIVE CONTROL racecheck (CTA 3 only), FB with the x-ring barrier removed, bs $bs (expect hazards)"
MOE_REVNOXBAR=1 timeout 600 $CS $RC $PY san_rev.py fb_hook.py $bs 2>&1 | grep -v "^\[regs\]" | grep -i "hazard\|RACECHECK SUMMARY\|Race reported" | head -4
done
echo CTRL3_DONE
