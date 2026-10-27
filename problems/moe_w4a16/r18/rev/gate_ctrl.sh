#!/usr/bin/env bash
set -u
cd /home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16/r18/rev
export CUDA_HOME=/usr/local/cuda-13.4 PATH=/usr/local/cuda-13.4/bin:$PATH
PY=/home/yannic/Documents/Repos/MuseSparkKernelChallenge/.venv-judge/bin/python
CS="compute-sanitizer --print-limit 4"
for H in fb_hook.py fa_hook.py; do
echo "=== C1 POSITIVE CONTROL racecheck $H with the x-ring barrier removed, bs4 (expect hazards)"
MOE_REVNOXBAR=1 timeout 900 $CS --tool racecheck --kernel-name kns=moe_gemmILi8ELi4ELi2ELi1ELi67110913ELb1 --launch-count 1 --racecheck-num-workers 2 $PY san_rev.py $H 4 2>&1 | grep -v "^\[regs\]" | grep -v "^=========     \|^========= *$" | tail -8
done
echo "=== C2 POSITIVE CONTROLS tiny kernels (expect errors)"
for t in race; do
  tool=$([ $t = sync ] && echo synccheck || ([ $t = mem ] && echo memcheck || echo racecheck))
  timeout 120 $CS --tool $tool ./san_ctrl $t 2>&1 | tail -3
done
echo CTRL_DONE
