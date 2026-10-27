#!/usr/bin/env bash
# local gates of the fused (stage 4) path + the r20d lab smoke run; every job through dev/gpurun
cd /home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16
export CUDA_HOME=/usr/local/cuda-13.4 PATH=/usr/local/cuda-13.4/bin:$PATH
PY=../../.venv-judge/bin/python
V="[(4,4,1,3,16,1,0,2),(2,2,2,3,16,1,0,2),(4,2,1,3,32,1,0,2),(2,1,2,3,32,1,0,2)]"
T="{8:('F',(4,4,1,3,16,1,0,2)),16:('F',(2,2,2,3,16,1,0,2)),32:('F',(4,2,1,3,32,1,0,2)),128:('F',(2,1,2,3,32,1,0,2))}"
echo "=== t_wsk fused"
WSK_LOCAL_S=3 WSV="$V" WST="$T" timeout 1500 ../../dev/gpurun $PY r20/t_wsk.py r20/cand_r20_dev.py 2>&1 | grep -v "^\s*$" | grep -E "wsk\] prepare|unavailable|keeps|FAIL|ALL OK|ok=False|graph3=False|Error"
for c in 0 1; do
  echo "=== poison fused CTRL=$c"
  WSK_LOCAL_S=3 WSV="$V" WST="$T" CTRL=$c timeout 1500 ../../dev/gpurun $PY r20/poison_wsk.py r20/cand_r20_dev.py 2>&1 | grep -v "^\s*$" | grep -E "REAL|CONTROL|Error"
done
echo "=== r20d lab smoke"
WSK_LOCAL_S=3 timeout 1800 ../../dev/gpurun $PY r20/t_lab.py r20/cand_r20d_lab.py 2>&1 | grep -v "^\s*$" | grep -E "wsk\]|^bs|\[lab\]|^[0-9]+ \(|Error"
echo LOCAL_BATCH_F_DONE
