#!/usr/bin/env bash
cd /home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16
export CUDA_HOME=/usr/local/cuda-13.4 PATH=/usr/local/cuda-13.4/bin:$PATH
PY=../../.venv-judge/bin/python
python3 r20/make_r20.py r20/cand_r20_dev.py
FA="(4,4,1,3,16,1,0,2,1,1)"; FB="(2,2,1,3,16,1,0,2,2,1)"; FC="(2,1,1,3,32,1,0,2,1,1)"
K1="(4,4,1,3,16,1,0,1,1,1)"; K2="(4,4,1,3,16,1,0,0,1,1)"
V="[$FA,$FB,$FC,$K1,$K2]"
TF="{1:('F',$FA),8:('F',$FA),16:('F',$FB),32:('F',$FC),128:('F',$FC)}"
TS="{8:($K1,1),16:($K1,1,$K2),32:($K1,0,$K2),128:($K1,1,$K2)}"
for T in "$TF" "$TS"; do
  echo "=== t_wsk EP $T"
  WSK_LOCAL_S=3 WSV="$V" WST="$T" timeout 2400 ../../dev/gpurun $PY r20/t_wsk.py r20/cand_r20_dev.py 1,2,3,6,8,12,16,22,24,33,46,64,91,128,181 2>&1 | grep -v "^\s*$" | grep -E "wsk\] #|wsk\] prepare|unavailable|keeps the r19|FAIL|ALL OK|ok=False|graph3=False|Error"
done
for T in "$TF" "$TS"; do
  for c in 0 1; do
    echo "=== poison EP CTRL=$c $T"
    WSK_LOCAL_S=3 WSV="$V" WST="$T" CTRL=$c timeout 2400 ../../dev/gpurun $PY r20/poison_wsk.py r20/cand_r20_dev.py 2>&1 | grep -E "REAL|CONTROL|Error"
  done
done
echo LOCAL_EP_DONE
