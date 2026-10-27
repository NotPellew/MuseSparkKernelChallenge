#!/usr/bin/env bash
cd /home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16
export CUDA_HOME=/usr/local/cuda-13.4 PATH=/usr/local/cuda-13.4/bin:$PATH
PY=../../.venv-judge/bin/python
python3 r20/make_r20.py r20/cand_r20_dev.py
A="(2,2,1,3,16,1,0,1,2)"; B="(2,1,1,3,32,1,0,1,2)"; C="(2,2,1,3,16,1,0,0,2)"; D="(2,1,1,3,32,1,0,0,2)"; E="(4,4,1,3,16,1,0,1,1)"
FA="(2,2,1,3,16,1,0,2,2)"; FB="(2,1,1,3,32,1,0,2,2)"
V="[$A,$B,$C,$D,$E,$FA,$FB]"
for T in "{8:($A,1,$C),16:($A,0,$C),32:($B,1,$D),128:($B,1,$D)}" "{8:('F',$FA),16:('F',$FA),32:('F',$FB),128:('F',$FB)}" "{8:($E,1),16:($A,1),32:($B,0),128:($B,1)}"; do
  echo "=== t_wsk RW2 $T"
  WSK_LOCAL_S=3 WSV="$V" WST="$T" timeout 2400 ../../dev/gpurun $PY r20/t_wsk.py r20/cand_r20_dev.py 1,3,6,8,12,16,22,24,33,46,64,91,128,181 2>&1 | grep -v "^\s*$" | grep -E "wsk\] #|wsk\] prepare|unavailable|keeps the r19|FAIL|ALL OK|ok=False|graph3=False|Error"
done
for c in 0 1; do
  echo "=== poison RW2 fused CTRL=$c"
  WSK_LOCAL_S=3 WSV="$V" WST="{8:('F',$FA),16:('F',$FA),32:('F',$FB),128:('F',$FB)}" CTRL=$c timeout 2400 ../../dev/gpurun $PY r20/poison_wsk.py r20/cand_r20_dev.py 2>&1 | grep -E "REAL|CONTROL|Error"
done
echo LOCAL_RW2_DONE
