#!/usr/bin/env bash
# r20 local gate on the current wsk code (emulation path): every path's correctness, the DFL poison gates with
# controls, the functional positive controls (WSK_CTRL builds must give wrong results), the r20d lab smoke run.
cd /home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16
export CUDA_HOME=/usr/local/cuda-13.4 PATH=/usr/local/cuda-13.4/bin:$PATH
PY=../../.venv-judge/bin/python
python3 r20/make_r20.py r20/cand_r20_dev.py
python3 r20/make_r20.py r20/cand_r20d_lab.py r20/r20d_post.py
SZ=1,3,6,8,12,16,22,24,33,46,64,91,128,181
K1="(4,4,1,3,16,1,0,1)"; K1b="(2,2,2,3,16,1,0,1)"; K1c="(4,2,1,3,32,1,0,1)"; K1d="(2,1,2,3,32,1,0,1)"
K2a="(4,4,1,3,16,1,0,0)"; K2d="(2,1,2,3,32,1,0,0)"
F1="(4,4,1,3,16,1,0,2)"; F2="(2,2,2,3,16,1,0,2)"; F3="(4,2,1,3,32,1,0,2)"; F4="(2,1,2,3,32,1,0,2)"
V="[$K1,$K1b,$K1c,$K1d,$K2a,$K2d,$F1,$F2,$F3,$F4]"
declare -A TAB
TAB[k1_df0]="{8:($K1,0),16:($K1b,0),32:($K1c,0),128:($K1d,0)}"
TAB[k1_df1]="{8:($K1,1),16:($K1b,1),32:($K1c,1),128:($K1d,1)}"
TAB[k12_df0]="{8:($K1,0,$K2a),16:($K1b,0,$K2a),32:($K1c,0,$K2d),128:($K1d,0,$K2d)}"
TAB[k12_df1]="{8:($K1,1,$K2a),16:($K1b,1,$K2a),32:($K1c,1,$K2d),128:($K1d,1,$K2d)}"
TAB[fused]="{8:('F',$F1),16:('F',$F2),32:('F',$F3),128:('F',$F4)}"
for k in k1_df0 k1_df1 k12_df0 k12_df1 fused; do
  echo "=== t_wsk $k"
  WSK_LOCAL_S=3 WSV="$V" WST="${TAB[$k]}" timeout 2400 ../../dev/gpurun $PY r20/t_wsk.py r20/cand_r20_dev.py $SZ 2>&1 | grep -v "^\s*$" | grep -E "wsk\] prepare|unavailable|keeps the r19|FAIL|ALL OK|ok=False|graph3=False|Error"
done
for k in k1_df1 k12_df1 fused; do
  for c in 0 1; do
    echo "=== poison $k CTRL=$c"
    WSK_LOCAL_S=3 WSV="$V" WST="${TAB[$k]}" CTRL=$c timeout 2400 ../../dev/gpurun $PY r20/poison_wsk.py r20/cand_r20_dev.py 2>&1 | grep -v "^\s*$" | grep -E "REAL|CONTROL|Error"
  done
done
IT="8:normal:0:$K1;16:skewed:1:$K1b:$K2a;33:normal:1:$K1d:$K2d;128:skewed:1:$K1d:$K2d"
for c in 1 2; do
  echo "=== functional positive control WSK_CTRL=$c (expect wrong > 0)"
  WSK_CTRL=$c WSV="$V" timeout 2400 ../../dev/gpurun $PY r20/san_wsk.py r20/cand_r20_dev.py "$IT" 2>&1 | grep -E "SAN_WSK_SUMMARY|Error|error" | tail -3
done
echo "=== r20d lab smoke"
WSK_LOCAL_S=3 timeout 2400 ../../dev/gpurun $PY r20/t_lab.py r20/cand_r20d_lab.py 2>&1 | grep -v "^\s*$" | grep -E "^bs|\[lab\]|^[0-9]+ \(|Error"
echo LOCAL_GATE_FINAL_DONE
