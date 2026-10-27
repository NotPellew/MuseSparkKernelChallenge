#!/usr/bin/env bash
# compute-sanitizer gate of the mkw kernels on the local sm_120 emulation path (same smem ring / barriers / routing /
# epilogue as sm_90a; wgmma replaced by mma.sync over the same tiles). $1 = hooked local twin (hook_mkw.py output).
# Items: hybrid (board cold + mkw hot), plain W128, plain W4c, multi-task CTAs. Positive controls: barrier-removed
# builds (racecheck must report hazards) and the tiny tool controls (r18/rev/san_ctrl).
set -u
cd /home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16/r19/rev
export CUDA_HOME=/usr/local/cuda-13.4 PATH=/usr/local/cuda-13.4/bin:$PATH
PY=/home/yannic/Documents/Repos/MuseSparkKernelChallenge/.venv-judge/bin/python
CS="compute-sanitizer --print-limit 3 --kernel-name regex=mkw"
TW=$1
ITEMS="40:normal:H4:(2,1,128,8,1);128:skewed:H16:(2,1,128,8,1);200:normal:(2,1,128,8,1):(2,1,128,8,1);300:skewed:(4,1,64,6,1):(4,1,64,6,1)"
echo "=== racecheck exact (expect 0 hazards)"
timeout 3000 $CS --tool racecheck --racecheck-report hazard $PY san_mkw.py $TW "$ITEMS" 2>&1 | grep -v "^\[\|Warn" | tail -6
echo "=== racecheck POSITIVE CONTROL: per-step barrier removed (expect hazards)"
MKW_REVNOSTEPBAR=1 timeout 3000 $CS --tool racecheck --racecheck-report hazard $PY san_mkw.py $TW "200:normal:(2,1,128,8,1):(2,1,128,8,1)" 2>&1 | grep -i "hazard\|RACECHECK SUMMARY\|error" | head -4
echo "=== racecheck POSITIVE CONTROL: per-task barrier removed (expect hazards)"
MKW_REVNOTASKBAR=1 timeout 3000 $CS --tool racecheck --racecheck-report hazard $PY san_mkw.py $TW "300:skewed:(4,1,64,6,1):(4,1,64,6,1)" 2>&1 | grep -i "hazard\|RACECHECK SUMMARY\|error" | head -4
echo "=== memcheck exact (expect 0 errors)"
timeout 3000 $CS --tool memcheck $PY san_mkw.py $TW "$ITEMS;1300:normal:(2,1,64,6,2):(2,1,64,6,2)" 2>&1 | grep -v "^\[\|Warn" | tail -8
echo "=== synccheck exact (expect 0 errors)"
timeout 3000 $CS --tool synccheck $PY san_mkw.py $TW "$ITEMS" 2>&1 | grep -v "^\[\|Warn" | tail -6
echo "=== tool positive controls (expect errors / hazards)"
R18=../../r18/rev
compute-sanitizer --tool synccheck $R18/san_ctrl sync 2>&1 | grep -i "ERROR SUMMARY"
compute-sanitizer --tool memcheck $R18/san_ctrl mem 2>&1 | grep -i "ERROR SUMMARY"
compute-sanitizer --tool racecheck --racecheck-report hazard $R18/san_ctrl race 2>&1 | grep -i "RACECHECK SUMMARY\|hazard" | head -2
echo GATE_SAN_DONE
