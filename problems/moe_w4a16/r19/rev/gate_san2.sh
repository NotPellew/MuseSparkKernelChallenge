#!/usr/bin/env bash
# sanitizer gate part 2 (small sizes so racecheck stays fast): HD hybrid exact, positive controls, memcheck, synccheck
set -u
cd /home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16/r19/rev
export CUDA_HOME=/usr/local/cuda-13.4 PATH=/usr/local/cuda-13.4/bin:$PATH
PY=/home/yannic/Documents/Repos/MuseSparkKernelChallenge/.venv-judge/bin/python
CS="compute-sanitizer --print-limit 3 --kernel-name regex=mkw"
TW=c_local_hook2.py
IT="24:normal:HD4:(2,1,128,8,1);128:skewed:HD16:(2,1,128,8,1);40:all8:H0:(2,1,128,8,1);1100:dup:(2,1,64,6,2):(2,1,64,6,2)"
echo "=== racecheck exact, HD / thr0 hybrid + one-pass (expect 0 hazards)"
timeout 3000 $CS --tool racecheck --racecheck-report hazard $PY san_mkw.py $TW "$IT" 2>&1 | grep -v "^\[\|Warn" | tail -6
echo "=== racecheck POSITIVE CONTROL: per-step barrier removed, bs 12 W128 (expect hazards)"
MKW_REVNOSTEPBAR=1 timeout 2000 $CS --tool racecheck --racecheck-report hazard $PY san_mkw.py $TW "12:normal:(2,1,128,8,1):(2,1,128,8,1)" 2>&1 | grep -i "RACECHECK SUMMARY\|error" | head -3
echo "=== racecheck POSITIVE CONTROL: per-task barrier removed, bs 12 W128 (expect hazards)"
MKW_REVNOTASKBAR=1 timeout 2000 $CS --tool racecheck --racecheck-report hazard $PY san_mkw.py $TW "12:normal:(2,1,128,8,1):(2,1,128,8,1)" 2>&1 | grep -i "RACECHECK SUMMARY\|error" | head -3
echo "=== memcheck exact (expect 0 errors)"
timeout 3000 $CS --tool memcheck $PY san_mkw.py $TW "$IT;300:skewed:(2,1,128,8,1):(2,1,128,8,1)" 2>&1 | grep -v "^\[\|Warn" | tail -7
echo "=== synccheck exact (expect 0 errors)"
timeout 3000 $CS --tool synccheck $PY san_mkw.py $TW "$IT" 2>&1 | grep -v "^\[\|Warn" | tail -6
echo "=== tool positive controls (expect errors / hazards)"
R18=../../r18/rev
compute-sanitizer --tool synccheck $R18/san_ctrl sync 2>&1 | grep -i "ERROR SUMMARY"
compute-sanitizer --tool memcheck $R18/san_ctrl mem 2>&1 | grep -i "ERROR SUMMARY"
compute-sanitizer --tool racecheck --racecheck-report hazard $R18/san_ctrl race 2>&1 | grep -i "RACECHECK SUMMARY" | head -2
echo GATE_SAN2_DONE
