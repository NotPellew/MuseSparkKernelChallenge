#!/usr/bin/env bash
# lab7 local validation: all emulation configs x 12 shapes (eager + graph replays), lab dry run, protocol racecheck
# (synchronous-copy build), memcheck, synccheck
set -u
cd "$(dirname "$0")/.."
export CUDA_HOME=/usr/local/cuda-13.4 PATH=/usr/local/cuda-13.4/bin:$PATH
PY=../../.venv-judge/bin/python
LAB=${1:-r9/cand_r9_lab7.py}
echo "=== test"; timeout 2400 $PY -u r9/test_wv9.py $LAB 2>&1 | grep -v "^\[" | grep -v " OK$\|ran (diag)"
echo "=== lab dry run"; timeout 900 $PY -u r9/run_lab_local.py $LAB 2>&1 | grep -v "^\[" | grep -E "FINAL|failed|Error|PROF|done"
echo "=== syncload racecheck"; R9_LINEINFO=1 R9_SYNCLOAD=1 timeout 2400 compute-sanitizer --tool racecheck --print-limit 6 --kernel-name kns=wv9 $PY -u r9/racecheck_wv9.py $LAB 2>&1 | grep -v "^\[" | grep -E "RACECHECK SUMMARY|Race reported|and (Read|Write)|done" | head -20
echo "=== memcheck"; timeout 2400 compute-sanitizer --tool memcheck --kernel-name kns=wv9 $PY -u r9/racecheck_wv9.py $LAB 2>&1 | grep -v "^\[" | tail -2
echo "=== synccheck"; timeout 2400 compute-sanitizer --tool synccheck --kernel-name kns=wv9 $PY -u r9/racecheck_wv9.py $LAB 2>&1 | grep -v "^\[" | tail -2
echo "=== end"
