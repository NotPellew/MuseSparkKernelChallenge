#!/usr/bin/env bash
# lab2: emulation tests, lab dry run, racecheck detail per config family, sync/memcheck
set -u
cd "$(dirname "$0")/.."
export CUDA_HOME=/usr/local/cuda-13.4 PATH=/usr/local/cuda-13.4/bin:$PATH R9_LINEINFO=1
PY=../../.venv-judge/bin/python
LAB=${1:-r9/cand_r9_lab2.py}
echo "=== racecheck detail sync"; timeout 600 compute-sanitizer --tool racecheck --print-limit 6 --kernel-name kns=wv9 $PY -u r9/race_detail.py $LAB '(64, 3, 1, 0, 0)' 2 2>&1 | grep -v "^\[" | head -80
echo "=== racecheck detail ovl"; timeout 600 compute-sanitizer --tool racecheck --print-limit 4 --kernel-name kns=wv9 $PY -u r9/race_detail.py $LAB '(64, 3, 1, 1, 0)' 2 2>&1 | grep -v "^\[" | grep -E "RACECHECK SUMMARY|Error|hazard|at 0x|wv9.cu" | head -30
echo "=== racecheck detail tu"; timeout 600 compute-sanitizer --tool racecheck --print-limit 4 --kernel-name kns=wv9 $PY -u r9/race_detail.py $LAB '(64, 3, 2, 1, 32)' 5 2>&1 | grep -v "^\[" | grep -E "RACECHECK SUMMARY|Error|hazard|at 0x|wv9.cu" | head -30
echo "=== test"; timeout 1200 $PY -u r9/test_wv9.py $LAB 2>&1 | grep -v "^\["
echo "=== lab dry run"; timeout 600 $PY -u r9/run_lab_local.py $LAB 2>&1 | grep -v "^\["
echo "=== synccheck"; timeout 900 compute-sanitizer --tool synccheck --kernel-name kns=wv9 $PY -u r9/racecheck_wv9.py $LAB 2>&1 | grep -v "^\[" | tail -4
echo "=== memcheck"; timeout 900 compute-sanitizer --tool memcheck --kernel-name kns=wv9 $PY -u r9/racecheck_wv9.py $LAB 2>&1 | grep -v "^\[" | tail -4
echo "=== end"
