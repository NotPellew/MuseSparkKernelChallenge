#!/usr/bin/env bash
# one GPU-lock acquisition: emulation tests, lab dry run, compute-sanitizer racecheck/synccheck on WV9 kernels
set -u
cd "$(dirname "$0")/.."
export CUDA_HOME=/usr/local/cuda-13.4 PATH=/usr/local/cuda-13.4/bin:$PATH
PY=../../.venv-judge/bin/python
LAB=${1:-r9/cand_r9_lab1.py}
echo "=== test"; timeout 900 $PY -u r9/test_wv9.py $LAB 2>&1 | grep -v "^\["
echo "=== lab dry run"; timeout 600 $PY -u r9/run_lab_local.py $LAB 2>&1 | grep -v "^\["
echo "=== racecheck"; timeout 900 compute-sanitizer --tool racecheck --kernel-name kns=wv9 $PY -u r9/racecheck_wv9.py $LAB 2>&1 | grep -v "^\[" | tail -15
echo "=== synccheck"; timeout 900 compute-sanitizer --tool synccheck --kernel-name kns=wv9 $PY -u r9/racecheck_wv9.py $LAB 2>&1 | grep -v "^\[" | tail -6
echo "=== memcheck"; timeout 900 compute-sanitizer --tool memcheck --kernel-name kns=wv9 $PY -u r9/racecheck_wv9.py $LAB 2>&1 | grep -v "^\[" | tail -6
echo "=== end"
