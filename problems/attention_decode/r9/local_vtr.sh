#!/usr/bin/env bash
# VTR (decoupled V^T ring) local validation: emulation tests of the VTR configs (+ the F1 config family), dry run,
# protocol racecheck (sync-load build), memcheck
set -u
cd "$(dirname "$0")/.."
export CUDA_HOME=/usr/local/cuda-13.4 PATH=/usr/local/cuda-13.4/bin:$PATH
PY=../../.venv-judge/bin/python
LAB=${1:-r9/cand_r9_lab5.py}
echo "=== test (VTR + NLD2 configs)"; timeout 1500 $PY -u r9/test_wv9.py $LAB "[(64, 3, 2, 1, 64), (64, 3, 2, 0, 64), (64, 2, 2, 1, 96), (64, 2, 1, 1, 65), (64, 3, 2, 1, 0), (64, 3, 2, 1, 32)]" 2>&1 | grep -v "^\[" | grep -v " OK$"
echo "=== syncload racecheck"; R9_LINEINFO=1 R9_SYNCLOAD=1 timeout 1500 compute-sanitizer --tool racecheck --print-limit 6 --kernel-name kns=wv9 $PY -u r9/racecheck_wv9.py $LAB 2>&1 | grep -v "^\[" | grep -E "RACECHECK SUMMARY|Race reported|and (Read|Write)|done" | head -20
echo "=== memcheck"; timeout 1500 compute-sanitizer --tool memcheck --kernel-name kns=wv9 $PY -u r9/racecheck_wv9.py $LAB 2>&1 | grep -v "^\[" | tail -3
echo "=== synccheck"; timeout 1500 compute-sanitizer --tool synccheck --kernel-name kns=wv9 $PY -u r9/racecheck_wv9.py $LAB 2>&1 | grep -v "^\[" | tail -3
echo "=== end"
