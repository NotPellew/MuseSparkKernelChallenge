#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."
export CUDA_HOME=/usr/local/cuda-13.4 PATH=/usr/local/cuda-13.4/bin:$PATH
PY=../../.venv-judge/bin/python
C=${1:-r10/cand_r10_t.py}
echo "== memcheck (all kernels)"
compute-sanitizer --tool memcheck $PY r10/san_mt.py "$C" 2>&1 | grep -E "ERROR SUMMARY|done|Error|^[0-9]" | head -12
for tool in synccheck racecheck; do
  echo "== $tool (merge_t)"
  compute-sanitizer --tool $tool --kernel-name kns=merge_t $PY r10/san_mt.py "$C" 2>&1 | grep -E "ERROR SUMMARY|RACECHECK SUMMARY|done|Error" | head -4
done
