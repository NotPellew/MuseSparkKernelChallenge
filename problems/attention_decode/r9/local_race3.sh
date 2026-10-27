#!/usr/bin/env bash
# racecheck of the WV9 barrier protocol: (1) synchronous-copy build (plain mbarrier arrives), all hazards must be 0;
# (2) the real cp.async build with --racecheck-memcpy-async no (only non-async-copy hazards remain)
set -u
cd "$(dirname "$0")/.."
export CUDA_HOME=/usr/local/cuda-13.4 PATH=/usr/local/cuda-13.4/bin:$PATH R9_LINEINFO=1
PY=../../.venv-judge/bin/python
LAB=${1:-r9/cand_r9_lab3.py}
echo "=== syncload racecheck (all emu configs, 2 shapes)"
R9_SYNCLOAD=1 timeout 1200 compute-sanitizer --tool racecheck --print-limit 6 --kernel-name kns=wv9 $PY -u r9/racecheck_wv9.py $LAB 2>&1 | grep -v "^\[" | grep -E "RACECHECK SUMMARY|Race reported|and (Read|Write)|^\(|done" | head -40
echo "=== cp.async racecheck, memcpy-async checks off"
timeout 1200 compute-sanitizer --tool racecheck --racecheck-memcpy-async no --print-limit 6 --kernel-name kns=wv9 $PY -u r9/racecheck_wv9.py $LAB 2>&1 | grep -v "^\[" | grep -E "RACECHECK SUMMARY|Race reported|and (Read|Write)|done" | head -30
echo "=== end"
