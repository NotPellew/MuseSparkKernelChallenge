#!/usr/bin/env bash
# Run under the managed pinned CPU job after a clean candidate build.
set -eu
b=$(realpath "$(dirname "$0")/..")
py="$PWD/.venv-judge/bin/python"
scratch=${DEV_JOB_SCRATCH:?}
e="$b/evidence"
test "$(awk '/MemAvailable/{print $2}' /proc/meminfo)" -ge 10485760
export MAX_JOBS=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
OKC_MEM=8G dev/gpurun "$py" -B "$b/tests/plan_limits_gpu.py" "$scratch/cand" "$e/plan_limits_gpu.json" > "$e/plan_limits_gpu.log" 2>&1
bash "$b/build/check_box_tree.sh" > "$e/box_tree.log" 2>&1
OKC_MEM=8G dev/gpurun "$py" -B "$b/analysis/local_plan.py" --b-md5 8f97133774f5acf97cd6e2a034392291 --out "$scratch/plan_timing" > "$e/local_plan.log" 2>&1
mkdir "$e/local_plan"
# Raw traces remain local and git-ignored. The compact tables, clocks and
# trace digests travel with the packet.
printf '%s\n' '*.trace.json' > "$e/local_plan/.gitignore"
cp "$scratch"/plan_timing/* "$e/local_plan/"
(cd "$e/local_plan" && sha256sum *.trace.json > raw_sha256.txt)
