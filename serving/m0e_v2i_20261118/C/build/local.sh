#!/bin/bash
# Invoke with A's managed.sh in the CPU-pinned dev-job.
set -u
packet=$(realpath "$(dirname "$0")/..")
log="$packet/evidence"
tree="$DEV_JOB_SCRATCH/cand"
py="$PWD/.venv-judge/bin/python"
export MAX_JOBS=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
failed=0
check() {
    local name=$1
    shift
    "$@" >"$log/$name.log" 2>&1
    local rc=$?
    echo "$name rc=$rc"
    (( rc == 0 )) || failed=1
}
available() { test "$(awk '/MemAvailable/{print $2}' /proc/meminfo)" -ge 10485760; }
gpu() { available && OKC_MEM=8G dev/gpurun "$@"; }
check persistent_cpu python3 -B "$packet/tests/persistent_cpu.py" "$tree"
check triton_sm90 env CUDA_VISIBLE_DEVICES= "$py" -B "$packet/tests/triton_compile.py" "$tree" "$log/triton_sm90.json"
check grouped_gpu gpu "$py" -B "$packet/tests/grouped_gpu.py" "$tree" "$log/grouped_gpu.json"
check arithmetic_gpu gpu "$py" -B "$packet/tests/arithmetic_gpu.py" "$tree" "$log/arithmetic_gpu.json"
check arithmetic_production gpu "$py" -B "$packet/tests/arithmetic_gpu.py" "$tree" "$log/arithmetic_production.json" --production-split
check plan_limits_gpu gpu "$py" -B "$packet/tests/plan_limits_gpu.py" "$tree" "$log/plan_limits_gpu.json"
check box_stub gpu "$py" -B "$packet/box/stub_gpu.py"
exit "$failed"
