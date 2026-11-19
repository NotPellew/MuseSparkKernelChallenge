#!/bin/bash
# Run on the final applied tree inside the CPU-pinned, managed job.
set -euo pipefail
d=$(realpath "$(dirname "$0")/..")
b="$d/../B"
tree="$DEV_JOB_SCRATCH/${V2I_STAGE_DIR:?}/tree_v2g"
py="$PWD/.venv-judge/bin/python"
out="$d/evidence/inherited"
mkdir "$out"
export MAX_JOBS=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
courtesy() { dev-job slots; free -g; test "$(awk '/MemAvailable/{print $2}' /proc/meminfo)" -ge 10485760; }
gpu() { courtesy && OKC_MEM=8G dev/gpurun "$@"; }
courtesy
python3 -B "$b/tests/persistent_cpu.py" "$tree" >"$out/persistent.log"
courtesy
CUDA_VISIBLE_DEVICES= "$py" -B "$b/tests/triton_compile.py" "$tree" "$out/triton_sm90.json" >"$out/triton.log"
gpu "$py" -B "$b/tests/grouped_gpu.py" "$tree" "$out/grouped.json" >"$out/grouped.log"
gpu "$py" -B "$b/tests/arithmetic_gpu.py" "$tree" "$out/arithmetic.json" >"$out/arithmetic.log"
gpu "$py" -B "$b/tests/arithmetic_gpu.py" "$tree" "$out/production.json" --production-split >"$out/production.log"
gpu "$py" -B "$b/tests/plan_limits_gpu.py" "$tree" "$out/limits.json" >"$out/limits.log"
echo INHERITED_PASS
