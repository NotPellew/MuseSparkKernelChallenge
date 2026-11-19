#!/bin/bash
# Run from the pinned dev-job after dev-job's single heavy slot is available.
set -euo pipefail
packet=$(realpath "$(dirname "$0")/..")
scratch=${DEV_JOB_SCRATCH:?}
work=$(mktemp -d "$scratch/boundary-probe.XXXXXXXX")
mkdir "$work/tmp"
dev-job slots
free -g
test "$(awk '/MemAvailable/{print $2}' /proc/meminfo)" -ge 10485760
image=lmsysorg/sglang@sha256:f832b5c39559c9caa900b22ad37c76fcce66470676855c42052102c537812f1f
OKC_MEM=8G OKC_SKIP_STALE_LOCK_CLEANUP=1 dev/gpurun docker run --rm --gpus all --network none \
    --cpuset-cpus=6,7,14,15 --cpu-shares=2 --memory=8g --memory-swap=8g --shm-size=256m \
    --user "$(id -u):$(id -g)" -v "$packet/tests:/tests:ro" -v "$scratch/base:/base:ro" -v "$work:/work" \
    -e HOME=/work -e TMPDIR=/work/tmp -e XDG_CACHE_HOME=/work/cache -e PYTHONDONTWRITEBYTECODE=1 \
    -e MAX_JOBS=1 -e CMAKE_BUILD_PARALLEL_LEVEL=1 -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
    -e TRITON_CACHE_DIR=/work/triton -e TORCH_EXTENSIONS_DIR=/work/ext -e CUDA_CACHE_PATH=/work/cuda \
    --entrypoint /usr/bin/nice "$image" -n 19 python3 -B /tests/boundary_gpu.py --work /work --base /base
cp "$work/boundary_results.json" "$packet/evidence/"
python3 -B "$packet/tests/boundary_gpu_profile.py" "$work" "$packet/evidence"
echo "BOUNDARY_PROBE_RESULTS $work"
