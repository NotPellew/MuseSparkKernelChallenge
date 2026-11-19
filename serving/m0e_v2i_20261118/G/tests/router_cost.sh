#!/bin/bash
# Run the projection-only benchmark on F and the exact G stage tree.
set -euo pipefail
packet=$(realpath "$(dirname "$0")/..")
scratch=${DEV_JOB_SCRATCH:?}
out="$packet/evidence"
if [[ "${1:-}" == --idle ]]; then
    out="$out/idle"
    mkdir -p "$out"
fi
baseline=$scratch/f
candidate=$scratch/${V2I_STAGE_DIR:?}/tree_v2g
work=$(mktemp -d "$scratch/router-cost.XXXXXXXX")
mkdir -p "$work/tmp"
python3 -B "$packet/tests/router_fetch.py"
dev-job slots
free -g
test "$(awk '/MemAvailable/{print $2}' /proc/meminfo)" -ge 10485760
image=lmsysorg/sglang@sha256:f832b5c39559c9caa900b22ad37c76fcce66470676855c42052102c537812f1f
OKC_MEM=8G OKC_SKIP_STALE_LOCK_CLEANUP=1 dev/gpurun docker run --rm --gpus all --network none \
  --cpuset-cpus=6,7,14,15 --cpu-shares=2 --memory=8g --memory-swap=8g --shm-size=256m \
  --user "$(id -u):$(id -g)" -v "$packet/tests:/tests:ro" \
  -v "$baseline:/baseline:ro" -v "$candidate:/candidate:ro" -v "$scratch/e-router-weights:/weights:ro" -v "$work:/work" \
  -e PYTHONDONTWRITEBYTECODE=1 -e HOME=/work -e TMPDIR=/work/tmp -e XDG_CACHE_HOME=/work/cache \
  -e TRITON_CACHE_DIR=/work/triton -e TORCH_EXTENSIONS_DIR=/work/ext -e MAX_JOBS=1 -e OMP_NUM_THREADS=1 \
  --entrypoint /usr/bin/nice "$image" -n 19 python3 -B /tests/router_cost.py \
  --parent /baseline --candidate /candidate --weights /weights --work /work \
  --md5 "$(md5sum "$packet/patch.diff" | cut -d" " -f1)"
cp "$work/router_cost.json" "$work/router_kernels.csv" "$out/"
python3 -I -B "$packet/analysis/profile_router.py" "$out"
echo "ROUTER_COST_SCRATCH $work"
