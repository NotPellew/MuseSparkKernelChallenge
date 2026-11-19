#!/bin/bash
# Run inside the existing CPU-pinned dev-job, with a B-applied and E-applied tree.
set -euo pipefail
packet=$(realpath "$(dirname "$0")/..")
scratch=${DEV_JOB_SCRATCH:?}
baseline=${1:-$scratch/b}
candidate=${2:-$scratch/e}
work=$(mktemp -d "$scratch/router-probe.XXXXXXXX")
mkdir -p "$work/tmp"
python3 -B "$packet/tests/router_fetch.py"
dev-job slots
free -g
test "$(awk '/MemAvailable/{print $2}' /proc/meminfo)" -ge 10485760
config="$PWD/serving/tools/tiny_muse_297e54fd/ref/meta-models_Muse-Spark-Open-816B-A42B-NVFP4_config.json"
image=lmsysorg/sglang@sha256:f832b5c39559c9caa900b22ad37c76fcce66470676855c42052102c537812f1f
set +e
OKC_MEM=8G OKC_SKIP_STALE_LOCK_CLEANUP=1 dev/gpurun docker run --rm --gpus all --network none \
  --cpuset-cpus=6,7,14,15 --cpu-shares=2 --memory=8g --memory-swap=8g --shm-size=256m \
  --user "$(id -u):$(id -g)" -v "$packet/tests:/tests:ro" -v "$config:/config.json:ro" \
  -v "$baseline:/baseline:ro" -v "$candidate:/candidate:ro" -v "$scratch/e-router-weights:/weights:ro" -v "$work:/work" \
  -e PYTHONDONTWRITEBYTECODE=1 -e HOME=/work -e TMPDIR=/work/tmp -e XDG_CACHE_HOME=/work/cache \
  -e TRITON_CACHE_DIR=/work/triton -e TORCH_EXTENSIONS_DIR=/work/ext -e MAX_JOBS=1 -e OMP_NUM_THREADS=1 \
  --entrypoint /usr/bin/nice "$image" -n 19 python3 -B /tests/router_gpu.py \
  --baseline /baseline --candidate /candidate --weights /weights --config /config.json \
  --out /work/router_results.json
status=$?
set -e
if [[ -f "$work/router_results.json" ]]; then cp "$work/router_results.json" "$packet/evidence/router_results.json"; fi
echo "ROUTER_SCRATCH $work"
exit "$status"
