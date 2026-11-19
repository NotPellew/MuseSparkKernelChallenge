#!/bin/bash
set -euo pipefail
d=$(realpath "$(dirname "$0")/..")
s=${DEV_JOB_SCRATCH:?}
mkdir -p "$s/bin"
install -m755 "$d/tests/docker_wrapper.py" "$s/bin/docker.new"
mv -f "$s/bin/docker.new" "$s/bin/docker"
export XDG_CACHE_HOME="$s/cache" TRITON_CACHE_DIR="$s/triton" TORCH_EXTENSIONS_DIR="$s/ext" CUDA_CACHE_PATH="$s/cuda" OKC_SKIP_STALE_LOCK_CLEANUP=1
export RUFF_CACHE_DIR="$s/ruff" MPLCONFIGDIR="$s/mpl" TRITON_HOME="$s/tritonhome" PYTHONPYCACHEPREFIX="$s/pyc" PATH="$s/bin:$PATH"
export MAX_JOBS=1
dev-job slots
free -g
test "$(awk '/MemAvailable/{print $2}' /proc/meminfo)" -ge 10485760
exec "$@"
