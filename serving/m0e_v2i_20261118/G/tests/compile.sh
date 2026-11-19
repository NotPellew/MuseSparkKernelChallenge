#!/bin/bash
set -euo pipefail
s=${DEV_JOB_SCRATCH:?}
packet=$(realpath "$(dirname "$0")/../../B")
test "$(awk '/MemAvailable/{print $2}' /proc/meminfo)" -ge 10485760
dev-job slots
free -g
mkdir -p "$s/e-compile/ext" "$s/e-compile/tmp"
export MAX_JOBS=1 OKC_SKIP_STALE_LOCK_CLEANUP=1 OKC_MEM=8G
exec dev/gpurun docker run --rm --read-only --network none --cpuset-cpus=6,7,14,15 --cpu-shares=2 \
  --memory=8g --memory-swap=8g --user "$(id -u):$(id -g)" \
  -v "$s/e-compile:/work" -v "$s/${V2I_STAGE_DIR:?}/tree_v2g:/source:ro" -v "$packet/build:/scripts:ro" \
  -e TMPDIR=/work/tmp -e XDG_CACHE_HOME=/work/cache -e TORCH_EXTENSIONS_DIR=/work/ext \
  -e TORCH_CUDA_ARCH_LIST=9.0a -e CUDA_HOME=/usr/local/cuda -e MAX_JOBS=1 -e PYTHONDONTWRITEBYTECODE=1 \
  --entrypoint /bin/bash lmsysorg/sglang@sha256:f832b5c39559c9caa900b22ad37c76fcce66470676855c42052102c537812f1f \
  -c 'set -e; /usr/local/cuda/bin/nvcc --version; exec nice -n 19 python3 /scripts/compile.py /source/python/sglang/srt/layers/moe/muse_spark_wgs/build.py'
