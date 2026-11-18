#!/usr/bin/env bash
set -eu
s=${DEV_JOB_SCRATCH:?}
b=$(realpath "$(dirname "$0")/..")
mkdir -p "$s/baseline/ext" "$s/baseline/tmp"
python3 -B "$b/build/compare_codegen.py" extract "$s/frozen"
sed 's/for prmt, sc6 in ((True, True), (True, False), (False, False)):/for prmt, sc6 in [(True, True)]:/' "$b/build/compile.py" > "$s/baseline/base_compile.py"
test "$(awk '/MemAvailable/{print $2}' /proc/meminfo)" -ge 10485760
OKC_MEM=8G MAX_JOBS=1 dev/gpurun docker run --rm --read-only --network none --cpuset-cpus=6,7,14,15 --cpu-shares=2 \
    --memory=8g --memory-swap=8g --user "$(id -u):$(id -g)" -v "$s/baseline:/work" -v "$s/frozen:/source:ro" \
    -e TMPDIR=/work/tmp -e XDG_CACHE_HOME=/work/cache -e TORCH_EXTENSIONS_DIR=/work/ext \
    -e TORCH_CUDA_ARCH_LIST=9.0a -e CUDA_HOME=/usr/local/cuda -e MAX_JOBS=1 -e PYTHONDONTWRITEBYTECODE=1 \
    --entrypoint /bin/bash lmsysorg/sglang@sha256:f832b5c39559c9caa900b22ad37c76fcce66470676855c42052102c537812f1f \
    -c 'exec nice -n 19 python3 /work/base_compile.py /source/python/sglang/srt/layers/moe/muse_spark_wgs/build.py'
python3 -B "$b/build/compare_codegen.py" count "$s"
