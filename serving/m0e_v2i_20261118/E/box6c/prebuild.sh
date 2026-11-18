#!/usr/bin/env bash
# Run inside the assigned CPU dev-job. No CUDA device is mounted.
set -euo pipefail
box=$(realpath "$(dirname "$0")")
arms=$(realpath "$box/../..")
scratch=${DEV_JOB_SCRATCH:?}
cache="$scratch/cold-cache"
dist="$scratch/prebuild-dist"
mkdir -p "$cache" "$dist"
dev-job slots
free -g
test "$(awk '/MemAvailable/{print $2}' /proc/meminfo)" -ge 10485760
image=lmsysorg/sglang@sha256:f832b5c39559c9caa900b22ad37c76fcce66470676855c42052102c537812f1f
container() {
    local mount=$1 action=$2
    docker run --rm --pull=never --network none --cpuset-cpus=6,7,14,15 --cpu-shares=2 --memory=8g --memory-swap=8g \
      -v "$mount:/compile" -v "$dist:/emit" -v "$box:/packet:ro" -v "$arms/B/patch.diff:/arms/B/patch.diff:ro" \
      -v "$arms/B/evidence/tree.md5:/arms/B/evidence/tree.md5:ro" \
      -e MAX_JOBS=1 -e CMAKE_BUILD_PARALLEL_LEVEL=1 -e OMP_NUM_THREADS=1 -e CUDA_HOME=/usr/local/cuda \
      -e TORCH_CUDA_ARCH_LIST=9.0a -e TORCH_EXTENSIONS_DIR=/compile/extensions -e SGLANG_JIT_CACHE_DIR=/compile/jit \
      -e TRITON_CACHE_DIR=/compile/triton -e PYTHONDONTWRITEBYTECODE=1 --entrypoint /usr/bin/nice "$image" \
      -n 19 ionice -c3 bash -euc '
        mkdir /out
        python3 -B /packet/setup.py B
        export LD_LIBRARY_PATH=/usr/local/cuda/lib64/stubs:$LD_LIBRARY_PATH
        if [[ "$1" == build ]]; then
            python3 -Bu /packet/compile.py wgs
            python3 -Bu /packet/compile.py sgl
            python3 -Bu /packet/prebuild_triton.py
            python3 -Bu /packet/compile.py package
        else
            python3 -Bu /packet/compile.py verify
        fi' box "$action"
}
container "$cache" build
restore=$(mktemp -d "$scratch/restore.XXXXXXXX")
tar --no-same-owner -xzf "$dist/cache.tar.gz" -C "$restore"
before=$(sha256sum "$restore"/extensions/*/.ninja_log)
container "$restore" verify
after=$(sha256sum "$restore"/extensions/*/.ninja_log)
[[ "$before" == "$after" ]]  # Ninja records every actual object compile and link.
install -m 0644 "$dist/cache.tar.gz" "$dist/cache-inventory.json" "$box"
