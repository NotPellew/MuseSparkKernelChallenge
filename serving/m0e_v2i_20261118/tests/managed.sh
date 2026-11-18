#!/bin/bash
# Invoke inside the CPU-pinned dev-job. All caches and the Docker wrapper are private.
set -euo pipefail
s="$DEV_JOB_SCRATCH"
mkdir -p "$s/bin"
cat > "$s/bin/docker" <<'DOCKER'
#!/bin/bash
if [[ $1 == run ]]; then
    shift
    args=("$@")
    for i in "${!args[@]}"; do
        case "${args[i]}" in
            --memory=10g) args[i]=--memory=8g ;;
            --memory-swap=10g) args[i]=--memory-swap=8g ;;
        esac
    done
    exec /usr/bin/docker run --cpuset-cpus=6,7,14,15 --cpu-shares=2 "${args[@]}"
fi
exec /usr/bin/docker "$@"
DOCKER
chmod +x "$s/bin/docker"
export XDG_CACHE_HOME="$s/cache" TRITON_CACHE_DIR="$s/triton" TORCH_EXTENSIONS_DIR="$s/ext" CUDA_CACHE_PATH="$s/cuda" OKC_SKIP_STALE_LOCK_CLEANUP=1
export RUFF_CACHE_DIR="$s/ruff" MPLCONFIGDIR="$s/mpl" TRITON_HOME="$s/tritonhome" PYTHONPYCACHEPREFIX="$s/pyc" PATH="$s/bin:$PATH"
test "$(awk '/MemAvailable/{print $2}' /proc/meminfo)" -ge 10485760
exec "$@"
