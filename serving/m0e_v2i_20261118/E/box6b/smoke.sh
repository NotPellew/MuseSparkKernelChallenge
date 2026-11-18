#!/bin/bash
set -euo pipefail
box=$(realpath "$(dirname "$0")")
out=$(mktemp -d "${DEV_JOB_SCRATCH:?}/nsys.XXXXXX")
echo "$out"
dev-job slots
free -g
test "$(awk '/MemAvailable/{print $2}' /proc/meminfo)" -ge 10485760
OKC_MEM=8G OKC_SKIP_STALE_LOCK_CLEANUP=1 dev/gpurun docker run --rm --gpus all --network none --cpuset-cpus=6,7,14,15 --cpu-shares=2 --memory=8g --memory-swap=8g --user "$(id -u):$(id -g)" -v "$out:/work" -v "$box:/box:ro" -e PYTHONDONTWRITEBYTECODE=1 -e TRITON_CACHE_DIR=/work/triton -e MAX_JOBS=1 -e HOME=/work -e TMPDIR=/work -e OMP_NUM_THREADS=1 -e NSYS_NVTX_PROFILER_REGISTER_ONLY=0 --entrypoint /usr/bin/nice lmsysorg/sglang@sha256:f832b5c39559c9caa900b22ad37c76fcce66470676855c42052102c537812f1f -n 19 ionice -c3 bash -ec '
nsys profile -t cuda,nvtx,osrt --osrt-threshold=50000 --sample=none --cpuctxsw=none --cuda-graph-trace=node:nvtx-precapture --capture-range=nvtx --nvtx-capture=E_CAPTURE --capture-range-end=stop --wait=all -o /work/probe python3 -B /box/smoke_gpu.py
nsys export --type sqlite -o /work/probe.sqlite /work/probe.nsys-rep'

PYTHONDONTWRITEBYTECODE=1 python3 -B - "$box" "$out" <<'PY'
from pathlib import Path
import sys
sys.path.insert(0,sys.argv[1])
from trace import analyze
out=Path(sys.argv[2]); _,marks=analyze(out/"probe.sqlite",out,"B",devices=1,smoke=True)
print("LOCAL_GRAPH_MARKER_INTERVALS",len(marks))
PY
