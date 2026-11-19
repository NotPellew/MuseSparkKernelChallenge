#!/bin/bash
# CPU-only probe. Invoke through the already pinned dev-job session.
set -euo pipefail
d=$(realpath "$(dirname "$0")/..")
base=${MQ_PROBE_BASE:-${DEV_JOB_SCRATCH:?}/base}
tree=${MQ_PROBE_TREE:-${DEV_JOB_SCRATCH:?}/d_size}
candidate=
tag=$(date -u +%Y%m%dT%H%M%SZ)
rest=()
while (($#)); do
    case "$1" in
        --candidate) candidate=$(realpath "${2:?}"); shift 2 ;;
        --tree) tree=$(realpath "${2:?}"); shift 2 ;;
        --tag) tag=${2:?}; shift 2 ;;
        *) rest+=("$1"); shift ;;
    esac
done
[[ "$tag" =~ ^[A-Za-z0-9_.-]+$ ]]
test -f "$base/python/sglang/srt/managers/scheduler_components/request_receiver.py"
receiver=python/sglang/srt/managers/scheduler_components/request_receiver.py
parallel=python/sglang/srt/distributed/parallel_state.py
mq=python/sglang/srt/distributed/device_communicators/shm_broadcast.py
common=python/sglang/srt/utils/common.py
for file in "$receiver" "$parallel" "$mq" "$common"; do test -f "$tree/$file"; done
w=$(mktemp -d "${DEV_JOB_SCRATCH:?}/mq-probe.XXXXXX")
mkdir "$w/tmp" "$w/home"
out="$d/evidence/mq-$tag"
mkdir "$out"  # Refuse to reuse evidence directories.
extra_mount=()
extra_args=()
if [[ -n "$candidate" ]]; then
    test -f "$candidate"
    extra_mount=(-v "$candidate:/candidate.py:ro")
    extra_args=(--candidate /candidate.py)
fi
image=lmsysorg/sglang@sha256:f832b5c39559c9caa900b22ad37c76fcce66470676855c42052102c537812f1f
# No GPU flag or GPU runner: runc and an isolated network with loopback only.
# The production MQ overflow socket and Gloo use this container's localhost.
docker run --rm --runtime=runc --network none --ipc=private --shm-size=128m \
    --cpuset-cpus=6,7,14,15 --cpu-shares=2 --memory=8g --memory-swap=8g \
    --user "$(id -u):$(id -g)" \
    -v "$base:/base:ro" -v "$base:/tree:ro" \
    -v "$tree/$receiver:/tree/$receiver:ro" -v "$tree/$parallel:/tree/$parallel:ro" -v "$tree/$mq:/tree/$mq:ro" \
    -v "$tree/$common:/tree/$common:ro" \
    -v "$d/tests:/tests:ro" -v "$w:/work" -v "$out:/out" \
    "${extra_mount[@]}" \
    -e HOME=/work/home -e TMPDIR=/work/tmp -e PYTHONPATH=/tree/python \
    -e PYTHONDONTWRITEBYTECODE=1 -e NVIDIA_VISIBLE_DEVICES=void \
    -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e NUMEXPR_NUM_THREADS=1 \
    -e SGLANG_USE_CPU_ENGINE=1 -e GLOO_SOCKET_IFNAME=lo -e MAX_JOBS=1 \
    --entrypoint /usr/bin/nice "$image" -n 19 \
    timeout --signal=TERM --kill-after=20s 1200s \
    python3 -B /tests/mq_probe.py --base /base --tree /tree --out /out "${extra_args[@]}" "${rest[@]}"
