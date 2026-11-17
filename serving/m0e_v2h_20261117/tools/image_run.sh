#!/usr/bin/env bash
# V2G: run one of this packet's tests in the release image (a generalisation of tools/node_image.sh): the pinned image
# by digest, --network none, the caller's uid, a read-only work dir holding only the tree's python/ and this packet's
# tests/*.py, only <out> writable.
#   bash image_run.sh <patched tree> <empty work dir> <out dir> cpu <test>.py [args...]
#   OKC_MEM=4G dev/gpurun bash image_run.sh <patched tree> <empty work dir> <out dir> gpu <test>.py [args...]
# cpu mode hides CUDA and pins the container (--cpuset-cpus=6,7,14,15 --cpu-shares=2); gpu mode: --gpus all with a
# container memory cap (the GPU lock is the caller's dev/gpurun). The test gets --out /out/<test>.json.
# Writes <out>/<test>.log and <out>/VERDICT (the test's last "<NAME> n/m OK" line and rc); exit = the test's.
set -uo pipefail
IMAGE=lmsysorg/sglang@sha256:f832b5c39559c9caa900b22ad37c76fcce66470676855c42052102c537812f1f
TREE="$(cd "$1" && pwd)"; W="$2"; OUT="$3"; MODE="$4"; TEST="$5"; shift 5
HERE="$(cd "$(dirname "$0")/.." && pwd)"
[[ "$MODE" == cpu || "$MODE" == gpu ]] || { echo "mode cpu or gpu" >&2; exit 2; }
[[ -d "$W" && -z "$(ls -A "$W")" ]] || { echo "want an existing empty work dir: $W" >&2; exit 2; }
[[ -f "$HERE/tests/$TEST" ]] || { echo "no test $TEST" >&2; exit 2; }
mkdir -p "$OUT"; OUT="$(cd "$OUT" && pwd)"; W="$(cd "$W" && pwd)"; NAME="${TEST%.py}"
docker image inspect "$IMAGE" > /dev/null 2>&1 || { echo "IMAGE_RUN NO_IMAGE: $IMAGE is not on this machine" | tee "$OUT/VERDICT"; exit 3; }
mkdir -p "$W/tests" && cp -a "$TREE/python" "$W/python" && cp "$HERE"/tests/*.py "$W/tests/" \
  || { echo "IMAGE_RUN SETUP_FAILED" | tee "$OUT/VERDICT"; exit 3; }
if [[ "$MODE" == gpu ]]; then
  DEV=(--gpus all --memory=10g --memory-swap=10g)
else
  DEV=(-e CUDA_VISIBLE_DEVICES= --cpuset-cpus=6,7,14,15 --cpu-shares=2)
fi
docker run --rm --network none --cpuset-cpus=6,7,14,15 --cpu-shares=2 --user "$(id -u):$(id -g)" "${DEV[@]}" -v "$W:/ctree:ro" -v "$OUT:/out" -w /tmp \
  -e PYTHONPATH=/ctree/python -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 -e TRITON_CACHE_DIR=/tmp/triton \
  --entrypoint python3 "$IMAGE" "/ctree/tests/$TEST" --out "/out/$NAME.json" "$@" > "$OUT/$NAME.log" 2>&1
rc=$?
grep -E "^[A-Z0-9_]+ [0-9]+/[0-9]+ OK" "$OUT/$NAME.log" | tail -1 | tee "$OUT/VERDICT"
echo "rc=$rc" >> "$OUT/VERDICT"
exit $rc
