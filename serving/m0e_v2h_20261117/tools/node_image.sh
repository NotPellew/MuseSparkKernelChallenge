#!/usr/bin/env bash
# V2E: tests/node_image.py (T4b on CPU, T5 on one local GPU) in the release image, as tools/companion_cpu.sh runs the
# companion: the pinned image by digest, --network none, the caller's uid, a read-only work dir holding only the tree's
# python/ and this packet's tests/ (node_image.py, standin_wgs.py), only <out> writable.
#   bash node_image.sh <patched tree> <empty work dir> <out dir> cpu
#   OKC_MEM=4G dev/gpurun bash node_image.sh <patched tree> <empty work dir> <out dir> gpu   (the GPU lock is the caller's)
# gpu mode: --gpus all with a container memory cap (the container runs outside dev/gpurun's memory scope).
# Writes <out>/node_<mode>.json, <out>/node_<mode>.log, <out>/VERDICT; exit 0 only if node_image.py passed.
set -uo pipefail
IMAGE=lmsysorg/sglang@sha256:f832b5c39559c9caa900b22ad37c76fcce66470676855c42052102c537812f1f
TREE="$(cd "$1" && pwd)"; W="$2"; OUT="$3"; MODE="$4"
HERE="$(cd "$(dirname "$0")/.." && pwd)"
[[ "$MODE" == cpu || "$MODE" == gpu ]] || { echo "mode cpu or gpu" >&2; exit 2; }
[[ -d "$W" && -z "$(ls -A "$W")" ]] || { echo "want an existing empty work dir: $W" >&2; exit 2; }
mkdir -p "$OUT"; OUT="$(cd "$OUT" && pwd)"; W="$(cd "$W" && pwd)"
docker image inspect "$IMAGE" > /dev/null 2>&1 || { echo "NODE_IMAGE NO_IMAGE: $IMAGE is not on this machine" | tee "$OUT/VERDICT"; exit 3; }
mkdir -p "$W/tests" && cp -a "$TREE/python" "$W/python" && cp "$HERE/tests/node_image.py" "$HERE/tests/standin_wgs.py" "$W/tests/" \
  || { echo "NODE_IMAGE SETUP_FAILED" | tee "$OUT/VERDICT"; exit 3; }
if [[ "$MODE" == gpu ]]; then
  DEV=(--gpus all --memory=8g --memory-swap=8g)
else
  DEV=(-e CUDA_VISIBLE_DEVICES=)
fi
docker run --rm --network none --cpuset-cpus=6,7,14,15 --cpu-shares=2 --user "$(id -u):$(id -g)" "${DEV[@]}" -v "$W:/ctree:ro" -v "$OUT:/out" -w /tmp \
  -e PYTHONPATH=/ctree/python -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 -e TRITON_CACHE_DIR=/tmp/triton \
  --entrypoint python3 "$IMAGE" /ctree/tests/node_image.py --mode "$MODE" --out "/out/node_$MODE.json" > "$OUT/node_$MODE.log" 2>&1
rc=$?
grep -E "^NODE_IMAGE_" "$OUT/node_$MODE.log" | tail -1 | tee "$OUT/VERDICT"
echo "rc=$rc" >> "$OUT/VERDICT"
exit $rc
