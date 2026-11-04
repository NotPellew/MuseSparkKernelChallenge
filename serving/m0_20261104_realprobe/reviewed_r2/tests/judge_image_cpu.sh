#!/usr/bin/env bash
# CPU-only integration fixture in the judge image (no GPU: CUDA hidden; no network). Usage, from the repo root:
#   bash serving/m0_20261104_realprobe/tests/judge_image_cpu.sh
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
PROBE="serving/m0_20261104_realprobe"
IMAGE=lmsysorg/sglang:dev-muse-spark-open
cd "$REPO"
TREE="$(mktemp -d /tmp/rp_jtree_XXXXXX)"
WORK="$(mktemp -d /var/tmp/rp_jwork_XXXXXX)"
trap 'rm -rf "$TREE"; docker run --rm --pull=never --network none -v "$WORK:/work" "$IMAGE" rm -rf /work/scratch /work/fetch >/dev/null 2>&1 || true; rm -rf "$WORK"' EXIT
mkdir -p "$TREE/python"
cp -r serving/sglang/python/sglang "$TREE/python/"
for f in python/sglang/srt/environ.py python/sglang/srt/layers/muse_spark_fp4_moe.py \
         python/sglang/srt/layers/quantization/muse_spark_nvfp4_moe.py python/sglang/srt/layers/moe/muse_spark_fast_moe.py; do
  cp "serving/m0_20261103/out_m0d/overlay/$f" "$TREE/$f"
done
md5sum "$TREE/python/sglang/srt/layers/moe/muse_spark_fast_moe.py"
date -u
docker run --rm --pull=never --network none --memory 12g --memory-swap 12g --cpus 4 \
  -e CUDA_VISIBLE_DEVICES= -e RP_DEVICE=cpu -e RP_PROBE="$REPO/$PROBE" -e RP_SCRATCH=/work/scratch -e RP_FETCH_DIR=/work/fetch \
  -e PYTHONPATH="$TREE/python" -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONUNBUFFERED=1 \
  -v "$REPO:$REPO:ro" -v "$TREE:$TREE:ro" -v "$WORK:/work" -w "$REPO" \
  "$IMAGE" python3 -B "$REPO/$PROBE/tests/judge_image_cpu.py"
rc=$?
date -u
exit $rc
