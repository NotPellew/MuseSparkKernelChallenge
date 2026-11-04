#!/usr/bin/env bash
# image_check_m0.py inside the judge image on this PC's sm_120 card, on a tree = serving/sglang/python (base a55ab7d +
# the c1b rehearsal edits) with the variant's four overlay files copied over it, i.e. exactly base + its patch.
#   OKC_MEM=4G dev/gpurun bash serving/m0_20261103/tests/image_check_m0.sh [m0|m0b]
# Holds the 3 global compile slots like the rehearsal's image_check.sh (Triton JIT inside the image).
set -uo pipefail
cd "$(dirname "$0")/../../.."
VARIANT=${1:-m0}
case "$VARIANT" in m0) SRCDIR=out ;; m0b) SRCDIR=out_m0b ;; *) echo "variant m0|m0b"; exit 2 ;; esac
TREE=/tmp/m0_tree_$$
OUTDIR=serving/m0_20261103/tests/out
mkdir -p "$TREE/python" "$OUTDIR"
cp -r serving/sglang/python/sglang "$TREE/python/"
for f in python/sglang/srt/environ.py python/sglang/srt/layers/muse_spark_fp4_moe.py \
         python/sglang/srt/layers/quantization/muse_spark_nvfp4_moe.py python/sglang/srt/layers/moe/muse_spark_fast_moe.py; do
  cp "serving/m0_20261103/$SRCDIR/overlay/$f" "$TREE/$f"
done
fds=(); for i in 0 1 2; do exec {f}>>"/var/tmp/okc-compile-slot.$i"; flock "$f"; fds+=("$f"); done
docker run --rm --gpus all --memory=12g --memory-swap=12g -e PYTHONPATH=/tree/python \
  -v "$PWD":/work:ro -v "$TREE":/tree:ro -v "$PWD/$OUTDIR":/out -w /work \
  lmsysorg/sglang:dev-muse-spark-open python3 -u serving/m0_20261103/tests/image_check_m0.py --variant "$VARIANT" \
  --out "/out/image_check_$VARIANT.json" 2>&1 \
  | grep -vE "NVIDIA|cloud-native|NGC|Toolkit|license|^=+$|^\s*$|Warn|warn"
rc=${PIPESTATUS[0]}
rm -rf "$TREE"
echo "rc=$rc"
exit "$rc"
