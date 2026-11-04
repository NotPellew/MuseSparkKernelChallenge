#!/usr/bin/env bash
# m0c_local_evidence.py inside the judge image on this PC's sm_120 card, on a tree = serving/sglang/python (base a55ab7d +
# the c1b rehearsal edits) with M0c's four overlay files copied over it (exactly base + patch_m0c).
#   OKC_SKIP_STALE_LOCK_CLEANUP=1 OKC_GPU_STALL_S=0 OKC_GPU_MAX_S=3600 OKC_MEM=4G dev/gpurun \
#       bash serving/m0_20261103/tests/m0c_local_evidence.sh
# Holds the 3 global compile slots (stock Marlin's JIT, the epilogue test build and Triton compile inside the image);
# MemAvailable >= 10 GiB.
set -uo pipefail
cd "$(dirname "$0")/../../.."
avail=$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)
((avail >= 10)) || { echo "M0C_EVIDENCE refused: MemAvailable ${avail} GiB < 10"; exit 2; }
TREE="$(mktemp -d /tmp/m0c_evidence_tree_XXXXXX)"
OUTDIR=serving/m0_20261103/tests/out
mkdir -p "$TREE/python" "$OUTDIR"
cp -r serving/sglang/python/sglang "$TREE/python/"
for f in python/sglang/srt/environ.py python/sglang/srt/layers/muse_spark_fp4_moe.py \
         python/sglang/srt/layers/quantization/muse_spark_nvfp4_moe.py python/sglang/srt/layers/moe/muse_spark_fast_moe.py; do
  cp "serving/m0_20261103/out_m0c/overlay/$f" "$TREE/$f"
done
fds=(); for i in 0 1 2; do exec {f}>>"/var/tmp/okc-compile-slot.$i"; flock "$f"; fds+=("$f"); done
docker run --rm --pull=never --gpus all --memory=12g --memory-swap=12g --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -e PYTHONPATH=/tree/python -e PYTHONDONTWRITEBYTECODE=1 -e MAX_JOBS=1 \
  -v "$PWD":/work:ro -v "$TREE":/tree:ro -v "$PWD/$OUTDIR":/out -w /work \
  lmsysorg/sglang:dev-muse-spark-open python3 -u serving/m0_20261103/tests/m0c_local_evidence.py "${M0C_PARTS:-AB}" 2>&1 \
  | grep -vE "NVIDIA|cloud-native|NGC|Toolkit|license|^=+$|^\s*$|Warn|warn"
rc=${PIPESTATUS[0]}
rm -rf "$TREE"
echo "rc=$rc"
exit "$rc"
