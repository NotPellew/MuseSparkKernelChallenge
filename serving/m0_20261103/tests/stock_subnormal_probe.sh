#!/usr/bin/env bash
# stock_subnormal_probe.py inside the judge image on this PC's sm_120 card, on a tree = serving/sglang/python (base a55ab7d +
# the c1b rehearsal edits) with M0b's four overlay files copied over it (exactly base + patch_m0b), and the failed box
# run's results mounted read-only at /box.
#   OKC_SKIP_STALE_LOCK_CLEANUP=1 OKC_GPU_STALL_S=0 OKC_GPU_MAX_S=3600 OKC_MEM=4G dev/gpurun \
#       bash serving/m0_20261103/tests/stock_subnormal_probe.sh [BOX_RESULTS_DIR]
# Holds the 3 global compile slots (stock Marlin's JIT and Triton compile inside the image); MemAvailable >= 10 GiB.
set -uo pipefail
cd "$(dirname "$0")/../../.."
BOXDIR="${1:-h200/results/m0qual_20261103T065326Z}"
avail=$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)
((avail >= 10)) || { echo "STOCK_PROBE refused: MemAvailable ${avail} GiB < 10"; exit 2; }
[[ -f "$BOXDIR/02_numerics/run/stage_numerics.json" ]] || { echo "no box numerics in $BOXDIR"; exit 2; }
BOXDIR="$(cd "$BOXDIR" && pwd)"
TREE="$(mktemp -d /tmp/m0_probe_tree_XXXXXX)"
OUTDIR=serving/m0_20261103/tests/out
mkdir -p "$TREE/python" "$OUTDIR"
cp -r serving/sglang/python/sglang "$TREE/python/"
for f in python/sglang/srt/environ.py python/sglang/srt/layers/muse_spark_fp4_moe.py \
         python/sglang/srt/layers/quantization/muse_spark_nvfp4_moe.py python/sglang/srt/layers/moe/muse_spark_fast_moe.py; do
  cp "serving/m0_20261103/out_m0b/overlay/$f" "$TREE/$f"
done
fds=(); for i in 0 1 2; do exec {f}>>"/var/tmp/okc-compile-slot.$i"; flock "$f"; fds+=("$f"); done
docker run --rm --pull=never --gpus all --memory=12g --memory-swap=12g --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -e PYTHONPATH=/tree/python -e PYTHONDONTWRITEBYTECODE=1 -e M0_PROBE_BOX=/box \
  -v "$PWD":/work:ro -v "$TREE":/tree:ro -v "$BOXDIR":/box:ro -v "$PWD/$OUTDIR":/out -w /work \
  lmsysorg/sglang:dev-muse-spark-open python3 -u serving/m0_20261103/tests/stock_subnormal_probe.py 2>&1 \
  | grep -vE "NVIDIA|cloud-native|NGC|Toolkit|license|^=+$|^\s*$|Warn|warn"
rc=${PIPESTATUS[0]}
rm -rf "$TREE"
echo "rc=$rc"
exit "$rc"
