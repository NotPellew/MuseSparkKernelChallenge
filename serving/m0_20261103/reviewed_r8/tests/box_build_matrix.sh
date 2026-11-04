#!/usr/bin/env bash
# The box's exact extension build matrix, compiled locally in the judge image (CPU only, no GPU): box_build_matrix.py.
#   OKC_NOLOCK=1 OKC_MEM=4G dev/gpurun bash serving/m0_20261103/tests/box_build_matrix.sh [OUTDIR] [ONLY]
# OUTDIR defaults to serving/m0_20261103/tests/out/build_matrix (fresh build cache per run); ONLY, e.g. m0b:lut, limits it
# to one cell. Holds the 3 global compile slots; MAX_JOBS=1. Full compiler output per build in OUTDIR/<build>.log.
set -uo pipefail
cd "$(dirname "$0")/../../.."
OUTDIR="${1:-serving/m0_20261103/tests/out/build_matrix}"
ONLY="${2:-}"
avail=$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)
((avail >= 10)) || { echo "BUILD_MATRIX refused: MemAvailable ${avail} GiB < 10"; exit 2; }
mkdir -p "$OUTDIR"
OUTDIR="$(cd "$OUTDIR" && pwd)"
CACHE="$(mktemp -d /tmp/m0_buildmatrix_XXXXXX)"
fds=(); for i in 0 1 2; do exec {f}>>"/var/tmp/okc-compile-slot.$i"; flock "$f"; fds+=("$f"); done
docker run --rm --pull=never --memory=12g --memory-swap=12g --user "$(id -u):$(id -g)" -e HOME=/tmp -e MAX_JOBS=1 \
  -e TORCH_EXTENSIONS_DIR=/cache -e BUILD_MATRIX_OUT=/out -e BUILD_MATRIX_ONLY="$ONLY" -e M0_BOX_LOCAL=0 \
  -v "$PWD":/work:ro -v "$CACHE":/cache -v "$OUTDIR":/out -w /work \
  lmsysorg/sglang:dev-muse-spark-open python3 -u serving/m0_20261103/tests/box_build_matrix.py 2>&1 \
  | grep -vE "NVIDIA|cloud-native|NGC|Toolkit|license|^=+$|^\s*$|Warn|warn"
rc=${PIPESTATUS[0]}
rm -rf "$CACHE"
echo "rc=$rc"
exit "$rc"
