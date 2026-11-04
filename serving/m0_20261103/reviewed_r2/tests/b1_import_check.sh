#!/usr/bin/env bash
# b1_import_check.py inside the judge image on this PC's card (the stub extension builds for sm_120).
#   OKC_MEM=4G dev/gpurun bash serving/m0_20261103/tests/b1_import_check.sh [m0|m0b]
# Holds the 3 global compile slots (an nvcc build runs inside the image). --init reaps the killed build's zombies.
set -uo pipefail
cd "$(dirname "$0")/../../.."
VARIANT=${1:-m0b}
case "$VARIANT" in m0|m0b) ;; *) echo "variant m0|m0b"; exit 2 ;; esac
OUTDIR=serving/m0_20261103/tests/out
mkdir -p "$OUTDIR"
fds=(); for i in 0 1 2; do exec {f}>>"/var/tmp/okc-compile-slot.$i"; flock "$f"; fds+=("$f"); done
docker run --rm --init --gpus all --memory=12g --memory-swap=12g -e MAX_JOBS=1 --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -v "$PWD":/work:ro -v "$PWD/$OUTDIR":/out -w /work \
  lmsysorg/sglang:dev-muse-spark-open python3 -u serving/m0_20261103/tests/b1_import_check.py --variant "$VARIANT" \
  --out "/out/b1_import_check_$VARIANT.json" 2>&1 \
  | grep -vE "NVIDIA|cloud-native|NGC|Toolkit|license|^=+$|^\s*$|Warn|warn"
rc=${PIPESTATUS[0]}
echo "rc=$rc"
exit "$rc"
