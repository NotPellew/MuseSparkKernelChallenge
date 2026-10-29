#!/usr/bin/env bash
# port_check.py --with-sglang inside the judge image on this PC's sm_120 card: the WS builds (T <= 16) vs the FP32
# reference AND vs stock Marlin (the image's own kernels). Holds the 3 global compile slots like localwarm.sh.
#   OKC_MEM=4G dev/gpurun bash serving/rehearsal_2026-10-30/image_check.sh
set -uo pipefail
cd "$(dirname "$0")/../.."
fds=(); for i in 0 1 2; do exec {f}>>"/var/tmp/okc-compile-slot.$i"; flock "$f"; fds+=("$f"); done
docker run --rm --gpus all --memory=12g --memory-swap=12g -e MAX_JOBS=3 -e PYTHONPATH=/work/serving/sglang/python \
  -e TORCH_EXTENSIONS_DIR=/ext -v "$PWD":/work:ro -v /tmp/rh_img_ext:/ext -v /tmp/rh_img_out:/out -w /work \
  lmsysorg/sglang:dev-muse-spark-open python3 -u serving/rehearsal_2026-10-30/port_check.py --with-sglang --out /out/port_check_image.json 2>&1 \
  | grep -vE "NVIDIA|cloud-native|NGC|Toolkit|license|^=+$|^\s*$|Warn|warn"
