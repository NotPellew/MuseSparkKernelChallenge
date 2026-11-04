set -uo pipefail
cd /home/yannic/Documents/Repos/MuseSparkKernelChallenge
TREE="$(mktemp -d /tmp/r8_diag_tree_XXXXXX)"; mkdir -p "$TREE/python"; cp -r serving/sglang/python/sglang "$TREE/python/"
for f in python/sglang/srt/environ.py python/sglang/srt/layers/muse_spark_fp4_moe.py python/sglang/srt/layers/quantization/muse_spark_nvfp4_moe.py python/sglang/srt/layers/moe/muse_spark_fast_moe.py; do cp "serving/m0_20261103/out_m0c/overlay/$f" "$TREE/$f"; done
fds=(); for i in 0 1 2; do exec {f}>>"/var/tmp/okc-compile-slot.$i"; flock "$f"; fds+=("$f"); done
docker run --rm --pull=never --gpus all --memory=12g --memory-swap=12g --user "$(id -u):$(id -g)" -e HOME=/tmp -e PYTHONPATH=/tree/python -e PYTHONDONTWRITEBYTECODE=1 \
  -v "$PWD":/work:ro -v "$TREE":/tree:ro -v "$PWD"/serving/m0_20261103/tests/r8_analysis/t1_input_diag.py:/diag.py:ro -w /work lmsysorg/sglang:dev-muse-spark-open python3 -u /diag.py 2>&1 | grep -vE "NVIDIA|cloud-native|NGC|Toolkit|license|^=+$|^\s*$|Warn|warn|Registered linear"
rm -rf "$TREE"
