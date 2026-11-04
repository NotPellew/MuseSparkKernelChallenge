# Round 12 items 1(b) / 2, local GPU (sm_120) in the judge image: OKC_SKIP_STALE_LOCK_CLEANUP=1 OKC_GPU_STALL_S=0 OKC_MEM=4G \
#   dev/gpurun bash serving/m0_20261103/tests/r12_analysis/chain_amplification.sh [SCRIPT]   (default chain_amplification.py;
#   chain_rule_calibration.py for the rule calibration)
set -uo pipefail
cd /home/yannic/Documents/Repos/MuseSparkKernelChallenge
OUT=serving/m0_20261103/tests/out
SCRIPT="${1:-chain_amplification.py}"
TREE="$(mktemp -d /tmp/r12_chain_tree_XXXXXX)"; mkdir -p "$TREE/python"; cp -r serving/sglang/python/sglang "$TREE/python/"
for f in python/sglang/srt/environ.py python/sglang/srt/layers/muse_spark_fp4_moe.py python/sglang/srt/layers/quantization/muse_spark_nvfp4_moe.py python/sglang/srt/layers/moe/muse_spark_fast_moe.py; do cp "serving/m0_20261103/out_m0c/overlay/$f" "$TREE/$f"; done
docker run --rm --pull=never --gpus all --memory=12g --memory-swap=12g --user "$(id -u):$(id -g)" -e HOME=/tmp -e PYTHONPATH=/tree/python -e PYTHONDONTWRITEBYTECODE=1 \
  -v "$PWD":/work:ro -v "$TREE":/tree:ro -v "$PWD/$OUT":/out -w /work lmsysorg/sglang:dev-muse-spark-open \
  python3 -u "/work/serving/m0_20261103/tests/r12_analysis/$SCRIPT" 2>&1 | grep -vE "NVIDIA|cloud-native|NGC|Toolkit|license|^=+$|^\s*$|Warn|warn|Registered linear"
rc=${PIPESTATUS[0]}
rm -rf "$TREE"
exit "$rc"
