# Round 12: the startup stage alone through the real main() in local plumbing mode (stub kernel, 5070 Ti), in the judge
# image, writing only under /tmp: exercises run_chain (list-output graph capture, synced / queued replays, rules A and B) on
# a real GPU when the full preflight cannot run. OKC_SKIP_STALE_LOCK_CLEANUP=1 OKC_GPU_STALL_S=0 OKC_MEM=4G dev/gpurun bash \
#   serving/m0_20261103/tests/r12_analysis/startup_smoke.sh
set -uo pipefail
cd /home/yannic/Documents/Repos/MuseSparkKernelChallenge
TREE="$(mktemp -d /tmp/r12_smoke_tree_XXXXXX)"; mkdir -p "$TREE/python"; cp -r serving/sglang/python/sglang "$TREE/python/"
for f in python/sglang/srt/environ.py python/sglang/srt/layers/muse_spark_fp4_moe.py python/sglang/srt/layers/quantization/muse_spark_nvfp4_moe.py python/sglang/srt/layers/moe/muse_spark_fast_moe.py; do cp "serving/m0_20261103/out_m0c/overlay/$f" "$TREE/$f"; done
CACHE="$(mktemp -d /tmp/r12_smoke_cache_XXXXXX)"; mkdir -p "$CACHE/home" "$CACHE/torch_ext" "$CACHE/triton"
OUT="$(mktemp -d /tmp/r12_smoke_out_XXXXXX)"
docker run --rm --pull=never --gpus all --ipc=host --memory=12g --memory-swap=12g --user "$(id -u):$(id -g)" \
  -v "$PWD":/work:ro -v "$TREE":/tree:ro -v "$CACHE":/cache -v "$OUT":/out -w /work \
  -e PYTHONPATH=/tree/python -e HOME=/cache/home -e TORCH_EXTENSIONS_DIR=/cache/torch_ext -e TRITON_CACHE_DIR=/cache/triton \
  -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONUNBUFFERED=1 -e MAX_JOBS=1 -e M0_BOX_LOCAL=1 lmsysorg/sglang:dev-muse-spark-open \
  python3 serving/m0_20261103/box/m0_box.py startup --out /out/run --layers 2 --chain-replays 3 --chain-synced 3 2>&1 \
  | grep -E "STARTUP|M0QUAL|Traceback|Error|error" | cut -c1-400
rc=${PIPESTATUS[0]}
python3 - "$OUT/run/stage_startup.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
print("verdict", d["verdict"], "| chains:", [(c["T"], c["kind"], c["pass"], c["synced"], c["queued"], c["rule_a"]["max_ratio"], c["rule_b"]["max"],
                                               c.get("rule_a_gated")) for c in d["chains"]])
PY
rm -rf "$TREE" "$CACHE" "$OUT"
exit "$rc"
