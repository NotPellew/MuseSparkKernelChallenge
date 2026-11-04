#!/usr/bin/env bash
# R-K item 5 (8xH200 node only; NOT part of the single-GPU batch; NOT RUN): full-depth stock vs M0b agreement, TTFT,
# throughput, startup and memory with the real TP8 / EP8 model and the judge's flags (serving/RULES.md). Three fresh
# servers in turn: stock A (the reference), M0b (base a55ab7d + patch_m0b.diff), stock B (the A/A baseline). Each serves
# the same deterministic multi-turn conversations at c = 1, 4, 16, 32 (exactly 220 tokens per request, temperature 0);
# M0b and stock B are teacher-forced with stock A's replies, so every request compares one to one.
#   bash serving/m0_20261103/box/full_depth_8gpu.sh --model PATH --draft PATH [--image IMAGE] [--port 30000]
# No VM, price, git-write or okc actions. Results: h200/results/m0full_<UTC>_XXXXXX/ (never reused).
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
BOX=serving/m0_20261103/box
IMAGE=lmsysorg/sglang:dev-muse-spark-open
MODEL="" DRAFT="" PORT=30000
while (($#)); do
  case "$1" in
    --model) MODEL="$2"; shift 2 ;;
    --draft) DRAFT="$2"; shift 2 ;;
    --image) IMAGE="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done
[[ -n "$MODEL" && -n "$DRAFT" ]] || { echo "need --model and --draft" >&2; exit 2; }
cd "$REPO"
md5sum -c --quiet "$BOX/PINS.md5"
NGPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | grep -c H200 || true)
((NGPU >= 8)) || { echo "needs 8 H200s, found $NGPU" >&2; exit 2; }
RESULTS="$(mktemp -d "$REPO/h200/results/m0full_$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX")"
TREES="$(mktemp -d /tmp/m0full_trees_XXXXXX)"
trap 'docker rm -f m0full_server >/dev/null 2>&1 || true; rm -rf "$TREES"' EXIT
# stock tree = base a55ab7d exactly; candidate tree = stock tree + patch_m0b.diff (read-only git show of the base files)
mkdir -p "$TREES/stock" "$TREES/cand"
cp -r serving/sglang/python "$TREES/stock/"
for f in python/sglang/srt/environ.py python/sglang/srt/layers/muse_spark_fp4_moe.py python/sglang/srt/layers/quantization/muse_spark_nvfp4_moe.py; do
  git -C serving/sglang show "a55ab7d:$f" > "$TREES/stock/$f"
done
rm -f "$TREES/stock/python/sglang/srt/layers/moe/muse_spark_fast_moe.py"
cp -r "$TREES/stock/python" "$TREES/cand/"
(cd "$TREES/cand" && patch -p1 -s < "$REPO/serving/m0_20261103/out_m0b/patch_m0b.diff")
cmp -s "$TREES/cand/python/sglang/srt/layers/moe/muse_spark_fast_moe.py" \
  serving/m0_20261103/out_m0b/overlay/python/sglang/srt/layers/moe/muse_spark_fast_moe.py

FLAGS=(--model-path "$MODEL" --speculative-draft-model-path "$DRAFT" --tp-size 8 --ep-size 8 --quantization modelopt_fp4
  --moe-runner-backend marlin --mem-fraction-static 0.85 --speculative-algorithm DFLASH --speculative-num-draft-tokens 8
  --enable-hierarchical-cache --chunked-prefill-size 16384 --context-length 131072 --enable-cache-report
  --incremental-streaming-output --random-seed 1234 --max-running-requests 32 --cuda-graph-max-bs-decode 32
  --host 0.0.0.0 --port "$PORT")
serve() {  # NAME TREE: start, wait healthy (timed), run c = 1, 4, 16, 32, record memory and fast-path lines, stop
  local name="$1" tree="$2" dir="$RESULTS/$1" t0
  mkdir "$dir"
  t0=$(date +%s)
  docker run -d --name m0full_server --gpus all --ipc=host --network host --shm-size 32g \
    -v "$REPO:$REPO" -v "$tree:$tree:ro" -v "$(dirname "$MODEL"):$(dirname "$MODEL"):ro" -v "$(dirname "$DRAFT"):$(dirname "$DRAFT"):ro" \
    -e PYTHONPATH="$tree/python" -e SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1 -e SGLANG_TIMEOUT_KEEP_ALIVE=1800 \
    "$IMAGE" python3 -m sglang.launch_server "${FLAGS[@]}" > "$dir/container_id"
  until curl -sf "http://127.0.0.1:$PORT/health" >/dev/null; do
    sleep 10
    (( $(date +%s) - t0 < 3600 )) || { docker logs m0full_server > "$dir/server.log" 2>&1; echo "$name: not healthy in 1 h" >&2; return 1; }
  done
  echo "startup_s=$(( $(date +%s) - t0 ))" > "$dir/startup.txt"
  nvidia-smi --query-gpu=index,memory.used --format=csv,noheader > "$dir/memory_after_load.csv"
  local hist=()
  [[ "$name" != stock_a ]] && hist=(--history-from "$RESULTS/stock_a/conversations.jsonl")
  for c in 1 4 16 32; do
    python3 "$BOX/full_depth_client.py" run --base "http://127.0.0.1:$PORT" --concurrency "$c" --conversations $((2 * c > 8 ? 2 * c : 8)) \
      "${hist[@]}" --out "$dir/conversations.jsonl" | tee -a "$dir/client.log"
  done
  nvidia-smi --query-gpu=index,memory.used --format=csv,noheader > "$dir/memory_after_load_test.csv"
  docker logs m0full_server > "$dir/server.log" 2>&1
  grep -c "fast-moe.*fast path" "$dir/server.log" > "$dir/fast_layers.txt" || true
  grep "fast-moe.*stock Marlin" "$dir/server.log" > "$dir/stock_layers.txt" || true
  docker rm -f m0full_server >/dev/null
}
serve stock_a "$TREES/stock"
serve m0b "$TREES/cand"
serve stock_b "$TREES/stock"
python3 "$BOX/full_depth_client.py" compare --reference "$RESULTS/stock_a/conversations.jsonl" \
  "$RESULTS/stock_b/conversations.jsonl" "$RESULTS/m0b/conversations.jsonl" | tee "$RESULTS/COMPARE.md"
echo "[m0full] results=$RESULTS"
