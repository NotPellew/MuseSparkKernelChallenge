#!/usr/bin/env bash
# R-K item 5 (8xH200 node only; NOT part of the single-GPU batch; NOT RUN): full-depth stock vs candidate agreement,
# TTFT, throughput, startup and memory with the real TP8 / EP8 model and the judge's flags (serving/RULES.md). Fresh
# servers in turn: stock A (the reference), the candidate (--variant, default m0d: base a55ab7d + patch_<variant>.diff),
# stock B (the A/A baseline), a SECOND fresh candidate server (round 13, Kimi B-R12-2; REPORT ONLY: the candidate's own
# A/A arm), and with --with-graph-off a candidate control with CUDA graphs off. Each serves the same deterministic conversations at c = 1, 4, 16,
# 32: short multi-turn ones, long ones past the 2,048-token sliding window, and long ones past a 16,384-token prefill
# chunk (exactly 220 tokens per request, temperature 0); every arm after stock A is teacher-forced with stock A's replies.
#   bash serving/m0_20261103/box/full_depth_8gpu.sh --model DIR --draft DIR [--image IMAGE] [--image-id sha256:...]
#        [--port 30000] [--with-graph-off] [--variant m0c|m0b]
#        [--numerics-capture | --numerics-capture-only] [--capture-keep-graphs] [--capture-env M0_CAPTURE_X=V] [--no-replay]
# --numerics-capture (T3 round 7 item 6; REPORT ONLY, never part of the exit status): after the agreement arms, two more
# servers, stock and the candidate, with box/numerics_capture/ on PYTHONPATH and M0_NUMERICS_CAPTURE set (CUDA graphs
# off unless --capture-keep-graphs, so decode steps are captured too), serve c = 1 and 4; then analyze.py (judge image,
# GPU 0) writes numerics_report.json from the captures, the real checkpoint and (unless --no-replay) a replay of stock
# and the candidate on the captured inputs. Problems go to NUMERICS_NOTES.txt. --numerics-capture-only runs just
# those two arms (exit 0 once the report exists).
# Never pulls: the image must already be local with the pinned ID (default: the judge image ID MEASURED on the dev PC,
# 2026-11-03; another node may override it explicitly with --image-id), and every docker run uses --pull=never.
# Fails (exit 1) unless: every client run is complete; the candidate logged the fast path on all 60 layers of every EP rank with no
# stock fallback and stock arms logged no fast-MoE line; no server log has a Traceback; every server stopped cleanly; and
# both comparisons against stock A (stock B = A/A, the candidate) pass: same request inventory, 220 tokens each, identical text,
# median TTFT <= 2x stock A at every concurrency. A stock A/A mismatch also fails: the agreement then needs a reviewed
# decision. Round 13 (REPORT ONLY, never part of the exit status): the second candidate server <variant>_2 (teacher-forced
# from stock A like every arm) and `full_depth_client.py pairs`: per rung, for stock A / stock B, candidate-1 / candidate-2
# and each candidate / stock A, the exact-request and token-level agreement and the first divergence, plus the requests
# where the two candidate runs disagree on matching stock A (an admission pass / fail flip): AA.md; its problems and the
# second arm's go to AA_NOTES.txt. No VM, price, git-write or okc actions. Results: h200/results/m0full_<UTC>_XXXXXX/.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
BOX=serving/m0_20261103/box
IMAGE=lmsysorg/sglang:dev-muse-spark-open
IMAGE_ID=sha256:8cfc5a72cb296771f5f8a4a4688cb6d05685610a830cbb616fa4ab0eb7bb2b0a   # local judge image, MEASURED 2026-11-03
MODEL="" DRAFT="" PORT=30000 GRAPH_OFF=0 VARIANT=m0d CAPTURE=0 CAPTURE_ONLY=0 CAPTURE_GRAPHS=0 REPLAY=1
CAPTURE_ENV=()
while (($#)); do
  case "$1" in
    --model) MODEL="$2"; shift 2 ;;
    --draft) DRAFT="$2"; shift 2 ;;
    --image) IMAGE="$2"; shift 2 ;;
    --image-id) IMAGE_ID="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --with-graph-off) GRAPH_OFF=1; shift ;;
    --variant) VARIANT="$2"; shift 2 ;;
    --numerics-capture) CAPTURE=1; shift ;;
    --numerics-capture-only) CAPTURE=1; CAPTURE_ONLY=1; shift ;;
    --capture-keep-graphs) CAPTURE_GRAPHS=1; shift ;;
    --capture-env) [[ "$2" == M0_CAPTURE_*=* ]] || { echo "--capture-env takes M0_CAPTURE_<KNOB>=VALUE" >&2; exit 2; }
                   CAPTURE_ENV+=(-e "$2"); shift 2 ;;
    --no-replay) REPLAY=0; shift ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done
[[ "$VARIANT" == m0d || "$VARIANT" == m0c || "$VARIANT" == m0b ]] || { echo "--variant m0d|m0c|m0b" >&2; exit 2; }
[[ -n "$MODEL" && -n "$DRAFT" ]] || { echo "need --model and --draft" >&2; exit 2; }
[[ -d "$MODEL" && -d "$DRAFT" ]] || { echo "model / draft must be existing local directories (no downloads here): $MODEL $DRAFT" >&2; exit 2; }
cd "$REPO"
# no implicit pulls: the image must be local, with the pinned ID, before anything else happens
LOCAL_ID="$(docker image inspect -f '{{.Id}}' "$IMAGE" 2>/dev/null)" || { echo "image $IMAGE absent locally (never pulled here)" >&2; exit 2; }
[[ "$LOCAL_ID" == "$IMAGE_ID" ]] || { echo "image $IMAGE has ID $LOCAL_ID, pinned $IMAGE_ID (pass --image-id to pin another)" >&2; exit 2; }
md5sum -c --quiet "$BOX/PINS.md5"
CAND_DIR="serving/m0_20261103/out_$VARIANT"
[[ -f "$CAND_DIR/patch_$VARIANT.diff" ]] || { echo "no candidate patch $CAND_DIR/patch_$VARIANT.diff" >&2; exit 2; }
NGPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | grep -c H200 || true)
((NGPU >= 8)) || { echo "needs 8 H200s, found $NGPU" >&2; exit 2; }
RESULTS="$(mktemp -d "$REPO/h200/results/m0full_$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX")"
TREES="$(mktemp -d /tmp/m0full_trees_XXXXXX)"
CNAME="m0full_server_$$"
trap 'docker rm -f "$CNAME" >/dev/null 2>&1 || true; rm -rf "$TREES"' EXIT
{
  echo "image=$IMAGE"
  echo "image_id=$LOCAL_ID"
  echo "variant=$VARIANT capture=$CAPTURE capture_only=$CAPTURE_ONLY capture_graphs=$CAPTURE_GRAPHS replay=$REPLAY"
  md5sum "$BOX/full_depth_8gpu.sh" "$BOX/full_depth_client.py" "$CAND_DIR/patch_$VARIANT.diff"
  ((CAPTURE)) && md5sum "$BOX"/numerics_capture/*.py
} > "$RESULTS/run_env.txt"
# stock tree = every file of base a55ab7d (read-only git archive); candidate tree = stock tree + patch_<variant>.diff
mkdir -p "$TREES/stock" "$TREES/cand"
git -C serving/sglang archive a55ab7d python | tar -x -C "$TREES/stock"
cp -r "$TREES/stock/python" "$TREES/cand/"
(cd "$TREES/cand" && patch -p1 -s --fuzz=0 < "$REPO/$CAND_DIR/patch_$VARIANT.diff")
cmp -s "$TREES/cand/python/sglang/srt/layers/moe/muse_spark_fast_moe.py" \
  "$CAND_DIR/overlay/python/sglang/srt/layers/moe/muse_spark_fast_moe.py"

FLAGS=(--model-path "$MODEL" --speculative-draft-model-path "$DRAFT" --tp-size 8 --ep-size 8 --quantization modelopt_fp4
  --moe-runner-backend marlin --mem-fraction-static 0.85 --speculative-algorithm DFLASH --speculative-num-draft-tokens 8
  --enable-hierarchical-cache --chunked-prefill-size 16384 --context-length 131072 --enable-cache-report
  --incremental-streaming-output --random-seed 1234 --max-running-requests 32 --cuda-graph-max-bs-decode 32
  --host 0.0.0.0 --port "$PORT")
STATUS=0
REPORT_ONLY=0             # report-only arms: problems go to $NOTES (numerics capture / the candidate A/A arm), never to STATUS
NOTES=NUMERICS_NOTES.txt
SERVE_ENV=() SERVE_PYPREFIX="" RUNGS=(1 4 16 32)
fail() {
  if ((REPORT_ONLY)); then echo "[m0full] NOTE (report only) $*" | tee -a "$RESULTS/$NOTES"; return 0; fi
  echo "[m0full] FAIL $*" | tee -a "$RESULTS/FAILURES.txt"; STATUS=1
}
serve() {  # NAME TREE EXPECT(fast|none) [EXTRA FLAGS...]: start, healthy (timed), c in RUNGS, gates, clean stop
  local name="$1" tree="$2" expect="$3" t0 rc
  shift 3
  local dir="$RESULTS/$name"
  mkdir "$dir"
  t0=$(date +%s)
  docker run -d --pull=never --name "$CNAME" --gpus all --ipc=host --network host --shm-size 32g \
    -v "$REPO:$REPO" -v "$tree:$tree:ro" -v "$(dirname "$MODEL"):$(dirname "$MODEL"):ro" -v "$(dirname "$DRAFT"):$(dirname "$DRAFT"):ro" \
    -e PYTHONPATH="$SERVE_PYPREFIX$tree/python" -e SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1 -e SGLANG_TIMEOUT_KEEP_ALIVE=1800 \
    "${SERVE_ENV[@]}" "$IMAGE" python3 -m sglang.launch_server "${FLAGS[@]}" "$@" > "$dir/container_id"
  until curl -sf "http://127.0.0.1:$PORT/health" >/dev/null; do
    sleep 10
    if (( $(date +%s) - t0 >= 3600 )); then
      docker logs "$CNAME" > "$dir/server.log" 2>&1 || true
      docker rm -f "$CNAME" >/dev/null 2>&1 || true
      fail "$name: not healthy within 1 h"
      return 0
    fi
  done
  echo "startup_s=$(( $(date +%s) - t0 ))" > "$dir/startup.txt"
  nvidia-smi --query-gpu=index,memory.used --format=csv,noheader > "$dir/memory_after_load.csv"
  local hist=()
  [[ "$name" != stock_a && -f "$RESULTS/stock_a/conversations.jsonl" ]] && hist=(--history-from "$RESULTS/stock_a/conversations.jsonl")
  for c in "${RUNGS[@]}"; do
    set +e
    python3 "$BOX/full_depth_client.py" run --base "http://127.0.0.1:$PORT" --concurrency "$c" "${hist[@]}" \
      --out "$dir/conversations.jsonl" 2>&1 | tee -a "$dir/client.log"
    rc=${PIPESTATUS[0]}
    set -e
    ((rc == 0)) || fail "$name: client run at c=$c incomplete (see $dir/client.log)"
  done
  nvidia-smi --query-gpu=index,memory.used --format=csv,noheader > "$dir/memory_after_test.csv"
  docker logs "$CNAME" > "$dir/server.log" 2>&1
  grep -o "accept len: [0-9.]*" "$dir/server.log" | awk '{s += $3; n++} END {if (n) printf "accept_len_mean=%.3f n=%d\n", s / n, n}' \
    > "$dir/accept_len.txt" || true
  set +e
  python3 "$BOX/full_depth_client.py" layers --log "$dir/server.log" --expect "$expect" --layers 60 --variant "$VARIANT" | tee "$dir/layers.txt"
  rc=${PIPESTATUS[0]}
  set -e
  ((rc == 0)) || fail "$name: per-rank fast-path / server-health gate (see $dir/layers.txt)"
  docker stop -t 300 "$CNAME" >/dev/null || fail "$name: docker stop failed"
  rc=$(docker inspect -f '{{.State.ExitCode}}' "$CNAME" 2>/dev/null || echo unknown)
  echo "exit_code=$rc" > "$dir/shutdown.txt"
  [[ "$rc" == 0 || "$rc" == 143 ]] || fail "$name: unclean server exit ($rc)"
  docker rm -f "$CNAME" >/dev/null
}
capture_arms() {  # report only: stock and the candidate with the capture hook, c = 1 and 4, then the offline analysis
  local graphs=() arm cap rc
  ((CAPTURE_GRAPHS)) || graphs=(--disable-cuda-graph)
  REPORT_ONLY=1 RUNGS=(1 4) SERVE_PYPREFIX="$REPO/$BOX/numerics_capture:"
  for arm in stock_capture "${VARIANT}_capture"; do
    cap="$RESULTS/$arm/capture"
    SERVE_ENV=(-e "M0_NUMERICS_CAPTURE=$cap" "${CAPTURE_ENV[@]}")
    if [[ "$arm" == stock_capture ]]; then serve "$arm" "$TREES/stock" none "${graphs[@]}"; else serve "$arm" "$TREES/cand" fast "${graphs[@]}"; fi
    # the servers ran as root in their container: hand the capture back to this user
    docker run --rm --pull=never -v "$RESULTS/$arm:$RESULTS/$arm" "$IMAGE" chown -R "$(id -u):$(id -g)" "$RESULTS/$arm" || fail "$arm: chown"
  done
  SERVE_ENV=() SERVE_PYPREFIX="" RUNGS=(1 4 16 32)
  local replay=(--replay --variant "$VARIANT")
  ((REPLAY)) || replay=()
  mkdir -p "$RESULTS/numerics_ext"  # candidate tree on PYTHONPATH: the module needs its patched environ.py; stock Marlin is unchanged there
  set +e
  docker run --rm --pull=never --gpus '"device=0"' --ipc=host --user "$(id -u):$(id -g)" -e HOME=/tmp \
    -v "$REPO:$REPO" -v "$TREES:$TREES:ro" -v "$(dirname "$MODEL"):$(dirname "$MODEL"):ro" -w "$REPO" \
    -e PYTHONPATH="$TREES/cand/python" -e TORCH_EXTENSIONS_DIR="$RESULTS/numerics_ext" -e MAX_JOBS=4 \
    "$IMAGE" python3 "$BOX/numerics_capture/analyze.py" --arm "stock=$RESULTS/stock_capture/capture" \
      --arm "$VARIANT=$RESULTS/${VARIANT}_capture/capture" --ckpt "$MODEL" "${replay[@]}" --out "$RESULTS/numerics_report.json" \
    2>&1 | tee "$RESULTS/numerics_analysis.log"
  rc=${PIPESTATUS[0]}
  set -e
  ((rc == 0)) || fail "numerics analysis exited $rc (see numerics_analysis.log)"
  REPORT_ONLY=0
}
if ((CAPTURE_ONLY)); then
  capture_arms
  [[ -s "$RESULTS/numerics_report.json" ]] && { echo "[m0full] results=$RESULTS NUMERICS CAPTURE report written (report only)"; exit 0; }
  echo "[m0full] results=$RESULTS NUMERICS CAPTURE produced no report (see NUMERICS_NOTES.txt)"
  exit 1
fi
serve stock_a "$TREES/stock" none
serve "$VARIANT" "$TREES/cand" fast
serve stock_b "$TREES/stock" none
REPORT_ONLY=1 NOTES=AA_NOTES.txt   # round 13 (Kimi B-R12-2): the candidate's own A/A arm, a fresh server, report only
serve "${VARIANT}_2" "$TREES/cand" fast
REPORT_ONLY=0 NOTES=NUMERICS_NOTES.txt
runs=("$RESULTS/stock_b/conversations.jsonl" "$RESULTS/$VARIANT/conversations.jsonl")
if ((GRAPH_OFF)); then
  serve "${VARIANT}_graph_off" "$TREES/cand" fast --disable-cuda-graph
  runs+=("$RESULTS/${VARIANT}_graph_off/conversations.jsonl")
fi
set +e
python3 "$BOX/full_depth_client.py" compare --reference "$RESULTS/stock_a/conversations.jsonl" "${runs[@]}" | tee "$RESULTS/COMPARE.md"
rc=${PIPESTATUS[0]}
set -e
((rc == 0)) || fail "comparison against stock A (stock A/A or $VARIANT): see COMPARE.md"
set +e   # round 13, REPORT ONLY: stock A/A next to candidate A/A, and the candidate runs' pass / fail flips vs stock A
python3 "$BOX/full_depth_client.py" pairs --reference "$RESULTS/stock_a/conversations.jsonl" --stock-b "$RESULTS/stock_b/conversations.jsonl" \
  --cand1 "$RESULTS/$VARIANT/conversations.jsonl" --cand2 "$RESULTS/${VARIANT}_2/conversations.jsonl" | tee "$RESULTS/AA.md"
rc=${PIPESTATUS[0]}
set -e
((rc == 0)) || echo "[m0full] NOTE (report only) the A/A pairs report found problems (see AA.md)" | tee -a "$RESULTS/AA_NOTES.txt"
((CAPTURE)) && capture_arms   # report only: STATUS is already final
echo "[m0full] results=$RESULTS status=$STATUS $([[ $STATUS == 0 ]] && echo PASS || echo FAIL)"
exit "$STATUS"
