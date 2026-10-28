#!/usr/bin/env bash
# E15 - does stock SGLang agree with itself, token for token? (the serving output-match tolerance)
#
# One stock server, the judge's flags at TP1/EP1, driven twice with the SAME prompts at c=1 and c=4,
# temperature 0, 3 turns x 220 forced tokens. `record_client.py --compare` prints the token-exact
# agreement rate, the first-divergence position and position-wise agreement.
#
#   bash h200/spec/e15-serve-determinism/run.sh
#   PORT=30000 MODEL=/okc_cache/tiny-muse TURNS=3 bash .../run.sh
#   DRY_RUN=1 bash .../run.sh      # exercises the start/kill/leftover logic with a `sleep` stub, no GPU
#
# SAFETY (a leaked SGLang server keeps the GPU busy and the VM's idle shutdown never fires):
#   * the server starts in its own session/process group (setsid) and is killed by that group id;
#   * EXIT/INT/TERM all run the same cleanup, which escalates TERM -> KILL over 10 s;
#   * a watchdog kills the group at HARD_S (17 min) even if this script is killed without a trap;
#   * the last thing the script does is an explicit process check, printed with a verdict.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.." || exit 1

OUT=${OUT:-h200/results/spec/e15-serve-determinism}
PORT=${PORT:-30000}
URL="http://127.0.0.1:$PORT"
MODEL=${MODEL:-/okc_cache/tiny-muse}
PY=${PY:-$(command -v python3 || command -v python)}
TURNS=${TURNS:-3}
NEW=${NEW:-220}
WAIT_S=${WAIT_S:-600}     # cold prefill/verify graph capture is ~280 s
HARD_S=${HARD_S:-1020}    # absolute cap for the server's life (queue timeout is 20 min)
BUDGET_S=${BUDGET_S:-900}
DRY_RUN=${DRY_RUN:-0}
LAUNCHER=${LAUNCHER:-serving/tools/tiny_muse/launch_tiny.sh}
CLIENT=h200/spec/e15-serve-determinism/record_client.py
SRV=""
WATCH=""
mkdir -p "$OUT"

check_leftovers() {
  local hits gpu bad=0
  hits=$(pgrep -af 'sglang\.launch_server|tiny_muse/launch_tiny\.sh|tiny-muse|sglang\.srt' 2>/dev/null || true)
  if [[ -n "$hits" ]]; then echo "[e15] LEFTOVER PROCESS(ES) STILL RUNNING:"; echo "$hits"; bad=1; fi
  gpu=$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>/dev/null || true)
  echo "[e15] compute processes on the GPU: ${gpu:-none}"
  # a python process still holding GPU memory is exactly what keeps the VM from idling out
  if grep -qiE 'python|sglang' <<< "$gpu"; then echo "[e15] WARNING: a python process still holds GPU memory"; bad=1; fi
  [[ $bad == 0 ]] && echo "[e15] leftover check: no sglang/launch_tiny/tiny-muse process is running"
  return $bad
}

cleanup() {
  local rc=$?
  trap - EXIT INT TERM
  echo "[e15] cleanup (rc=$rc)"
  if [[ -n "$WATCH" ]]; then pkill -P "$WATCH" 2>/dev/null; kill "$WATCH" 2>/dev/null; fi
  if [[ -n "$SRV" ]] && kill -0 "$SRV" 2>/dev/null; then
    echo "[e15] killing server group $SRV (TERM)"
    kill -TERM -- "-$SRV" 2>/dev/null
    for _ in $(seq 1 20); do kill -0 "$SRV" 2>/dev/null || break; sleep 0.5; done
    kill -KILL -- "-$SRV" 2>/dev/null
    wait "$SRV" 2>/dev/null
  fi
  wait 2>/dev/null
  if ! check_leftovers; then
    echo "[e15] force-killing leftovers"; pkill -9 -f 'sglang\.launch_server|tiny_muse/launch_tiny\.sh|sglang\.srt' 2>/dev/null; sleep 2
    check_leftovers; rc=1
  fi
  exit "$rc"
}
trap cleanup EXIT INT TERM

echo "[e15] pre-flight: $("$PY" -c 'print("python ok")' 2>&1)"
echo "[e15] gpu: $(nvidia-smi --query-gpu=name,memory.used,clocks.current.sm --format=csv,noheader 2>&1 | head -1)"
if ! check_leftovers; then echo "[e15] stale server from an earlier run: killing it"; pkill -9 -f 'sglang\.launch_server|tiny_muse/launch_tiny\.sh|sglang\.srt' 2>/dev/null; sleep 2; fi

if [[ "$DRY_RUN" == "1" ]]; then
  echo "[e15] DRY RUN: starting a stub process group instead of the server"
  setsid bash -c 'sleep 300' > "$OUT/stub.log" 2>&1 &
  SRV=$!
  sleep 1
  echo "[e15] stub group $SRV alive: $(kill -0 "$SRV" 2>/dev/null && echo yes || echo no)"
  echo "[e15] DRY RUN: skipping health wait and passes${DRY_SLEEP:+ (sleeping ${DRY_SLEEP}s so a signal can be tested)}"
  sleep "${DRY_SLEEP:-0}"
  exit 0
fi

echo "[e15] starting $LAUNCHER (model $MODEL, port $PORT) in its own process group"
setsid env MODEL="$MODEL" PORT="$PORT" PY="$PY" bash "$LAUNCHER" > "$OUT/server.log" 2>&1 &
SRV=$!
( sleep "$HARD_S"
  echo "[e15] WATCHDOG: ${HARD_S}s elapsed, killing server group $SRV" >&2
  kill -TERM -- "-$SRV" 2>/dev/null; sleep 5; kill -KILL -- "-$SRV" 2>/dev/null ) &
WATCH=$!
echo "[e15] server pid/pgid $SRV, log $OUT/server.log, watchdog $WATCH (${HARD_S}s)"

t0=$SECONDS
ready=0
while (( SECONDS - t0 < WAIT_S )); do
  if ! kill -0 "$SRV" 2>/dev/null; then
    echo "[e15] server died during startup; last log lines:"
    tail -40 "$OUT/server.log"
    exit 1
  fi
  if curl -sf --max-time 5 "$URL/health_generate" > /dev/null 2>&1; then
    ready=1; break
  fi
  sleep 2
done
echo "[e15] health after $((SECONDS - t0))s: $([[ $ready == 1 ]] && echo READY || echo TIMEOUT)"
if [[ $ready != 1 ]]; then
  tail -60 "$OUT/server.log"
  exit 1
fi
grep -iE "capture|cuda graph|graph.*(done|finish)|swa|sliding|hierarchical|marlin|dflash|spec" \
  "$OUT/server.log" | tail -25

run_pass() {
  local name=$1 conc=$2
  if (( SECONDS - t0 > BUDGET_S )); then
    echo "[e15] budget ${BUDGET_S}s reached: skipping pass $name"
    return 0
  fi
  echo "[e15] ---- pass $name (c=$conc)"
  "$PY" "$CLIENT" --url "$URL" --concurrency "$conc" --turns "$TURNS" --max-new-tokens "$NEW" \
      --out "$OUT/$name.json"
  echo "[e15] pass $name exit=$?"
}

run_pass c1_A 1
run_pass c1_B 1
run_pass c4_A 4
run_pass c4_B 4

echo
for c in 1 4; do
  if [[ -f "$OUT/c${c}_A.json" && -f "$OUT/c${c}_B.json" ]]; then
    echo "==== c=$c stock vs stock ===="
    "$PY" "$CLIENT" --compare "$OUT/c${c}_A.json" "$OUT/c${c}_B.json" | tee "$OUT/compare_c$c.txt"
    echo
  else
    echo "[e15] c=$c: a pass is missing, no comparison"
  fi
done

grep -iE "error|traceback|out of memory|assert" "$OUT/server.log" | tail -10 || true
echo "[e15] done; results in $OUT"
exit 0
