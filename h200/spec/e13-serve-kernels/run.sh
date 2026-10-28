#!/usr/bin/env bash
# E13 - per-kernel GPU time shares of the stock tiny-Muse serve, at c = 1, 4, 16, 32.
#
# One stock server (judge flags at TP1/EP1). For each concurrency rung: start SGLang's own
# /start_profile (torch.profiler, GPU activity only, num_steps steps), drive a burst of c concurrent
# requests, collect the trace the server writes, and aggregate per-kernel us and shares with
# trace_summary.py. No nsys and no server patch: SGLang exposes the profiler over HTTP.
#
#   bash h200/spec/e13-serve-kernels/run.sh
#   CONCS="1 16 32" STEPS=40 TOKENS=64 bash .../run.sh
#   DRY_RUN=1 bash .../run.sh        # start/kill/leftover logic only (a `sleep` stub, no GPU)
#
# CAVEAT that decides how to read the numbers: with stock SGLang and no drafter, the decode batch
# equals c (1/4/16/32), NOT the 8c verify bucket (T = 8/32/128/256) the real serve runs. This ranks
# kernels at the batches we can actually reach on one GPU; the T = 8c shares need a drafter (E10).
#
# SAFETY: server in its own session/process group; EXIT/INT/TERM all kill that group (TERM -> KILL);
# a watchdog kills it at HARD_S (17 min); the last step is an explicit leftover-process check.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.." || exit 1

OUT=${OUT:-h200/results/spec/e13-serve-kernels}
PORT=${PORT:-30001}
URL="http://127.0.0.1:$PORT"
MODEL=${MODEL:-/okc_cache/tiny-muse}
PY=${PY:-$(command -v python3 || command -v python)}
STEPS=${STEPS:-30}
TOKENS=${TOKENS:-64}
CONCS=${CONCS:-"1 4 16 32"}
WAIT_S=${WAIT_S:-600}
HARD_S=${HARD_S:-1020}
BUDGET_S=${BUDGET_S:-780}
DRY_RUN=${DRY_RUN:-0}
LAUNCHER=${LAUNCHER:-serving/tools/tiny_muse/launch_tiny.sh}
CLIENT=h200/spec/e15-serve-determinism/record_client.py
SUMMARY=h200/spec/e13-serve-kernels/trace_summary.py
PROF="$OUT/prof"
SRV=""
WATCH=""
mkdir -p "$OUT" "$PROF"

check_leftovers() {
  local hits gpu bad=0
  hits=$(pgrep -af 'sglang\.launch_server|tiny_muse/launch_tiny\.sh|tiny-muse|sglang\.srt' 2>/dev/null || true)
  if [[ -n "$hits" ]]; then echo "[e13] LEFTOVER PROCESS(ES) STILL RUNNING:"; echo "$hits"; bad=1; fi
  gpu=$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>/dev/null || true)
  echo "[e13] compute processes on the GPU: ${gpu:-none}"
  # a python process still holding GPU memory is exactly what keeps the VM from idling out
  if grep -qiE 'python|sglang' <<< "$gpu"; then echo "[e13] WARNING: a python process still holds GPU memory"; bad=1; fi
  [[ $bad == 0 ]] && echo "[e13] leftover check: no sglang/launch_tiny/tiny-muse process is running"
  return $bad
}

cleanup() {
  local rc=$?
  trap - EXIT INT TERM
  echo "[e13] cleanup (rc=$rc)"
  if [[ -n "$WATCH" ]]; then pkill -P "$WATCH" 2>/dev/null; kill "$WATCH" 2>/dev/null; fi
  if [[ -n "$SRV" ]] && kill -0 "$SRV" 2>/dev/null; then
    echo "[e13] killing server group $SRV (TERM)"
    kill -TERM -- "-$SRV" 2>/dev/null
    for _ in $(seq 1 20); do kill -0 "$SRV" 2>/dev/null || break; sleep 0.5; done
    kill -KILL -- "-$SRV" 2>/dev/null
    wait "$SRV" 2>/dev/null
  fi
  wait 2>/dev/null
  if ! check_leftovers; then
    echo "[e13] force-killing leftovers"; pkill -9 -f 'sglang\.launch_server|tiny_muse/launch_tiny\.sh|sglang\.srt' 2>/dev/null; sleep 2
    check_leftovers; rc=1
  fi
  exit "$rc"
}
trap cleanup EXIT INT TERM

echo "[e13] gpu: $(nvidia-smi --query-gpu=name,memory.used,clocks.current.sm --format=csv,noheader 2>&1 | head -1)"
if ! check_leftovers; then echo "[e13] stale server from an earlier run: killing it"; pkill -9 -f 'sglang\.launch_server|tiny_muse/launch_tiny\.sh|sglang\.srt' 2>/dev/null; sleep 2; fi

if [[ "$DRY_RUN" == "1" ]]; then
  echo "[e13] DRY RUN: starting a stub process group instead of the server"
  setsid bash -c 'sleep 300' > "$OUT/stub.log" 2>&1 &
  SRV=$!
  sleep 1
  echo "[e13] stub group $SRV alive: $(kill -0 "$SRV" 2>/dev/null && echo yes || echo no)"
  echo "[e13] DRY RUN: skipping health wait and bursts${DRY_SLEEP:+ (sleeping ${DRY_SLEEP}s so a signal can be tested)}"
  sleep "${DRY_SLEEP:-0}"
  exit 0
fi

echo "[e13] starting $LAUNCHER (model $MODEL, port $PORT) in its own process group"
setsid env MODEL="$MODEL" PORT="$PORT" PY="$PY" bash "$LAUNCHER" > "$OUT/server.log" 2>&1 &
SRV=$!
( sleep "$HARD_S"
  echo "[e13] WATCHDOG: ${HARD_S}s elapsed, killing server group $SRV" >&2
  kill -TERM -- "-$SRV" 2>/dev/null; sleep 5; kill -KILL -- "-$SRV" 2>/dev/null ) &
WATCH=$!
echo "[e13] server pid/pgid $SRV, log $OUT/server.log, watchdog $WATCH (${HARD_S}s)"

t0=$SECONDS
ready=0
while (( SECONDS - t0 < WAIT_S )); do
  if ! kill -0 "$SRV" 2>/dev/null; then
    echo "[e13] server died during startup; last log lines:"; tail -40 "$OUT/server.log"; exit 1
  fi
  if curl -sf --max-time 5 "$URL/health_generate" > /dev/null 2>&1; then ready=1; break; fi
  sleep 2
done
echo "[e13] health after $((SECONDS - t0))s: $([[ $ready == 1 ]] && echo READY || echo TIMEOUT)"
if [[ $ready != 1 ]]; then tail -60 "$OUT/server.log"; exit 1; fi

echo "[e13] warmup (c=1, 1 turn, 16 tokens)"
"$PY" "$CLIENT" --url "$URL" --concurrency 1 --turns 1 --max-new-tokens 16 --out "$OUT/warmup.json" > /dev/null

profiled=0
for c in $CONCS; do
  if (( SECONDS - t0 > BUDGET_S )); then echo "[e13] budget ${BUDGET_S}s reached: skipping c=$c"; continue; fi
  pre="c$c"
  echo "[e13] ---- c=$c: /start_profile (num_steps $STEPS, prefix $pre)"
  code=$(curl -s -o "$OUT/profile_${pre}_start.json" -w '%{http_code}' --max-time 60 \
      -X POST "$URL/start_profile" -H 'Content-Type: application/json' \
      -d "{\"output_dir\": \"$PWD/$PROF\", \"num_steps\": $STEPS, \"activities\": [\"GPU\"], \"profile_id\": \"$pre\"}")
  echo "[e13] c=$c start_profile HTTP $code: $(head -c 300 "$OUT/profile_${pre}_start.json")"
  if [[ "$code" != "200" ]]; then
    echo "[e13] c=$c: profiler not accepted by this build; stopping the sweep here"
    break
  fi
  "$PY" "$CLIENT" --url "$URL" --concurrency "$c" --turns 1 --max-new-tokens "$TOKENS" \
      --out "$OUT/burst_c$c.json"
  trace=""
  for _ in $(seq 1 90); do
    trace=$(ls -1t "$PROF/$pre"-*.trace.json* 2>/dev/null | head -1)
    [[ -n "$trace" ]] && break
    sleep 2
  done
  if [[ -z "$trace" ]]; then
    echo "[e13] c=$c: no trace yet, calling /stop_profile"
    curl -s -o /dev/null -w '[e13] stop_profile HTTP %{http_code}\n' --max-time 120 -X POST "$URL/stop_profile"
    for _ in $(seq 1 30); do
      trace=$(ls -1t "$PROF/$pre"-*.trace.json* 2>/dev/null | head -1)
      [[ -n "$trace" ]] && break
      sleep 2
    done
  fi
  if [[ -z "$trace" ]]; then
    echo "[e13] c=$c: STILL no trace file in $PROF (profiling failed); continuing"
    continue
  fi
  echo "[e13] c=$c: trace $trace"
  "$PY" "$SUMMARY" --trace "$trace" --top 10 --out "$OUT/summary_c$c.json" | sed 's/^/[e13]   /'
  profiled=$((profiled + 1))
done

if (( profiled == 0 )); then
  echo "[e13] SKIP: no profile was produced (the build rejected /start_profile or wrote no trace)"
  grep -iE "profil" "$OUT/server.log" | tail -15
  exit 0
fi

echo
"$PY" - "$OUT" <<'PY'
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
rows = []
for f in sorted(out.glob("summary_c*.json"), key=lambda f: int(f.stem.split("_c")[1])):
    d = json.loads(f.read_text())
    c = f.stem.split("_c")[1]
    rows.append((int(c), d))
print("[e13] per-kernel shares by decode batch (stock, no drafter: batch = c):")
for c, d in rows:
    top = ", ".join(f"{k['name'][:34]} {k['share_pct']:.1f}%" for k in d["kernels"][:4])
    print(f"[e13]   c={c:<3} {d['total_gpu_us']:9.1f} us GPU  {d['n_kernels']:5d} launches  | {top}")
print("[e13] decision inputs: a non-MoE kernel above ~15% at any rung joins the port plan; if MoE is "
      "already 50%+ everywhere, the MoE port (E11) stays first.")
PY

grep -iE "error|traceback|out of memory" "$OUT/server.log" | tail -10 || true
echo "[e13] done; results in $OUT"
exit 0
