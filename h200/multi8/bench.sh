#!/usr/bin/env bash
# h200/multi8/bench.sh - the same agentic-style load against whichever server is up, for the stock-vs-patched A/B.
#
# It finds the server that run_stock.sh / run_patched.sh started (from $M8_STATE/current-<mode>, written when the
# server became ready), then runs h200/multi8/bench_client.py inside that mode's container (it has aiohttp) and writes
# one JSONL per rung into results/<stamp>_<mode>/bench/. Every request asks for exactly 220 output tokens
# (ignore_eos), all prompts are deterministic from --seed, and the generated text is kept so compare.py can diff the
# two modes token-for-token.
#
# The load shape (serving/RECON_2026-10-27.md §1.1):
#   rung 1  c=1   reps 3   conversations/slot 2
#   rung 2  c=4   reps 3   conversations/slot 2
#   rung 3  c=16  reps 3   conversations/slot 2
#   rung 4  c=32  reps 1   conversations/slot 1
# --like-judge selects exactly that. The default profile is the same shape at a smaller context (~17K tokens instead
# of ~80K) so a full A/B fits in a preemptible window; --like-judge costs several minutes per rung.
#
# usage:
#   bash h200/multi8/bench.sh --mode stock                # quick profile, c=1,4,16,32, 1 rep
#   bash h200/multi8/bench.sh --mode patch --like-judge   # judge shape (3 reps at c<=16, 2 convos/slot)
#   bash h200/multi8/bench.sh --mode stock --concurrency 16,32 --reps 2
#   bash h200/multi8/bench.sh --mode stock --resume       # re-run only rungs without a .done marker
#   bash h200/multi8/bench.sh --mode stock --dry-run      # print the client command, run nothing
#   bash h200/multi8/bench.sh --status                    # what the current run dir holds
# options: --reps N --turns N --convos-per-slot N --base-blocks N --block-lines N --turn-lines N --max-tokens N
#          --warmup N --run-dir DIR --out DIR --local (run the client on this host: the offline mock test) --quiet
# env: M8_STATE/M8_RESULTS (lib.sh), M8_EXEC_LOCAL=1 (same as --local), M8_FORCE=1
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=h200/multi8/lib.sh
source "$HERE/lib.sh"

MODE=stock CONC=1,4,16,32 REPS=1 TURNS=6 CPS=1 BASE=24 BLINES=60 TLINES=120 MAXTOK=220 WARMUP=2
RD="" OUT="" RESUME=0 LIKE=0 LOCAL="${M8_EXEC_LOCAL:-0}" QUIET=0 ACTION=run
while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode) MODE="$2"; shift 2 ;;
    --concurrency|--rungs) CONC="$2"; shift 2 ;;
    --reps) REPS="$2"; shift 2 ;;
    --turns) TURNS="$2"; shift 2 ;;
    --convos-per-slot) CPS="$2"; shift 2 ;;
    --base-blocks) BASE="$2"; shift 2 ;;
    --block-lines) BLINES="$2"; shift 2 ;;
    --turn-lines) TLINES="$2"; shift 2 ;;
    --max-tokens) MAXTOK="$2"; shift 2 ;;
    --warmup) WARMUP="$2"; shift 2 ;;
    --run-dir) RD="$2"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    --resume) RESUME=1; shift ;;
    --local) LOCAL=1; shift ;;
    --quiet) QUIET=1; shift ;;
    --dry-run) DRY=1; shift ;;
    --status) ACTION=status; shift ;;
    --like-judge) LIKE=1; CONC=1,4,16,32; REPS=3; TURNS=8; CPS=2; BASE=55; BLINES=60; TLINES=330; WARMUP=2; shift ;;
    -h|--help) sed -n '1,36p' "$0"; exit 0 ;;
    *) m8_die "bench.sh: unknown argument $1 (see --help)" ;;
  esac
done
[[ "$MODE" == stock || "$MODE" == patch ]] || m8_die "bench.sh: --mode must be stock or patch (got '$MODE')"
CONTAINER="$(m8_container "$MODE")"

if [[ "$ACTION" == status ]]; then
  RD="${RD:-$(cat "$M8_STATE/current-$MODE" 2>/dev/null)}"
  [[ -n "$RD" ]] || m8_die "no run dir for mode $MODE (nothing started yet)"
  echo "run dir: $RD"
  for d in "$RD/bench" "$RD/bench-judge"; do
    [[ -d "$d" ]] || continue
    echo "  $d:"
    ls -la "$d" 2>/dev/null | sed 's/^/    /'
  done
  [[ -d "$RD/bench" || -d "$RD/bench-judge" ]] || echo "  (no bench results yet)"
  if [[ -f "$RD/bench/summaries.jsonl" ]]; then
    python3 - "$RD/bench/summaries.jsonl" <<'PY'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
print(f"  {'c':>3} {'rep':>3} {'tok/s':>9} {'/GPU':>8} {'tok/s/user':>10} {'ttft p50':>9} {'ttft p90':>9} {'acc':>4} {'err':>3}")
for r in rows:
    print(f"  {r['c']:>3} {r['rep']:>3} {r['tok_s']:>9} {r['tok_s_per_gpu']:>8} {str(r['user_rate_p50']):>10} "
          f"{str(r['ttft_p50']):>9} {str(r['ttft_p90']):>9} {str(r['accept_len_p50']):>4} {r['errors']:>3}")
PY
  fi
  exit 0
fi

# --- find the server this load belongs to --------------------------------------------------------------------------
RD="${RD:-$(cat "$M8_STATE/current-$MODE" 2>/dev/null)}"
if [[ -z "$RD" || ! -f "$RD/launch-$MODE.json" ]]; then
  RD="$(ls -td "$M8_RESULTS"/*_"$MODE" 2>/dev/null | head -1)"
fi
[[ -n "$RD" && -f "$RD/launch-$MODE.json" ]] || m8_die "no $MODE server record under $M8_RESULTS: start it with $( [[ $MODE == stock ]] && echo run_stock.sh || echo run_patched.sh ) first"
PORT="$(m8_json_get "$RD/launch-$MODE.json" port)"
[[ -n "$PORT" ]] || m8_die "cannot read the port from $RD/launch-$MODE.json"
OUT="${OUT:-$RD/bench$([[ $LIKE == 1 ]] && echo -judge)}"   # the two profiles never share files
mkdir -p "$OUT"

if [[ "$LOCAL" != 1 ]]; then
  m8_docker_init
  m8_http_ok "$PORT" || m8_die "the $MODE server on port $PORT is not answering: bash h200/multi8/run_${MODE}.sh --status"
fi
m8_log "A/B load: mode=$MODE port=$PORT out=$OUT ($(m8_patch_fingerprint))"
m8_log "rungs c=$CONC reps=$REPS turns=$TURNS convos/slot=$CPS context~$(( BASE * BLINES * 12 / 1000 ))K tokens, max_tokens=$MAXTOK"

# the exact client invocation, recorded next to its results
CLIENT=("$M8_REPO/h200/multi8/bench_client.py" --port "$PORT" --mode "$MODE" --concurrency "$CONC" --reps "$REPS"
        --turns "$TURNS" --convos-per-slot "$CPS" --base-blocks "$BASE" --block-lines "$BLINES"
        --turn-lines "$TLINES" --max-tokens "$MAXTOK" --warmup "$WARMUP" --out "$OUT")
[[ "$RESUME" == 1 ]] && CLIENT+=(--resume)
[[ "$QUIET" == 1 ]] && CLIENT+=(--quiet)
python3 - "$OUT/meta.json" "$MODE" "$PORT" "$RD" "$(m8_patch_fingerprint)" "$(date -u +%FT%TZ)" "${CLIENT[@]}" <<'PY'
import json, sys
out, mode, port, rd, patch, started, *argv = sys.argv[1:]
json.dump({"mode": mode, "port": int(port), "run_dir": rd, "patch": patch, "started_utc": started,
           "client_argv": argv,
           "note": "synthetic agentic conversations; deterministic seed; exactly max_tokens outputs (ignore_eos)"},
          open(out, "w"), indent=2)
PY

if (( DRY )); then
  printf '+ %s exec -w %s %s python3 %s\n' "${M8_DOCKER[*]:-docker}" "$M8_REPO" "$CONTAINER" "${CLIENT[*]}"
  exit 0
fi

T0=$(date +%s)
if [[ "$LOCAL" == 1 ]]; then
  python3 "${CLIENT[@]}"
else
  m8_dk exec -w "$M8_REPO" "$CONTAINER" python3 "${CLIENT[@]}"
fi
rc=$?
T1=$(date +%s)
m8_log "bench finished in $((T1 - T0))s (rc=$rc); results in $OUT"

if [[ -f "$OUT/summaries.jsonl" ]]; then
  python3 - "$OUT/summaries.jsonl" "$OUT/summary-$MODE.json" "$MODE" <<'PY'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
print(f"{'c':>3} {'rep':>3} {'tok/s':>9} {'tok/s/GPU':>9} {'tok/s/user':>10} {'ttft p50':>9} {'ttft p90':>9} "
      f"{'acc':>5} {'ctx':>6} {'cache':>5} {'err':>3}")
for r in rows:
    print(f"{r['c']:>3} {r['rep']:>3} {r['tok_s']:>9} {r['tok_s_per_gpu']:>9} {str(r['user_rate_p50']):>10} "
          f"{str(r['ttft_p50']):>9} {str(r['ttft_p90']):>9} {str(r['accept_len_p50']):>5} "
          f"{str(r['ctx_p50']):>6} {str(r['cache_hit_p50']):>5} {r['errors']:>3}")
json.dump({"mode": sys.argv[3], "rungs": rows}, open(sys.argv[2], "w"), indent=2)
PY
  m8_log "summary: $OUT/summary-$MODE.json"
fi
exit "$rc"
