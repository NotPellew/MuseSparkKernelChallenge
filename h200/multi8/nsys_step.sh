#!/usr/bin/env bash
# h200/multi8/nsys_step.sh - a few decode steps at c=16 and c=32, under Nsight Systems, with the attribution that
# decides what to patch next: target verify vs drafter vs sampling vs scheduler vs GPU idle.
#
# One capture per concurrency, because nsys' cudaProfilerApi capture range stops at the first cudaProfilerStop:
#   server started under `nsys profile --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop`
#   POST /start_profile {"activities":["CUDA_PROFILER"]}   -> cudaProfilerStart() on rank 0 (the range's start)
#   a short workload (default 24 output tokens, so a handful of draft+verify steps)
#   POST /stop_profile                                     -> cudaProfilerStop(), nsys finalises the .nsys-rep
#   nsys stats -> c<N>_cuda_gpu_kern_sum.csv, c<N>_cuda_gpu_trace.csv, c<N>_nvtx_pushpop_sum.csv
#
# The kernel timeline alone cannot tell a verify kernel from a draft kernel (both are the same marlin/FA3/etc. code).
# The exact split comes from the torch profiler, whose spans are emitted on every step: `step[VERIFY bs=...]` for the
# target verify and `step[DRAFT bs=...]` for draft steps (srt/utils/profile_utils.py:build_step_span_name). So a second
# window per concurrency calls /start_profile with activities ["CPU","GPU"] and num_steps=N; the exported chrome traces
# (one per rank) are reduced by nsys_attr.py --torch. Scheduler stage shares come from the NVTX ranges
# (SGLANG_ENABLE_NVTX_SCHEDULER=1) and GPU idle from the nsys trace.
#
# usage:
#   bash h200/multi8/nsys_step.sh --mode stock                 # c=16 and c=32, nsys + torch spans
#   bash h200/multi8/nsys_step.sh --mode patch --concurrency 32 --no-torch-profile
#   bash h200/multi8/nsys_step.sh --mode stock --dry-run       # print every command, start nothing
#   bash h200/multi8/nsys_step.sh --mode stock --analyze-only --run-dir DIR   # re-run nsys stats + attribution
# options: --concurrency 16,32  --max-tokens 24  --turns 1  --steps 6 (torch window)  --base-blocks/--block-lines/
#          --turn-lines  --out DIR  --keep-server  --no-torch-profile  --skip-stats
# env: M8_START_TIMEOUT (default 2400), M8_NSYS_BIN (override the nsys path inside the container)
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=h200/multi8/lib.sh
source "$HERE/lib.sh"

MODE=stock CONC=16,32 MAXTOK=24 TURNS=1 STEPS=6 BASE=24 BLINES=60 TLINES=120 RD="" KEEP=0 TORCHPROF=1
SKIP_STATS=0 ACTION=run
while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode) MODE="$2"; shift 2 ;;
    --concurrency) CONC="$2"; shift 2 ;;
    --max-tokens) MAXTOK="$2"; shift 2 ;;
    --turns) TURNS="$2"; shift 2 ;;
    --steps) STEPS="$2"; shift 2 ;;
    --base-blocks) BASE="$2"; shift 2 ;;
    --block-lines) BLINES="$2"; shift 2 ;;
    --turn-lines) TLINES="$2"; shift 2 ;;
    --run-dir) RD="$2"; shift 2 ;;
    --keep-server) KEEP=1; shift ;;
    --no-torch-profile) TORCHPROF=0; shift ;;
    --skip-stats) SKIP_STATS=1; shift ;;
    --analyze-only) ACTION=analyze; shift ;;
    --dry-run) DRY=1; shift ;;
    -h|--help) sed -n '1,33p' "$0"; exit 0 ;;
    *) m8_die "nsys_step.sh: unknown argument $1 (see --help)" ;;
  esac
done
[[ "$MODE" == stock || "$MODE" == patch ]] || m8_die "nsys_step.sh: --mode must be stock or patch"

m8_docker_init
CONTAINER="$(m8_container "nsys-$MODE")"

# --- nsys inside the container: the image's build, else mount the host's install -----------------------------------
M8_NSYS_DIR="${M8_NSYS_DIR:-$(m8_nsys_host_dir)}"
m8_ensure_container "$CONTAINER" 0        # mounts $M8_NSYS_DIR at /opt/m8-nsys when the host has an install
NSYS="${M8_NSYS_BIN:-}"
if (( ! DRY )); then
  [[ -n "$NSYS" ]] || NSYS="$(m8_nsys_in_container "$CONTAINER")"
  if [[ -z "$NSYS" && -n "$M8_NSYS_DIR" ]]; then
    # an older container that predates the host install: recreate it with the mount, once
    if [[ -z "$(m8_nsys_mounted "$CONTAINER")" ]]; then
      m8_log "the image has no nsys; recreating $CONTAINER with the host install $M8_NSYS_DIR mounted at /opt/m8-nsys"
      m8_run m8_dk rm -f "$CONTAINER" >/dev/null 2>&1 || true
      m8_ensure_container "$CONTAINER" 0
    fi
    NSYS="$(m8_nsys_mounted "$CONTAINER")"
  fi
else
  # --dry-run: name the path the container would use, from the same mount layout
  [[ -n "$NSYS" ]] || NSYS=/opt/m8-nsys/bin/nsys
  [[ -x "$M8_NSYS_DIR/nsys" ]] && NSYS=/opt/m8-nsys/nsys
fi
[[ -n "$NSYS" ]] || m8_die "no nsys in $CONTAINER and none found on the host (install nsight-systems on the host, or set M8_NSYS_BIN)"
m8_log "nsys: $NSYS (in $CONTAINER)"

if [[ "$ACTION" == analyze ]]; then
  [[ -n "$RD" ]] || m8_die "--analyze-only needs --run-dir DIR"
  python3 "$HERE/nsys_attr.py" --dir "$RD" || exit $?
  exit 0
fi

[[ -n "$RD" ]] || RD="$(m8_run_dir "nsys-$MODE")"
m8_log "profile session: $RD (mode=$MODE, rungs c=$CONC, nsys=$NSYS)"

# stop every other 8-GPU server first: one node, one server
for other in okc_srv_stock okc_srv_patch okc_srv_nsys_stock okc_srv_nsys_patch; do
  [[ "$other" == "$CONTAINER" ]] && continue
  pid="$(m8_server_pid "$other" 2>/dev/null || true)"
  if [[ -n "$pid" ]]; then m8_log "stopping the server in $other (one node, one server)"; m8_server_stop "$other" 180; fi
done

profile_post() {  # $1 = port, $2 = path, $3 = json ("" for none); echoes the response body, rc != 0 on HTTP error
  if (( DRY )); then printf '+ curl -X POST http://127.0.0.1:%s/%s %s\n' "$1" "$2" "$3"; return 0; fi
  if [[ -n "$3" ]]; then
    curl -sf -m 60 -X POST -H 'Content-Type: application/json' -d "$3" "http://127.0.0.1:$1/$2"
  else
    curl -sf -m 60 -X POST "http://127.0.0.1:$1/$2"
  fi
}

run_window() {  # $1 = port, $2 = concurrency, $3 = out dir, $4 = max tokens
  local port="$1" c="$2" out="$3" mt="$4"
  m8_log "c=$c: $c conversations, $TURNS turn(s), $mt output tokens each"
  local -a args=("$M8_REPO/h200/multi8/bench_client.py" --port "$port" --mode "$MODE" --concurrency "$c"
                 --reps 1 --turns "$TURNS" --convos-per-slot 1 --base-blocks "$BASE" --block-lines "$BLINES"
                 --turn-lines "$TLINES" --max-tokens "$mt" --warmup 0 --out "$out")
  if (( DRY )); then printf '+ %s exec -w %s %s python3 %s\n' "${M8_DOCKER[*]}" "$M8_REPO" "$CONTAINER" "${args[*]}"
  else m8_dk exec -w "$M8_REPO" "$CONTAINER" python3 "${args[@]}" >/dev/null; fi
}

for c in ${CONC//,/ }; do
  dir="$RD/c$c"; mkdir -p "$dir"
  REP="$dir/c$c"
  # 1. the server, under nsys. The capture starts only at cudaProfilerStart, so startup/weight load is not recorded.
  M8_SERVER_PREFIX=("$NSYS" profile -t cuda,nvtx,osrt --cuda-graph-trace=node
                    --capture-range=cudaProfilerApi --capture-range-end=stop --trace-fork-before-exec=true
                    --force-overwrite true -o "$REP")
  M8_EXTRA_ENV="SGLANG_ENABLE_NVTX_SCHEDULER=1"
  export M8_EXTRA_ENV
  m8_log "c=$c: starting the server under nsys (log: $RD/server-nsys-$MODE-c$c.log)"
  if ! M8_START_TIMEOUT="${M8_START_TIMEOUT:-2400}" m8_bring_up "nsys-$MODE" "$dir"; then
    m8_log "c=$c: the server did not come up under nsys; its log is $dir/server-nsys-$MODE.log"
    tail -40 "$dir/server-nsys-$MODE.log" 2>/dev/null >&2 || true
    exit 1
  fi
  PORT="$(m8_port "nsys-$MODE")"
  unset M8_SERVER_PREFIX

  # 2. the nsys window: start the CUDA profiler, run a few steps, stop it
  m8_log "c=$c: /start_profile CUDA_PROFILER"
  profile_post "$PORT" start_profile '{"activities": ["CUDA_PROFILER"]}' >"$dir/start_profile.json" 2>&1 \
    || m8_log "WARN /start_profile failed: $(cat "$dir/start_profile.json" 2>/dev/null)"
  run_window "$PORT" "$c" "$dir/nsys_work" "$MAXTOK"
  m8_log "c=$c: /stop_profile"
  profile_post "$PORT" stop_profile '' >"$dir/stop_profile.json" 2>&1 \
    || m8_log "WARN /stop_profile failed: $(cat "$dir/stop_profile.json" 2>/dev/null)"

  # 3. the span window: torch profiler, auto-stopped after N scheduler steps (gives step[VERIFY]/step[DRAFT] spans)
  if [[ "$TORCHPROF" == 1 ]]; then
    prof_out="$dir/torchprof"; mkdir -p "$prof_out"
    m8_log "c=$c: /start_profile CPU+GPU num_steps=$STEPS -> $prof_out"
    profile_post "$PORT" start_profile \
      "{\"activities\": [\"CPU\", \"GPU\"], \"num_steps\": $STEPS, \"output_dir\": \"$prof_out\", \"profile_id\": \"c$c\"}" \
      >"$dir/start_profile_torch.json" 2>&1 || m8_log "WARN torch /start_profile failed: $(cat "$dir/start_profile_torch.json" 2>/dev/null)"
    run_window "$PORT" "$c" "$dir/torch_work" "$MAXTOK"
    # wait for the per-rank traces (up to 300 s); then make sure profiling is off
    t=0
    while (( t < 300 )); do
      n="$(find "$prof_out" -name '*.trace.json.gz' 2>/dev/null | wc -l | tr -d ' ')"
      (( n >= 1 )) && { m8_log "c=$c: $n torch trace(s) written"; break; }
      sleep 5; t=$((t + 5))
    done
    profile_post "$PORT" stop_profile '' >"$dir/stop_profile_torch.json" 2>&1 || true
  fi

  # 4. stop the server; nsys writes the report on exit
  if [[ "$KEEP" == 1 ]]; then
    m8_log "c=$c: --keep-server: leaving the server up on port $PORT"
  else
    if (( DRY )); then
      m8_log "dry run: would stop the server and wait for $REP.nsys-rep"
    else
      m8_server_stop "$CONTAINER" 240
    fi
    t=0
    (( DRY )) && t=180
    while (( t < 180 )) && [[ ! -s "$REP.nsys-rep" ]]; do sleep 5; t=$((t + 5)); done
    if [[ ! -s "$REP.nsys-rep" ]]; then m8_log "WARN no $REP.nsys-rep after 180 s (see $REP.nsys.log)"; fi
  fi

  if [[ "$SKIP_STATS" == 0 && -s "$REP.nsys-rep" ]]; then
    m8_log "c=$c: nsys stats -> $dir/c$c_*.csv"
    "$NSYS" stats --report cuda_gpu_kern_sum,cuda_gpu_trace,nvtx_pushpop_sum --format csv \
      --force-export true -o "$REP" "$REP.nsys-rep" >>"$REP.nsys.log" 2>&1 || true
    [[ -s "$REP.nsys.log" ]] && m8_log "c=$c: nsys stats log: $REP.nsys.log"
  fi
done

if (( DRY )); then
  m8_log "dry run: would now run nsys_attr.py --dir $RD"
else
  m8_log "attribution:"
  python3 "$HERE/nsys_attr.py" --dir "$RD" || m8_log "WARN attribution failed (the raw CSVs/traces are in $RD)"
fi
m8_log "done: $RD"
