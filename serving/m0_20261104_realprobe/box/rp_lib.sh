# shellcheck shell=bash
# Shared launcher functions for run_realprobe.sh (sourced; also driven by the CPU fixtures with stub commands).
# Needs: RESULTS, PROBE, HARD_END (epoch s: NOTHING runs past it), STAGE_END (= HARD_END - the cleanup reserve: no stage
# runs past it), EXEC (array: runs a command in the container), EXEC_NR (array: the same as the host user, HOME unwritable),
# LOCALP4 (1 = skip the nvidia-smi P4 logger, fixtures only).
# Round 2 (Sol RP-S3, T3 decision 3): every cap is clipped to STAGE_END, every Docker / cleanup step to HARD_END.
# Round 3 (T3 decisions 2, 3): identity-bound signals (pid + start time), rp_verify_cleanup (the daemon is asked), and a
# watchdog armed at the launcher's start that checks for a verified cleanup before any signal.

LOGGER=""
rp_now() { date +%s; }

clip() {  # NOMINAL_S [END] -> min(nominal, END - now - 2), or 0 when nothing is left (the caller then skips the step)
  local nominal="$1" end="${2:-$HARD_END}" left
  left=$(( end - $(rp_now) - 2 ))
  if (( left < 1 )); then echo 0; elif (( left < nominal )); then echo "$left"; else echo "$nominal"; fi
}

bounded() {  # NOMINAL_S cmd... : run cmd under a KILL timeout clipped to HARD_END; skipped (rc 124) when no time is left
  local s
  s="$(clip "$1")"; shift
  (( s > 0 )) || return 124
  timeout --signal=KILL "$s" "$@"
}

p4_start() {  # FILE: 100 ms P4 clock log (report only, as the qualification); judged by p4_validity.py afterwards
  [[ "${LOCALP4:-0}" == 1 ]] && return 0
  local reason=clocks_event_reasons.active
  timeout 10 nvidia-smi --query-gpu=$reason --format=csv,noheader >/dev/null 2>&1 || reason=clocks_throttle_reasons.active
  nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,$reason,utilization.gpu,power.draw --format=csv,noheader -lms 100 \
    > "$1" 2>&1 & LOGGER=$!
  LOGGER_START="$(proc_start "$LOGGER")"
}
p4_stop() { [[ -n "$LOGGER" ]] && signal_bound TERM "$LOGGER" "${LOGGER_START:-}"; wait "$LOGGER" 2>/dev/null || true; LOGGER=""; }

cap_for() {  # NOMINAL_S -> min(nominal, STAGE_END - now - 30) (30 s for the outer KILL margin), 0 when < 60 s remain
  local nominal="$1" left
  left=$(( STAGE_END - $(rp_now) - 30 ))
  if (( left < 60 )); then echo 0; elif (( left < nominal )); then echo "$left"; else echo "$nominal"; fi
}

run_stage() {  # DIR NAME NOMINAL_CAP_S MARGIN_S -- one stage in the container: a TERM cap inside, a KILL cap outside
  local d="$1" name="$2" nominal="$3" margin="$4" cap dir rc
  local -a X=("${EXEC[@]}")
  [[ "$name" == q5nonroot ]] && X=("${EXEC_NR[@]}")
  dir="$RESULTS/$d"
  cap="$(cap_for "$nominal")"
  if (( cap == 0 )); then
    echo "skipped: the batch's stage end ($(date -u -d "@$STAGE_END" +%H:%M:%S) UTC) leaves no time" > "$RESULTS/$d.skipped"
    echo "[rp] stage $name: SKIPPED (no time left)"
    return 0
  fi
  mkdir -p "$dir/run"
  echo "[rp] stage $name: cap ${cap}s (nominal ${nominal}s), start $(date -u +%H:%M:%S)"
  p4_start "$dir/clk_$name.csv"
  set +e
  timeout --signal=KILL $(( cap + 25 )) "${X[@]}" timeout --signal=TERM --kill-after=15s "${cap}s" \
    python3 -u "$PROBE/box/realprobe.py" "$name" --out "$dir/run" --budget-s $(( cap - margin )) > "$dir/$name.log" 2>&1
  rc=$?
  set -e
  p4_stop
  echo "$rc" > "$dir/exitcode"
  if (( rc == 124 || rc == 137 )); then   # a killed stage may leave a detached build child holding torch's build lock
    bounded 10 "${EXEC[@]}" pkill -9 -f msfm_build_child >/dev/null 2>&1 || true
  fi
  if [[ "${LOCALP4:-0}" != 1 && -f "$dir/clk_$name.csv" ]]; then
    bounded 20 python3 -I dev/research/timing_table/tools/p4_validity.py "$dir/clk_$name.csv" > "$dir/p4.txt" 2>&1 || true
  fi
  echo "[rp] stage $name: exit $rc, end $(date -u +%H:%M:%S) | $(tail -1 "$dir/$name.log" 2>/dev/null | cut -c1-200)"
  return 0
}

# ------------------------------------------------------------------------------------------ round 3: identity, verify, watchdog
# (T3 decisions 2 and 3, Sol RP2-S2 / RP2-S5, Kimi R2-3) A pid alone is never signalled: every signal is bound to the
# process's kernel start time (/proc/PID/stat field 22) read when the pid was recorded, so a recycled pid never matches.
proc_start() {  # PID -> its start time in clock ticks since boot; empty when the process is gone
  local s
  s="$(cat "/proc/$1/stat" 2>/dev/null)" || return 0
  s="${s##*) }"
  # shellcheck disable=SC2086
  set -- $s
  echo "${20:-}"
}
same_proc() { [[ -n "${1:-}" && -n "${2:-}" && "$(proc_start "$1")" == "$2" ]]; }   # PID START: alive AND the same process
signal_bound() { if same_proc "${2:-}" "${3:-}"; then kill "-$1" "$2" 2>/dev/null || true; fi; }   # SIG PID START
tree_bound() {  # PID -> "pid start" of every descendant (breadth first), each start read when it is listed
  local -a q=("$1")
  local p c
  while ((${#q[@]})); do
    p="${q[0]}"
    q=("${q[@]:1}")
    for c in $(pgrep -P "$p" 2>/dev/null || true); do
      echo "$c $(proc_start "$c")"
      q+=("$c")
    done
  done
}

rp_verify_cleanup() {  # BY: ask the daemon whether the run's container still exists and check the weight scratch; write the
  # receipt; .cleanup_done ONLY when both are verified gone (the watchdog and the exit code key on it). Never trusts an
  # earlier step's exit status. (run_realprobe.sh keeps an identical copy for when this file is not sourced.)
  local by="$1" out ca sa sj v=false t
  t="$(clip 10)"
  if [[ -z "${CNAME:-}" ]]; then
    ca=true
  elif (( t > 0 )) && out="$(timeout --signal=KILL "$t" "${DOCKER[@]}" ps -a -q --filter "name=^${CNAME}\$" 2>/dev/null)"; then
    if [[ -z "$out" ]]; then ca=true; else ca=false; fi
  else
    ca=null
  fi
  if [[ "${KEEP:-0}" != 0 ]]; then sa=false; sj='"kept (--keep-scratch)"'
  elif [[ -z "${SCRATCH:-}" || ! -e "${SCRATCH:-}" ]]; then sa=true; sj=true
  else sa=false; sj=false; fi
  [[ "$ca" == true && "$sa" == true ]] && v=true
  printf '{"verified": %s, "by": "%s", "container": "%s", "container_absent": %s, "scratch": "%s", "scratch_absent": %s, "checked_utc": "%s"}\n' \
    "$v" "$by" "${CNAME:-}" "$ca" "${SCRATCH:-}" "$sj" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$RESULTS/cleanup_receipt.json" 2>/dev/null || true
  if [[ "$v" == true ]]; then touch "$RESULTS/.cleanup_done" 2>/dev/null || true; return 0; fi
  rm -f "$RESULTS/.cleanup_done" 2>/dev/null || true
  return 1
}

WD_SP=""
wd_nap() { sleep "$1" & WD_SP=$!; wait "$WD_SP" 2>/dev/null || true; WD_SP=""; }
wd_get() {  # KEY -> the last value the launcher recorded in the watchdog state file (key=value lines, read as data)
  local k v out=""
  while IFS='=' read -r k v; do [[ "$k" == "$1" ]] && out="$v"; done < "$WD_STATE" 2>/dev/null || true
  echo "$out"
}
wd_log() {
  local r
  r="$(wd_get RESULTS)"
  if [[ -n "$r" ]]; then echo "watchdog $(date -u +%H:%M:%S): $*" >> "$r/WATCHDOG.txt" 2>/dev/null || true
  else echo "watchdog $(date -u +%H:%M:%S): $*" >> "$WD_STATE.log" 2>/dev/null || true; fi
}

watchdog() {  # LAUNCHER_PID LAUNCHER_START STATE_FILE: armed at the launcher's start (the state file gains RESULTS / CNAME /
  # SCRATCH / KEEP / DOCKER / FETCHER as they come into existence). At STAGE_END: completion first (a verified cleanup ends
  # the watchdog with no signal), else TERM to the launcher only if it is still THE launcher (pid + start time). At
  # HARD_END - 15: completion again, else KILL the launcher's process tree and the fetcher (each identity-bound), remove
  # the container by name and the scratch, verify with the daemon, write the receipt. Every step is bounded (ends by HARD_END).
  local lp="$1" ls="$2" now res k ks kids fp fs
  WD_STATE="$3"
  trap '[[ -n "$WD_SP" ]] && kill "$WD_SP" 2>/dev/null; exit 0' TERM INT
  trap 'rm -f "$WD_STATE" "$WD_STATE.log" 2>/dev/null || true' EXIT   # its state file goes with it, whichever way it ends
  now=$(rp_now)
  (( STAGE_END > now )) && wd_nap $(( STAGE_END - now ))
  res="$(wd_get RESULTS)"
  if [[ -n "$res" && -e "$res/.cleanup_done" ]]; then wd_log "stage end: cleanup already verified, no signal"; return 0; fi
  if same_proc "$lp" "$ls"; then
    wd_log "stage end reached: TERM to the launcher (pid $lp, start $ls)"
    signal_bound TERM "$lp" "$ls"
  else
    wd_log "stage end reached: the launcher (pid $lp, start $ls) is gone: no signal"
  fi
  now=$(rp_now)
  (( HARD_END - 15 > now )) && wd_nap $(( HARD_END - 15 - now ))
  res="$(wd_get RESULTS)"
  if [[ -n "$res" && -e "$res/.cleanup_done" ]]; then wd_log "hard end - 15 s: cleanup verified, done"; return 0; fi
  wd_log "hard end - 15 s: no verified cleanup: KILL the launcher tree and the fetcher (identity-bound), remove container and scratch"
  if same_proc "$lp" "$ls"; then
    kids="$(tree_bound "$lp")"
    signal_bound KILL "$lp" "$ls"
    while read -r k ks; do [[ -n "$k" && "$k" != "$BASHPID" ]] && signal_bound KILL "$k" "$ks"; done <<< "$kids"
  fi
  read -r fp fs < "$res/fetch/fetcher.pid" 2>/dev/null || true   # "<pid> <start time>" written by the fetcher itself
  signal_bound KILL "${fp:-}" "${fs:-}"
  local -a DOCKER=()
  read -ra DOCKER <<< "$(wd_get DOCKER)" || true
  local CNAME SCRATCH KEEP RESULTS
  CNAME="$(wd_get CNAME)"; SCRATCH="$(wd_get SCRATCH)"; KEEP="$(wd_get KEEP)"; RESULTS="$res"
  if [[ -n "$CNAME" && ${#DOCKER[@]} -gt 0 ]]; then
    timeout --signal=KILL "$(( $(clip 6) > 0 ? $(clip 6) : 1 ))" "${DOCKER[@]}" rm -f "$CNAME" >/dev/null 2>&1 || true
  fi
  if [[ "${KEEP:-0}" == 0 && -n "$SCRATCH" && -e "$SCRATCH" ]]; then
    timeout --signal=KILL "$(( $(clip 6) > 0 ? $(clip 6) : 1 ))" rm -rf "$SCRATCH" 2>/dev/null || true
  fi
  local TREE
  TREE="$(wd_get TREE)"
  if [[ -n "$TREE" && -e "$TREE" ]]; then timeout --signal=KILL "$(( $(clip 4) > 0 ? $(clip 4) : 1 ))" rm -rf "$TREE" 2>/dev/null || true; fi
  if [[ -n "$RESULTS" ]]; then
    if rp_verify_cleanup watchdog; then wd_log "cleanup VERIFIED by the daemon"; else wd_log "cleanup NOT verified (cleanup_receipt.json)"; fi
  fi
  wd_log "done"
}
