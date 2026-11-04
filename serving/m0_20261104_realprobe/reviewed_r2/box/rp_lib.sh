# shellcheck shell=bash
# Shared launcher functions for run_realprobe.sh (sourced; also driven by the CPU fixtures with stub commands).
# Needs: RESULTS, PROBE, HARD_END (epoch s: NOTHING runs past it), STAGE_END (= HARD_END - the cleanup reserve: no stage
# runs past it), EXEC (array: runs a command in the container), EXEC_NR (array: the same as the host user, HOME unwritable),
# LOCALP4 (1 = skip the nvidia-smi P4 logger, fixtures only).
# Round 2 (Sol RP-S3, T3 decision 3): every cap is clipped to STAGE_END, every Docker / cleanup step to HARD_END.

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
}
p4_stop() { [[ -n "$LOGGER" ]] && kill "$LOGGER" 2>/dev/null || true; wait "$LOGGER" 2>/dev/null || true; LOGGER=""; }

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

watchdog() {  # LAUNCHER_PID: TERM the launcher at STAGE_END (its trap cleans up within the reserve); at HARD_END - 15 KILL it,
  # its descendants and the fetcher, remove the container and the weight scratch, all bounded so this ends by HARD_END
  local lp="$1" now
  now=$(rp_now)
  (( STAGE_END > now )) && sleep $(( STAGE_END - now ))
  if kill -0 "$lp" 2>/dev/null; then
    echo "watchdog: stage end $(date -u +%H:%M:%S) reached, TERM to the launcher" >> "$RESULTS/WATCHDOG.txt"
    kill -TERM "$lp" 2>/dev/null || true
  fi
  now=$(rp_now)
  (( HARD_END - 15 > now )) && sleep $(( HARD_END - 15 - now ))
  # the launcher's cleanup writes .cleanup_done; without it (still running, or killed without its trap) do it here
  [[ -e "$RESULTS/.cleanup_done" ]] && return 0
  echo "watchdog: HARD_END - 15 s $(date -u +%H:%M:%S): no completed cleanup: KILL the launcher (alive: $(kill -0 "$lp" 2>/dev/null && echo yes || echo no)) and clean up" >> "$RESULTS/WATCHDOG.txt"
  local kids k
  kids="$(pgrep -P "$lp" 2>/dev/null || true)"
  kill -KILL "$lp" 2>/dev/null || true
  for k in $kids; do [[ "$k" == "$BASHPID" ]] || kill -KILL "$k" 2>/dev/null || true; done
  local fp
  fp="$(cat "$RESULTS/fetch/fetcher.pid" 2>/dev/null || true)"
  [[ -n "$fp" ]] && kill -KILL "$fp" 2>/dev/null || true
  [[ -n "${CNAME:-}" ]] && timeout --signal=KILL 6 "${DOCKER[@]}" rm -f "$CNAME" >/dev/null 2>&1 || true
  if [[ "${KEEP:-0}" == 0 && -n "${SCRATCH:-}" && -d "${SCRATCH:-/nonexistent}" ]]; then
    timeout --signal=KILL 6 rm -rf "$SCRATCH" 2>/dev/null || true
    [[ -e "$SCRATCH" ]] && echo "scratch_removed=NO (watchdog)" >> "$RESULTS/scratch_removed.txt" || echo "scratch_removed=yes (watchdog)" >> "$RESULTS/scratch_removed.txt"
  fi
  echo "watchdog: done $(date -u +%H:%M:%S)" >> "$RESULTS/WATCHDOG.txt"
}
