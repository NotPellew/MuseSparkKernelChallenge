# shellcheck shell=bash
# Shared launcher functions for run_realprobe.sh (sourced; also driven by tests/fixtures_cpu.py with a stub EXEC).
# Needs: RESULTS, PROBE, HARD_END (epoch s), EXEC (array: the command prefix that runs a command in the container),
# LOCALP4 (1 = skip the nvidia-smi P4 logger, fixtures only).

LOGGER=""
rp_now() { date +%s; }

p4_start() {  # FILE: 100 ms P4 clock log (report only, as the qualification); judged by p4_validity.py afterwards
  [[ "${LOCALP4:-0}" == 1 ]] && return 0
  local reason=clocks_event_reasons.active
  nvidia-smi --query-gpu=$reason --format=csv,noheader >/dev/null 2>&1 || reason=clocks_throttle_reasons.active
  nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,$reason,utilization.gpu,power.draw --format=csv,noheader -lms 100 \
    > "$1" 2>&1 & LOGGER=$!
}
p4_stop() { [[ -n "$LOGGER" ]] && kill "$LOGGER" 2>/dev/null || true; wait "$LOGGER" 2>/dev/null || true; LOGGER=""; }

cap_for() {  # NOMINAL_S -> min(nominal, time left before HARD_END minus a 60 s reserve); prints 0 when < 60 s remain
  local nominal="$1" left
  left=$(( HARD_END - $(rp_now) - 60 ))
  if (( left < 60 )); then echo 0; elif (( left < nominal )); then echo "$left"; else echo "$nominal"; fi
}

run_stage() {  # DIR NAME NOMINAL_CAP_S MARGIN_S -- one stage in the container: hard cap inside (timeout) and outside
  local d="$1" name="$2" nominal="$3" margin="$4" cap dir rc
  dir="$RESULTS/$d"
  cap="$(cap_for "$nominal")"
  if (( cap == 0 )); then
    echo "skipped: the batch's hard end ($(date -u -d "@$HARD_END" +%H:%M:%S) UTC) leaves no time" > "$RESULTS/$d.skipped"
    echo "[rp] stage $name: SKIPPED (no time left)"
    return 0
  fi
  mkdir -p "$dir/run"
  echo "[rp] stage $name: cap ${cap}s (nominal ${nominal}s), start $(date -u +%H:%M:%S)"
  p4_start "$dir/clk_$name.csv"
  set +e
  timeout --signal=KILL $(( cap + 45 )) "${EXEC[@]}" timeout --signal=TERM --kill-after=20s "${cap}s" \
    python3 -u "$PROBE/box/realprobe.py" "$name" --out "$dir/run" --budget-s $(( cap - margin )) > "$dir/$name.log" 2>&1
  rc=$?
  set -e
  p4_stop
  echo "$rc" > "$dir/exitcode"
  if [[ "${LOCALP4:-0}" != 1 && -f "$dir/clk_$name.csv" ]]; then
    python3 -I dev/research/timing_table/tools/p4_validity.py "$dir/clk_$name.csv" > "$dir/p4.txt" 2>&1 || true
  fi
  echo "[rp] stage $name: exit $rc, end $(date -u +%H:%M:%S) | $(tail -1 "$dir/$name.log" 2>/dev/null | cut -c1-200)"
  return 0
}
