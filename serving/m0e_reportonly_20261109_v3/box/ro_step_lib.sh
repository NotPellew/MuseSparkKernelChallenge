# shellcheck shell=bash
# v3 (Sol's re-check of v2): the helpers of the in-container step scripts (box/ro_step_decode.sh, box/ro_step_companion.sh).
# Each step runs as ONE container (`docker run -d --rm --init --name NAME`, box/ro_lib.sh); inside it, every command's
# timeout comes from the ONE absolute end the host passed in (STEP_WORK_END), never from a fresh per-command allowance:
#   step NAME CAP CMD...  TERM at min(CAP, end - now - 6) s, KILL 5 s later, so it is over by end - 1; it writes
#                         NAME.cap / .rc / .seconds / .log, or NAME.skipped (and returns 124) when less than 5 s would be left.
#   finish OUTCOME        the step's outcome line, then the records back to the host user (bounded by the same end), exit 0.
# The host kills the whole container (every process in it, docker kill) if the script has not ended by its end.
step_left() { echo $(( STEP_WORK_END - $(date +%s) )); }
step_readf() { local x; { read -r x < "$1"; } 2>/dev/null && echo "$x" || echo none; }
step() {
  local name="$1" cap="$2" c t0 rc
  shift 2
  c=$(( $(step_left) - 6 ))
  (( c > cap )) && c=$cap
  if (( c < 5 )); then echo "skipped: $(( c > 0 ? c : 0 )) s left before the step's end" > "$STEP_DIR/$name.skipped"; return 124; fi
  echo "$c" > "$STEP_DIR/$name.cap"
  t0=$(date +%s)
  timeout --signal=TERM --kill-after=5 "$c" "$@" > "$STEP_DIR/$name.log" 2>&1
  rc=$?
  echo "$rc" > "$STEP_DIR/$name.rc"
  echo $(( $(date +%s) - t0 )) > "$STEP_DIR/$name.seconds"
  return "$rc"
}
finish() {
  local c
  echo "$1" > "$STEP_DIR/step_outcome.txt"
  c=$(( $(step_left) - 1 ))
  (( c >= 1 )) && timeout --signal=KILL "$c" chown -R "$STEP_OWNER" "$STEP_DIR" 2>/dev/null
  exit 0
}
