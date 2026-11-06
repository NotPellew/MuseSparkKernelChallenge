#!/usr/bin/env bash
# Keep the box's own idle auto-shutdown away while the M0e v3 job runs, then give it back.
# The box's check (/usr/local/sbin/okc-idle-check, every 5 min) powers the VM off after IDLE_MIN idle minutes (GRACE_MIN
# after boot) unless: ~/okc_dev/NO_IDLE_SHUTDOWN exists (the live, tightened version honours it only while its mtime is
# < 90 min old), a ~/okc_dev/jobs/*/state says queued/running, a GPU compute process exists at that instant, or a tty login
# exists. It never looks at run.lock. Sources: h200/h100_cloud_init.yaml lines 20-39 (IDLE_MIN=20 GRACE_MIN=15
# FLAG_MAX_MIN=90; applied to the live VM, NOTES.md:699) and the VM's creation-time user data (IDLE_MIN=45 GRACE_MIN=60,
# flag without age limit; h200/results/rintv4_p7_i4obsv4_20261101T174647Z_control/api_final_close.stdout). This job has
# GPU-free gaps (stage 2b setup, arm restarts, builds, fetch waits) and runs up to about 76 min, so it needs the flag.
#   bash idle_guard.sh start RESULTS UNTIL_EPOCH   record the flag's prior state, touch it, refresh it every
#                                                  $IDLE_GUARD_EVERY s (120) until UNTIL_EPOCH or the release
#   bash idle_guard.sh stop RESULTS                stop the refresher; the flag stays fresh for the session's fetch
#   bash idle_guard.sh release [DELAY_S]           after DELAY_S: remove the flag if this job created it, else restore
#                                                  its prior mtime; idempotent (the operator session and the launcher's
#                                                  delayed release both call it)
# IDLE_FLAG overrides the flag path (tests only).
set -uo pipefail
FLAG="${IDLE_FLAG:-/home/okc/okc_dev/NO_IDLE_SHUTDOWN}"
STATE="$FLAG.m0e3"     # "created" or "existed <mtime>": what the flag was before this job; its presence = guard active
EVERY="${IDLE_GUARD_EVERY:-120}"
pstart() { local s; s="$(cat "/proc/$1/stat" 2>/dev/null)" || return 0; s="${s##*) }"; set -- $s; echo "${20:-}"; }

start() {
  local res="$1" until="$2" prior pid
  mkdir -p "$(dirname "$FLAG")" || return 1
  if [[ -e "$STATE" ]]; then prior="$(cat "$STATE")"        # a guard of an earlier, killed run: keep its record
  elif [[ -e "$FLAG" ]]; then prior="existed $(stat -c %Y "$FLAG")"; echo "$prior" > "$STATE" || return 1
  else prior="created"; echo "$prior" > "$STATE" || return 1; fi
  touch "$FLAG" || return 1
  (
    trap 'exit 0' TERM
    while (( $(date +%s) < until )) && [[ -e "$STATE" ]]; do
      sleep "$EVERY" & wait $!
      [[ -e "$STATE" ]] && touch "$FLAG" 2>/dev/null
    done
  ) < /dev/null > /dev/null 2>&1 &
  pid=$!
  echo "$pid $(pstart "$pid")" > "$res/idle_guard.pid"
  printf '{"flag": "%s", "prior": "%s", "refresh_s": %s, "until_epoch": %s, "flag_mtime": %s, "started_utc": "%s"}\n' \
    "$FLAG" "$prior" "$EVERY" "$until" "$(stat -c %Y "$FLAG")" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$res/idle_guard.json"
  echo "IDLE_GUARD started (prior: $prior)"
}

stop() {
  local res="$1" pid="" st=""
  read -r pid st < "$res/idle_guard.pid" 2>/dev/null || true
  [[ -n "$pid" && -n "$st" && "$(pstart "$pid")" == "$st" ]] && kill -TERM "$pid" 2>/dev/null
  [[ -e "$STATE" ]] && touch "$FLAG" 2>/dev/null
  echo "IDLE_GUARD refresher stopped; flag $( [[ -e "$FLAG" ]] && echo fresh || echo absent )" | tee -a "$res/idle_guard.log"
}

release() {
  local delay="${1:-0}" what="" mt=""
  (( delay > 0 )) && sleep "$delay"
  if [[ ! -e "$STATE" ]]; then echo "IDLE_GUARD nothing to release"; return 0; fi
  read -r what mt < "$STATE"
  rm -f "$STATE"
  if [[ "$what" == created ]]; then rm -f "$FLAG"
  elif [[ "$what" == existed && -e "$FLAG" ]]; then touch -d "@$mt" "$FLAG"; fi
  echo "IDLE_GUARD released ($what${mt:+ $mt})"
}

case "${1:-}" in
  start) start "$2" "$3" ;;
  stop) stop "$2" ;;
  release) release "${2:-0}" ;;
  *) echo "usage: $0 start RESULTS UNTIL_EPOCH | stop RESULTS | release [DELAY_S]" >&2; exit 2 ;;
esac
