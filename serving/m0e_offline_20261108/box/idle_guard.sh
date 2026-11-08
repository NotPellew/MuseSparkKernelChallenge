#!/usr/bin/env bash
# Keep the box's own idle auto-shutdown away while the M0e offline job runs, then give it back.
# The box's check (/usr/local/sbin/okc-idle-check, every 5 min) powers the VM off after IDLE_MIN idle minutes (GRACE_MIN
# after boot) unless: ~/okc_dev/NO_IDLE_SHUTDOWN exists (the live, tightened version honours it only while its mtime is
# < 90 min old), a ~/okc_dev/jobs/*/state says queued/running, a GPU compute process exists at that instant, or a tty login
# exists. It never looks at run.lock. Sources: h200/h100_cloud_init.yaml lines 20-39 (IDLE_MIN=20 GRACE_MIN=15
# FLAG_MAX_MIN=90; applied to the live VM, NOTES.md:699) and the VM's creation-time user data (IDLE_MIN=45 GRACE_MIN=60,
# flag without age limit; h200/results/rintv4_p7_i4obsv4_20261101T174647Z_control/api_final_close.stdout). This job has
# GPU-free gaps (stage 2b setup, arm restarts, builds, fetch waits) and runs up to about 76 min, so it needs the flag.
#   bash idle_guard.sh start RESULTS UNTIL_EPOCH   record the flag's prior state, touch it, refresh it every
#                                                  $IDLE_GUARD_EVERY s (120) until UNTIL_EPOCH or the release; and, as part
#                                                  of the acquisition (v4, Sol B3), start the expiry releaser: in its own
#                                                  session it hands the flag back at UNTIL_EPOCH + $IDLE_GUARD_GRACE s (900,
#                                                  the session's fetch grace) unless that already happened, so an early
#                                                  EXIT, a killed launcher or a failed operator release cannot leave the
#                                                  flag behind while the VM is up
#   bash idle_guard.sh stop RESULTS                stop the refresher; the flag stays fresh for the session's fetch
#   bash idle_guard.sh release [DELAY_S]           after DELAY_S: remove the flag if this job created it, else restore
#                                                  its prior mtime; idempotent (the operator session and the launcher's
#                                                  delayed release both call it)
#   bash idle_guard.sh expire GUARD_ID EPOCH       (the expiry releaser) at EPOCH, or on SIGTERM (a guest shutdown):
#                                                  release, only if guard GUARD_ID still owns the flag (a later guard's
#                                                  flag is never touched)
# IDLE_FLAG overrides the flag path, IDLE_GUARD_GRACE the expiry grace (tests only).
set -uo pipefail
FLAG="${IDLE_FLAG:-/home/okc/okc_dev/NO_IDLE_SHUTDOWN}"
STATE="$FLAG.m0e_offline"     # "created" or "existed <mtime>": what the flag was before this job; its presence = guard active
EVERY="${IDLE_GUARD_EVERY:-120}"
GRACE="${IDLE_GUARD_GRACE:-900}"
OWNER="$FLAG.m0e_offline.guard"   # the id of the guard that last acquired the flag; only its expiry releaser may release it
SELF="$(readlink -f "${BASH_SOURCE[0]}")"
pstart() { local s; s="$(cat "/proc/$1/stat" 2>/dev/null)" || return 0; s="${s##*) }"; set -- $s; echo "${20:-}"; }

start() {
  local res="$1" until="$2" prior pid id
  # Kimi v4 acquisition hole: refuse hostile metadata before touching the flag. Roll back any later error.
  [[ ! -L "$STATE" && ! -L "$OWNER" && ! -d "$STATE" && ! -d "$OWNER" && ! -L "$FLAG" ]] || return 1
  trap 'release 0 >/dev/null 2>&1' EXIT
  mkdir -p "$(dirname "$FLAG")" || return 1
  if [[ -e "$STATE" ]]; then prior="$(cat "$STATE")"        # a guard of an earlier, killed run: keep its record
  elif [[ -e "$FLAG" ]]; then prior="existed $(stat -c %Y "$FLAG")"; echo "$prior" > "$STATE" || return 1
  else prior="created"; echo "$prior" > "$STATE" || return 1; fi
  touch "$FLAG" || return 1
  id="$(date +%s)_$$"
  echo "$id" > "$OWNER" || return 1
  setsid nohup bash "$SELF" expire "$id" $(( until + GRACE )) < /dev/null > /dev/null 2>&1 &
  kill -0 "$!" || return 1
  (
    trap 'exit 0' TERM
    while (( $(date +%s) < until )) && [[ -e "$STATE" ]]; do
      sleep "$EVERY" & wait $!
      [[ -e "$STATE" ]] && touch "$FLAG" 2>/dev/null
    done
  ) < /dev/null > /dev/null 2>&1 &
  pid=$!
  kill -0 "$pid" || return 1
  echo "$pid $(pstart "$pid")" > "$res/idle_guard.pid"
  date -u >/dev/null
  printf '{"flag": "%s", "prior": "%s", "refresh_s": %s, "until_epoch": %s, "expiry_epoch": %s, "guard_id": "%s", "flag_mtime": %s, "started_utc": "%s"}\n' \
    "$FLAG" "$prior" "$EVERY" "$until" "$(( until + GRACE ))" "$id" "$(stat -c %Y "$FLAG")" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$res/idle_guard.json"
  trap - EXIT
  echo "IDLE_GUARD started (prior: $prior)"
}

stop() {
  local res="$1" pid="" st=""
  { read -r pid st < "$res/idle_guard.pid"; } 2>/dev/null || true
  [[ -n "$pid" && -n "$st" && "$(pstart "$pid")" == "$st" ]] && kill -TERM "$pid" 2>/dev/null
  [[ -e "$STATE" ]] && touch "$FLAG" 2>/dev/null
  echo "IDLE_GUARD refresher stopped; flag $( [[ -e "$FLAG" ]] && echo fresh || echo absent )" | tee -a "$res/idle_guard.log"
}

release() {
  local delay="${1:-0}" what="" mt=""
  (( delay > 0 )) && sleep "$delay"
  if [[ ! -e "$STATE" ]]; then echo "IDLE_GUARD nothing to release"; return 0; fi
  read -r what mt < "$STATE"
  rm -f "$STATE" "$OWNER"
  if [[ "$what" == created ]]; then rm -f "$FLAG"
  elif [[ "$what" == existed && -e "$FLAG" ]]; then touch -d "@$mt" "$FLAG"; fi
  echo "IDLE_GUARD released ($what${mt:+ $mt})"
}

owner_release() {
  if [[ -e "$STATE" && "$(cat "$OWNER" 2>/dev/null)" == "$1" ]]; then release 0; else echo "IDLE_GUARD expiry $1: not the owner, nothing done"; fi
}

expire() {
  local id="$1" at="$2" now sl=""
  # A guest shutdown (systemd's SIGTERM to every process) before the expiry also hands the flag back, so a VM stopped after
  # a failed operator release does not boot again with this job's flag on /home (the creation-time check honours any age).
  trap '[[ -n "$sl" ]] && kill "$sl" 2>/dev/null; owner_release "$id"; exit 0' TERM
  while now="$(date +%s)"; (( now < at )); do sleep $(( at - now < 60 ? at - now : 60 )) & sl=$!; wait "$sl"; done
  owner_release "$id"
}

case "${1:-}" in
  start) start "$2" "$3" ;;
  expire) expire "$2" "$3" ;;
  stop) stop "$2" ;;
  release) release "${2:-0}" ;;
  *) echo "usage: $0 start RESULTS UNTIL_EPOCH | stop RESULTS | release [DELAY_S] | expire GUARD_ID EPOCH" >&2; exit 2 ;;
esac
