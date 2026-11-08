#!/usr/bin/env bash
# Keep the box's own idle auto-shutdown away while the M0e v5 job runs, then give it back.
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
#                                                  v5 (Kimi): transactional - owner id, then the releaser (verified
#                                                  running), then state and flag; any failure rolls back at once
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
STATE="$FLAG.m0e3"     # "created" or "existed <mtime>": what the flag was before this job; its presence = guard active
EVERY="${IDLE_GUARD_EVERY:-120}"
GRACE="${IDLE_GUARD_GRACE:-900}"
OWNER="$FLAG.m0e3.guard"   # the id of the guard that last acquired the flag; only its expiry releaser may release it
SELF="$(readlink -f "${BASH_SOURCE[0]}")"
pstart() { local s; s="$(cat "/proc/$1/stat" 2>/dev/null)" || return 0; s="${s##*) }"; set -- $s; echo "${20:-}"; }
owner_id() { LC_ALL=C head -c 64 "$OWNER" 2>/dev/null | tr -d '\000\n'; }   # bounded (v5): OWNER may be /dev/full

start() {
  # v5 (Kimi's v4 review, blocker 1): the acquisition is transactional. The owner id and the expiry releaser come first, and
  # the releaser is verified to be running; only then are the state and the flag written. Any failure from the first write
  # on rolls the acquisition back at once (abort), so no error path leaves this job's flag behind without a releaser.
  local res="$1" until="$2" prior pid="" id
  mkdir -p "$(dirname "$FLAG")" || return 1
  id="$(date +%s)_$$"
  echo "$id" > "$OWNER" || { abort "$id" ""; return 1; }
  setsid nohup bash "$SELF" expire "$id" $(( until + GRACE )) < /dev/null > /dev/null 2>&1 &
  releaser_up "$id" || { abort "$id" ""; return 1; }
  if [[ -e "$STATE" ]]; then prior="$(cat "$STATE")" || { abort "$id" ""; return 1; }   # an earlier, killed run's record
  elif [[ -e "$FLAG" ]]; then prior="existed $(stat -c %Y "$FLAG")" || { abort "$id" ""; return 1; }
    echo "$prior" > "$STATE" || { abort "$id" ""; return 1; }
  else prior="created"; echo "$prior" > "$STATE" || { abort "$id" ""; return 1; }; fi
  touch "$FLAG" || { abort "$id" ""; return 1; }
  (
    trap 'exit 0' TERM
    while (( $(date +%s) < until )) && [[ -e "$STATE" ]]; do
      sleep "$EVERY" & wait $!
      [[ -e "$STATE" ]] && touch "$FLAG" 2>/dev/null
    done
  ) < /dev/null > /dev/null 2>&1 &
  pid=$!
  echo "$pid $(pstart "$pid")" > "$res/idle_guard.pid" || { abort "$id" "$pid"; return 1; }
  printf '{"flag": "%s", "prior": "%s", "refresh_s": %s, "until_epoch": %s, "expiry_epoch": %s, "guard_id": "%s", "flag_mtime": %s, "started_utc": "%s"}\n' \
    "$FLAG" "$prior" "$EVERY" "$until" "$(( until + GRACE ))" "$id" "$(stat -c %Y "$FLAG")" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
    > "$res/idle_guard.json" || { abort "$id" "$pid"; return 1; }
  echo "IDLE_GUARD started (prior: $prior)"
}

releaser_up() {  # v5: the expiry releaser of guard $1 is verified to be running (up to 5 s), not assumed
  local i
  for i in $(seq 1 50); do pgrep -f -- "$SELF expire $1 " > /dev/null && return 0; sleep 0.1; done
  echo "IDLE_GUARD the expiry releaser of $1 did not start" >&2
  return 1
}

abort() {  # v5: roll a failed acquisition back now. $1 = this guard's id, $2 = its refresher pid or "".
  local id="$1" rp="$2"
  [[ -n "$rp" ]] && kill -TERM "$rp" 2>/dev/null
  if [[ "$(owner_id)" == "$id" ]]; then
    release 0 > /dev/null                      # this guard took ownership: hand back the flag's prior state now
    [[ "$(owner_id)" == "$id" ]] && rm -f "$OWNER"
  fi
  # the releaser stays only if the rollback could not remove this guard's state: it is then the remaining fallback
  if [[ -e "$STATE" && "$(owner_id)" == "$id" ]]; then echo "IDLE_GUARD rollback incomplete: releaser kept" >&2
  else pkill -TERM -f -- "$SELF expire $id " 2>/dev/null; fi
  echo "IDLE_GUARD acquisition failed and was rolled back" >&2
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
  if [[ -e "$STATE" && "$(owner_id)" == "$1" ]]; then release 0; else echo "IDLE_GUARD expiry $1: not the owner, nothing done"; fi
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
