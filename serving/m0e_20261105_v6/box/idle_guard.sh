#!/usr/bin/env bash
# Keep the box's own idle auto-shutdown away while the M0e v6 job runs, then give it back.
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
#                                                  v6 (Kimi): FLAG/STATE/OWNER must be absent or regular files; the
#                                                  owner id must read back; a rollback that leaves STATE keeps the
#                                                  owner and the releaser, which retries every $IDLE_GUARD_RETRY s (60)
#   bash idle_guard.sh stop RESULTS                stop the refresher; the flag stays fresh for the session's fetch
#   bash idle_guard.sh release [DELAY_S]           after DELAY_S: remove the flag if this job created it, else restore
#                                                  its prior mtime; idempotent (the operator session and the launcher's
#                                                  delayed release both call it)
#   bash idle_guard.sh expire GUARD_ID EPOCH       (the expiry releaser) at EPOCH, or on SIGTERM (a guest shutdown):
#                                                  release, only if guard GUARD_ID still owns the flag (a later guard's
#                                                  flag is never touched)
# IDLE_FLAG overrides the flag path, IDLE_GUARD_GRACE the expiry grace, IDLE_GUARD_RETRY the releaser's retry period
# (tests only).
set -uo pipefail
FLAG="${IDLE_FLAG:-/home/okc/okc_dev/NO_IDLE_SHUTDOWN}"
STATE="$FLAG.m0e3"     # "created" or "existed <mtime>": what the flag was before this job; its presence = guard active
EVERY="${IDLE_GUARD_EVERY:-120}"
GRACE="${IDLE_GUARD_GRACE:-900}"
RETRY="${IDLE_GUARD_RETRY:-60}"   # v6: a failed expiry release is retried this often
OWNER="$FLAG.m0e3.guard"   # the id of the guard that last acquired the flag; only its expiry releaser may release it
SELF="$(readlink -f "${BASH_SOURCE[0]}")"
pstart() { local s; s="$(cat "/proc/$1/stat" 2>/dev/null)" || return 0; s="${s##*) }"; set -- $s; echo "${20:-}"; }
owner_id() { LC_ALL=C head -c 64 "$OWNER" 2>/dev/null | tr -d '\000\n'; }   # bounded (v5): OWNER may be /dev/full
plain() { [[ ! -L "$1" ]] && { [[ ! -e "$1" ]] || [[ -f "$1" ]]; }; }   # v6: absent, or a regular file that is no symlink

start() {
  # v5 (Kimi's v4 review, blocker 1): the acquisition is transactional. The owner id and the expiry releaser come first, and
  # the releaser is verified to be running; only then are the state and the flag written. Any failure from the first write
  # on rolls the acquisition back at once (abort), so no error path leaves this job's flag behind without a releaser.
  # v6 (Kimi's v5 re-check): FLAG, STATE and OWNER must be absent or regular files (no symlink, device or directory),
  # checked before any write; the owner id must read back before the releaser starts; from then on this guard owns the
  # flag (owned=1), and abort keeps its owner and releaser for as long as its state survives.
  local res="$1" until="$2" prior pid="" id f
  mkdir -p "$(dirname "$FLAG")" || return 1
  for f in "$FLAG" "$STATE" "$OWNER"; do
    plain "$f" || { echo "IDLE_GUARD $f is a symlink or not a regular file: refusing (nothing written)" >&2; return 1; }
  done
  id="$(date +%s)_$$"
  echo "$id" > "$OWNER" || { abort "$id" "" 0; return 1; }
  [[ "$(owner_id)" == "$id" ]] || { echo "IDLE_GUARD the owner id did not read back" >&2; abort "$id" "" 0; return 1; }
  setsid nohup bash "$SELF" expire "$id" $(( until + GRACE )) < /dev/null > /dev/null 2>&1 &
  releaser_up "$id" || { abort "$id" "" 1; return 1; }
  if [[ -e "$STATE" ]]; then prior="$(cat "$STATE")" || { abort "$id" "" 1; return 1; }   # an earlier, killed run's record
  elif [[ -e "$FLAG" ]]; then prior="existed $(stat -c %Y "$FLAG")" || { abort "$id" "" 1; return 1; }
    echo "$prior" > "$STATE" || { abort "$id" "" 1; return 1; }
  else prior="created"; echo "$prior" > "$STATE" || { abort "$id" "" 1; return 1; }; fi
  touch "$FLAG" || { abort "$id" "" 1; return 1; }
  (
    trap 'exit 0' TERM
    while (( $(date +%s) < until )) && [[ -e "$STATE" ]]; do
      sleep "$EVERY" & wait $!
      [[ -e "$STATE" ]] && touch "$FLAG" 2>/dev/null
    done
  ) < /dev/null > /dev/null 2>&1 &
  pid=$!
  echo "$pid $(pstart "$pid")" > "$res/idle_guard.pid" || { abort "$id" "$pid" 1; return 1; }
  printf '{"flag": "%s", "prior": "%s", "refresh_s": %s, "until_epoch": %s, "expiry_epoch": %s, "guard_id": "%s", "flag_mtime": %s, "started_utc": "%s"}\n' \
    "$FLAG" "$prior" "$EVERY" "$until" "$(( until + GRACE ))" "$id" "$(stat -c %Y "$FLAG")" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
    > "$res/idle_guard.json" || { abort "$id" "$pid" 1; return 1; }
  echo "IDLE_GUARD started (prior: $prior)"
}

releaser_up() {  # v5: the expiry releaser of guard $1 is verified to be running (up to 5 s), not assumed
  local i
  for i in $(seq 1 50); do pgrep -f -- "$SELF expire $1 " > /dev/null && return 0; sleep 0.1; done
  echo "IDLE_GUARD the expiry releaser of $1 did not start" >&2
  return 1
}

abort() {  # roll a failed acquisition back now. $1 = this guard's id, $2 = its refresher pid or "", $3 = 1 if it owned the flag
  local id="$1" rp="$2" owned="${3:-0}"
  [[ -n "$rp" ]] && kill -TERM "$rp" 2>/dev/null
  if (( owned )); then
    release 0 > /dev/null                      # hand back the flag's prior state now (checked steps: flag, STATE, OWNER)
    if [[ -e "$STATE" ]]; then                 # v6: the rollback did not finish: keep a valid owner and the releaser,
      [[ "$(owner_id)" == "$id" ]] || { echo "$id" > "$OWNER" && [[ "$(owner_id)" == "$id" ]]; } \
        || echo "IDLE_GUARD rollback incomplete and the owner id could not be restored" >&2
      echo "IDLE_GUARD acquisition failed; rollback incomplete: this guard's state survives, its releaser stays and retries" >&2
      return 0
    fi
  fi
  [[ "$(owner_id)" == "$id" ]] && rm -f "$OWNER"       # nothing of this guard is left: drop its owner id,
  pkill -TERM -f -- "$SELF expire $id " 2>/dev/null   # and its releaser may go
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
  # v6 (Kimi): checked steps in this order - the flag, then STATE, then OWNER. At the first failure the record and its
  # owner stay, so the expiry releaser (which retries) or a later release can finish; exit 1 says the release failed.
  if [[ "$what" == created ]]; then
    rm -f "$FLAG" && [[ ! -e "$FLAG" && ! -L "$FLAG" ]] || { echo "IDLE_GUARD release: the flag could not be removed" >&2; return 1; }
  elif [[ "$what" == existed && -e "$FLAG" ]]; then
    touch -d "@$mt" "$FLAG" || { echo "IDLE_GUARD release: the flag's prior mtime could not be restored" >&2; return 1; }
  fi
  rm -f "$STATE" && [[ ! -e "$STATE" ]] || { echo "IDLE_GUARD release: the state could not be removed" >&2; return 1; }
  rm -f "$OWNER"
  echo "IDLE_GUARD released ($what${mt:+ $mt})"
}

owner_release() {  # 0: released, or nothing of guard $1 is left to release; 1: its release failed (to be retried)
  if [[ -e "$STATE" && "$(owner_id)" == "$1" ]]; then release 0; else echo "IDLE_GUARD expiry $1: not the owner, nothing done"; fi
}

expire() {
  local id="$1" at="$2" now sl=""
  # A guest shutdown (systemd's SIGTERM to every process) before the expiry also hands the flag back, so a VM stopped after
  # a failed operator release does not boot again with this job's flag on /home (the creation-time check honours any age).
  trap '[[ -n "$sl" ]] && kill "$sl" 2>/dev/null; owner_release "$id"; exit 0' TERM
  while now="$(date +%s)"; (( now < at )); do sleep $(( at - now < 60 ? at - now : 60 )) & sl=$!; wait "$sl"; done
  until owner_release "$id"; do sleep "$RETRY" & sl=$!; wait "$sl"; done   # v6: retried until released or not the owner
}

case "${1:-}" in
  start) start "$2" "$3" ;;
  expire) expire "$2" "$3" ;;
  stop) stop "$2" ;;
  release) release "${2:-0}" ;;
  *) echo "usage: $0 start RESULTS UNTIL_EPOCH | stop RESULTS | release [DELAY_S] | expire GUARD_ID EPOCH" >&2; exit 2 ;;
esac
