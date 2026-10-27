#!/usr/bin/env bash
# h200/multi8/sync.sh - keep results flowing off a preemptible node (push) or onto this machine (pull).
#
# A preemption deletes the node and its local NVMe. Everything that matters is under $M8_RESULTS (one dir per run:
# server argv/log, bench JSONL, launch record, nsys CSVs, torch traces) plus $M8_LOGS and the small state markers.
# This script mirrors that tree every N seconds with rsync, so the worst case is one interval of work.
#
# push (run on the node; the usual mode):
#   bash h200/multi8/sync.sh start --dest okc@laptop:/data/multi8-mirror     # detached loop, 300 s
#   bash h200/multi8/sync.sh once  --dest /mnt/usb/multi8                    # one cycle, local dir also works
#   bash h200/multi8/sync.sh status | stop
#
# pull (run on the laptop, from the same checkout):
#   bash h200/multi8/sync.sh pull okc-h200 [--interval 300]      # rsyncs remote:/data/multi8/{results,logs,state}
#   bash h200/multi8/sync.sh pull okc-h200 --once
#
# Notes:
#   * --all also syncs the big artefacts (*.nsys-rep, torchprof traces). Default skips them: they are hundreds of MB
#     and only needed for a deep dive; pull them explicitly once the node is safe.
#   * no --delete: a mirror never removes results because the node lost them.
#   * --interval is seconds (default 300). The loop retries after a failed cycle instead of dying.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=h200/multi8/lib.sh
source "$HERE/lib.sh"

ACTION="${1:-status}"; [[ $# -gt 0 ]] && shift
DEST="${M8_SYNC_DEST:-}" INTERVAL="${M8_SYNC_INTERVAL:-300}" ONCE=0 ALL=0 DELETE=0 REMOTE="" PULLDEST="${M8_SYNC_LOCAL:-$PWD/multi8-mirror}"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dest) DEST="$2"; shift 2 ;;
    --interval) INTERVAL="$2"; shift 2 ;;
    --once) ONCE=1; shift ;;
    --all) ALL=1; shift ;;
    --delete) DELETE=1; shift ;;
    --local-dest) PULLDEST="$2"; shift 2 ;;
    --dry-run) DRY=1; shift ;;
    -h|--help) sed -n '1,30p' "$0"; exit 0 ;;
    *) [[ "$ACTION" == pull && -z "$REMOTE" ]] && { REMOTE="$1"; shift; } || m8_die "sync.sh: unknown argument $1 (see --help)" ;;
  esac
done
PIDFILE="${M8_SYNC_PIDFILE:-${TMPDIR:-/tmp}/m8_sync.pid}"
LOG="${M8_SYNC_LOG:-${TMPDIR:-/tmp}/m8_sync.log}"

RSYNC_OPTS=(-a --partial --timeout=180 --human-readable)
[[ "$ALL" == 1 ]] || RSYNC_OPTS+=(--exclude '*.nsys-rep' --exclude 'torchprof/' --exclude '*.nsys-rep.*')
[[ "$DELETE" == 1 ]] && RSYNC_OPTS+=(--delete)
SSH_CMD="ssh -o BatchMode=yes -o ServerAliveInterval=15 -o ServerAliveCountMax=3 -o ConnectTimeout=20"

remote_pull_root() { printf '%s:%s' "$1" "${M8_REMOTE_ROOT:-/data/multi8}"; }

cycle_push() {
  local d="$1"
  [[ -n "$d" ]] || { echo "sync: --dest (or M8_SYNC_DEST) is required for push" >&2; return 2; }
  mkdir -p "$M8_RESULTS" "$M8_LOGS" "$M8_STATE"
  case "$d" in *:*) ;; *) mkdir -p "$d/results" "$d/logs" "$d/state" ;; esac
  printf 'host=%s utc=%s patch=%s\n' "$(hostname)" "$(date -u +%FT%TZ)" "$(m8_patch_fingerprint)" >"$M8_LOGS/manifest.txt"
  local rc=0
  m8_log "sync push -> $d (results + logs + state)"
  rsync "${RSYNC_OPTS[@]}" -e "$SSH_CMD" "$M8_RESULTS/" "$d/results/" || rc=$?
  rsync "${RSYNC_OPTS[@]}" -e "$SSH_CMD" "$M8_LOGS/" "$d/logs/" || rc=$?
  rsync "${RSYNC_OPTS[@]}" -e "$SSH_CMD" "$M8_STATE/" "$d/state/" || rc=$?
  return "$rc"
}

cycle_pull() {
  local host="$1"
  [[ -n "$host" ]] || { echo "sync: pull needs a host (ssh alias, e.g. okc-h200)" >&2; return 2; }
  local root; root="$(remote_pull_root "$host")"
  mkdir -p "$PULLDEST"
  local rc=0
  m8_log "sync pull <- $root (into $PULLDEST)"
  rsync "${RSYNC_OPTS[@]}" -e "$SSH_CMD" "$root/results/" "$PULLDEST/results/" || rc=$?
  rsync "${RSYNC_OPTS[@]}" -e "$SSH_CMD" "$root/logs/" "$PULLDEST/logs/" || rc=$?
  rsync "${RSYNC_OPTS[@]}" -e "$SSH_CMD" "$root/state/" "$PULLDEST/state/" || rc=$?
  return "$rc"
}

cycle() {  # $1 = pull|push
  if [[ "${1:-$ACTION}" == pull ]]; then
    [[ -n "$REMOTE" ]] || { echo "sync.sh pull HOST [--interval N]" >&2; return 2; }
    cycle_pull "$REMOTE"
  else
    cycle_push "$DEST"
  fi
}

case "$ACTION" in
  status)
    if [[ -s "$PIDFILE" ]] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
      echo "sync: running (pid $(cat "$PIDFILE"), log $LOG)"
      tail -3 "$LOG" 2>/dev/null | sed 's/^/  /'
    else
      echo "sync: not running"
    fi
    exit 0 ;;
  stop)
    pid="$(cat "$PIDFILE" 2>/dev/null || true)"
    if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
      kill "$pid" 2>/dev/null; sleep 1
      kill -0 "$pid" 2>/dev/null && kill -9 "$pid" 2>/dev/null
      rm -f "$PIDFILE"
      echo "sync: stopped"
    else echo "sync: not running"; rm -f "$PIDFILE"; fi
    exit 0 ;;
  once)
    T0=$(date +%s); cycle; rc=$?; T1=$(date +%s)
    m8_log "sync: one cycle in $((T1 - T0))s (rc=$rc)"
    exit "$rc" ;;
  start|pull|loop)
    if [[ -s "$PIDFILE" ]] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
      echo "sync: already running (pid $(cat "$PIDFILE")); use stop first" >&2; exit 1
    fi
    # validate before detaching: a typo in --dest must fail now, not in a log nobody reads
    if [[ "$ACTION" == pull ]]; then
      [[ -n "$REMOTE" ]] || m8_die "sync.sh pull HOST [--interval N]"
    else
      [[ -n "$DEST" ]] || m8_die "sync.sh start --dest user@host:/path (or M8_SYNC_DEST)"
    fi
    if (( DRY )); then
      printf '+ (loop every %ss) rsync %s -e "%s" %s/\n' "$INTERVAL" "${RSYNC_OPTS[*]}" "$SSH_CMD" \
        "${DEST:-$REMOTE:${M8_REMOTE_ROOT:-/data/multi8}}"
      exit 0
    fi
    SELF="$(readlink -f "$0")"
    M8_SYNC_INTERVAL="$INTERVAL" M8_LOOP_ACTION="$ACTION" M8_LOOP_DEST="$DEST" M8_LOOP_REMOTE="$REMOTE" \
      nohup bash "$SELF" __loop >>"$LOG" 2>&1 &
    sleep 1
    if [[ -s "$PIDFILE" ]] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
      m8_log "sync: running as pid $(cat "$PIDFILE") every ${INTERVAL}s (log: $LOG)"
    else
      m8_log "sync: failed to start; last lines of $LOG:"; tail -10 "$LOG" 2>/dev/null >&2; exit 1
    fi
    exit 0 ;;
  __loop)
    LOOP_ACTION="${M8_LOOP_ACTION:-start}"; DEST="${M8_LOOP_DEST:-$DEST}"; REMOTE="${M8_LOOP_REMOTE:-$REMOTE}"
    echo $$ >"$PIDFILE"
    trap 'rm -f "$PIDFILE"' EXIT INT TERM
    m8_log "sync: loop started (pid $$, every ${INTERVAL}s, action=$LOOP_ACTION)"
    while :; do
      T0=$(date +%s); cycle "$LOOP_ACTION"; rc=$?; T1=$(date +%s)
      printf '[sync %s] cycle rc=%s in %ss\n' "$(date -u +%FT%TZ)" "$rc" "$((T1 - T0))" >>"$LOG"
      sleep "$INTERVAL"
    done ;;
  *) m8_die "sync.sh: unknown action '$ACTION' (start|once|status|stop|pull)" ;;
esac
