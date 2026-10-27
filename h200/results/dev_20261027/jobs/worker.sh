#!/usr/bin/env bash
# okc_dev FIFO job worker, written by h200/remote_dev.sh (do not edit: `up` / `queue` rewrite it).
# Runs $STATE/jobs/<id>/ jobs in id order: exclusive one at a time, up to 2 consecutive shared together, up to 3 cpu
# next to anything. A crashed or failed job never stops the loop. Stopped by SIGTERM (`remote_dev.sh down`).
set -uo pipefail
REPO="${1:-$HOME/MuseSparkKernelChallenge}" STATE="${2:-$HOME/okc_dev}" NAME="${3:-okc_dev}"
JOBS="$STATE/jobs" LOCK="$STATE/run.lock" WLOG="$JOBS/worker.log" ENQ="$JOBS/enq.lock"
CACHE="$REPO/h200/results/.cache"
mkdir -p "$JOBS"
logw() { echo "[worker $(date -u +%FT%TZ)] $*" >>"$WLOG"; }
DOCKER=()
if command -v docker >/dev/null 2>&1; then
  if docker info >/dev/null 2>&1; then DOCKER=(docker)
  elif sudo -n docker info >/dev/null 2>&1; then DOCKER=(sudo -n docker); fi
fi
trap 'logw "SIGTERM: worker $$ stops (a running job dies with the container on down)"; exit 0' TERM
trap '' HUP
exec 200>>"$JOBS/worker.lock"
flock -n 200 || { logw "another worker holds $JOBS/worker.lock: $$ exits"; exit 0; }
echo $$ >"$JOBS/worker.pid"
set -m  # every background job becomes its own process group, so `cancel --force` can kill the whole job tree
logw "started pid $$ repo=$REPO container=$NAME docker=${DOCKER[*]:-none}"

job_dirs() { local d; for d in "$JOBS"/[0-9][0-9][0-9][0-9]-*; do [[ -d "$d" ]] && printf '%s\n' "$d"; done; }
scan() {  # one pass over the queue: Q_GPU/Q_CPU = first queued job of that kind, N_GPU/N_SH/N_CPU = running counts
  Q_GPU="" Q_CPU="" N_GPU=0 N_SH=0 N_CPU=0
  local d st lane
  while IFS= read -r d; do
    st="$(cat "$d/state" 2>/dev/null)"
    [[ "$st" == running || "$st" == queued ]] || continue
    lane="$(cat "$d/lane" 2>/dev/null)"
    if [[ "$st" == running ]]; then
      if [[ "$lane" == cpu ]]; then N_CPU=$((N_CPU + 1))
      else N_GPU=$((N_GPU + 1)); [[ "$lane" == s ]] && N_SH=$((N_SH + 1)); fi
    elif [[ "$lane" == cpu ]]; then [[ -z "$Q_CPU" ]] && Q_CPU="$d"
    else [[ -z "$Q_GPU" ]] && Q_GPU="$d"; fi
  done < <(job_dirs)
}
claim() {  # queued -> running under the enqueue lock, so a `cancel` never loses a race silently
  local d="$1" st
  exec 7>>"$ENQ"
  flock -w 20 7 || { exec 7>&-; return 2; }
  st="$(cat "$d/state" 2>/dev/null)"
  if [[ "$st" != queued ]]; then exec 7>&-; return 1; fi
  date -u +%FT%TZ >"$d/started"; date -u +%s >"$d/_t0"
  echo running >"$d/state"
  exec 7>&-
}
finalize() {  # $1 dir, $2 rc
  local d="$1" rc="$2" st
  [[ -s "$d/_tend" ]] || { date -u +%FT%TZ >"$d/ended"; date -u +%s >"$d/_tend"; }
  cp -f "$d/_tend" "$d/_t1" 2>/dev/null || date -u +%s >"$d/_t1"
  echo "$rc" >"$d/rc"
  if [[ -f "$d/cancel" ]]; then st=cancelled
  elif [[ "$rc" == 0 ]]; then st=done
  else st=failed; fi
  echo "$st" >"$d/state"
  rm -f "$d/pid"
  logw "job $(basename "$d") $st rc=$rc"
}
exec_job() {  # $1 dir: the whole job in this process; appends to $d/log, writes $d/_exit
  local d="$1" lane to rc=1 l
  lane="$(cat "$d/lane" 2>/dev/null)"; to="$(cat "$d/timeout" 2>/dev/null)"
  local -a envs=() cmd=()
  if [[ -s "$d/env" ]]; then while IFS= read -r l; do envs+=(-e "$l"); done <"$d/env"; fi
  while IFS= read -r l; do cmd+=("$l"); done <"$d/cmd"
  {
    echo "===== $(basename "$d") lane=$lane timeout=${to:-none} start $(date -u +%FT%TZ) host=$(hostname)"
    printf 'cmd: %s\n' "$(printf '%q ' "${cmd[@]}")"
  } >>"$d/log"
  if [[ ${#DOCKER[@]} -eq 0 ]]; then
    echo "[job] docker is not usable on $(hostname)" >>"$d/log"; rc=97
  elif ! "${DOCKER[@]}" inspect -f '{{.State.Running}}' "$NAME" 2>/dev/null | grep -qx true; then
    echo "[job] container $NAME is not running: bash h200/remote_dev.sh up" >>"$d/log"; rc=97
  else
    # stale compile locks of a killed build (inside.sh clears them too): only in the exclusive lane, where nothing
    # else can be building - a shared or cpu job next to us may well be building right now
    if [[ "$lane" == x ]]; then
      [[ -d "$CACHE/torch_ext" ]] && find "$CACHE/torch_ext" -maxdepth 3 -name lock -type f -delete 2>/dev/null
      [[ -d "$CACHE/tmp" ]] && find "$CACHE/tmp" -mindepth 2 -maxdepth 3 -name lock -type f -delete 2>/dev/null
    fi
    if [[ -n "$to" ]]; then
      "${DOCKER[@]}" exec -w "$REPO" "${envs[@]}" "$NAME" timeout -s TERM -k 10 "$to" "${cmd[@]}" >>"$d/log" 2>&1
    else
      "${DOCKER[@]}" exec -w "$REPO" "${envs[@]}" "$NAME" "${cmd[@]}" >>"$d/log" 2>&1
    fi
    rc=$?
    if [[ -n "$to" ]]; then
      case $rc in 124|137|143) echo "[job] timed out (--timeout $to, rc=$rc)" >>"$d/log" ;; esac
    fi
  fi
  echo "===== $(basename "$d") end $(date -u +%FT%TZ) rc=$rc" >>"$d/log"
  date -u +%FT%TZ >"$d/ended"; date -u +%s >"$d/_tend"
  echo "$rc" >"$d/_exit.tmp"; mv -f "$d/_exit.tmp" "$d/_exit"
  return "$rc"
}
start_job() {  # $1 dir -> 0 started, 1 not now (lock held elsewhere or the job was cancelled)
  local d="$1" lane pid
  lane="$(cat "$d/lane" 2>/dev/null)"
  if [[ "$lane" != cpu ]]; then
    exec 9>>"$LOCK"
    if [[ "$lane" == s ]]; then
      flock -n -s 9 2>/dev/null || { exec 9>&-; return 1; }
    else
      flock -n -x 9 2>/dev/null || { exec 9>&-; return 1; }
    fi
  fi
  if ! claim "$d"; then exec 9>&- 2>/dev/null; return 1; fi
  ( exec_job "$d" ) 200>&- &          # inherits fd 9: the lock lives as long as this child, and no longer
  pid=$!
  printf '%s\n' "$pid" >"$d/pid"
  logw "start $(basename "$d") lane=$lane pid=$pid"
  exec 9>&-
  return 0
}
reap() {
  local d st rc pid
  while IFS= read -r d; do
    st="$(cat "$d/state" 2>/dev/null)"; [[ "$st" == running ]] || continue
    pid="$(cat "$d/pid" 2>/dev/null || true)"
    if [[ -f "$d/_exit" ]]; then
      rc="$(cat "$d/_exit" 2>/dev/null)"; [[ "$rc" =~ ^[0-9]+$ ]] || rc=1
      [[ -n "$pid" ]] && wait "$pid" 2>/dev/null
      finalize "$d" "$rc"; continue
    fi
    # no _exit: killed from outside (cancel --force) or died a hard death. The job's process group is gone, so the
    # queue must not stop here. `wait` still has the recorded status (SIGTERM -> 143).
    if [[ -n "$pid" ]] && ! kill -0 -- "-$pid" 2>/dev/null; then
      if wait "$pid" 2>/dev/null; then rc=0; else rc=$?; fi
      [[ "$rc" =~ ^[0-9]+$ ]] || rc=143
      echo "===== $(basename "$d") end $(date -u +%FT%TZ) rc=$rc (no exit record: killed?)" >>"$d/log"
      finalize "$d" "$rc"
    fi
  done < <(job_dirs)
}
recover() {  # a previous worker may have died with jobs in flight
  local d st pid
  while IFS= read -r d; do
    st="$(cat "$d/state" 2>/dev/null)"; [[ "$st" == running ]] || continue
    if [[ -f "$d/_exit" ]]; then finalize "$d" "$(cat "$d/_exit")"; continue; fi
    pid="$(cat "$d/pid" 2>/dev/null || true)"
    if [[ -n "$pid" ]] && kill -0 -- "-$pid" 2>/dev/null; then
      logw "job $(basename "$d") still runs as pid $pid (orphan of an earlier worker): it keeps the run lock"
    else
      echo "[job] the worker restarted while this job was in flight and its process is gone (rc 96)" >>"$d/log"
      finalize "$d" 96
    fi
  done < <(job_dirs)
}
recover
while :; do
  reap
  scan
  while (( N_CPU < 3 )) && [[ -n "$Q_CPU" ]]; do
    start_job "$Q_CPU" || break
    scan
  done
  while [[ -n "$Q_GPU" ]]; do
    if (( N_GPU == 0 )); then start_job "$Q_GPU" || break; scan; continue; fi
    # one shared job running and the next one is shared too: start them as a pair, then stop
    if (( N_GPU == 1 && N_SH == 1 )) && [[ "$(cat "$Q_GPU/lane" 2>/dev/null)" == s ]]; then
      start_job "$Q_GPU" || break
      scan
    fi
    break
  done
  if (( N_GPU + N_CPU > 0 )); then sleep 0.5; else sleep 1; fi
done
