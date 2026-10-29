#!/usr/bin/env bash
# Watch one released box batch to the end, then park the box. Batch mode (Yannic 2026-10-29): run only what was
# approved, stop the VM right after it, never wait for the idle shutdown.
#   bash h200/batch_watch.sh RESULTS_RELDIR JOB_ID [JOB_ID ...]
# e.g. bash h200/batch_watch.sh h200/results/feed_probe_2026-10-29 0636 0637 0638
# Order of work (the 2026-10-29 feed-probe lessons, KB infra.md):
#  1. Wait for the jobs in order. On the first non-zero rc, cancel every later job that is still queued (+-chained
#     jobs are cancelled by the worker anyway) and let a job that already started finish.
#  2. Fetch RESULTS_RELDIR and every job's full log (RESULTS_RELDIR/joblog_<id>.txt) BEFORE the stop. Logs must be
#     non-empty: up to 3 tries.
#  3. Re-arm h200/HOLD_START, log it, stop the VM.
# Exit 0 only if every job ended with rc 0 and every log came back. Never starts the VM.
# EDIT ONLY BY WRITING A NEW FILE AND mv-ING IT.
set -uo pipefail
cd "$(dirname "$0")/.."
[[ $# -ge 2 ]] || { echo "usage: $0 RESULTS_RELDIR JOB_ID [JOB_ID ...]"; exit 2; }
R=$1; shift; IDS=("$@"); H=okc-h200p
now() { date -u +%Y-%m-%dT%H:%M:%S+00:00; }
mkdir -p "$R"
fail=0; failed_at=""
for i in "${!IDS[@]}"; do
  id=${IDS[$i]}
  bash h200/remote_dev.sh wait "$H" "$id" --timeout 7200 >/dev/null 2>&1; rc=$?
  echo "$(now) job $id rc=$rc"
  if [[ $rc != 0 ]]; then
    fail=1; failed_at=$id
    for later in "${IDS[@]:$((i + 1))}"; do
      bash h200/remote_dev.sh cancel "$H" "$later" >/dev/null 2>&1 && echo "$(now) cancelled $later (if still queued)"
    done
    for later in "${IDS[@]:$((i + 1))}"; do   # a job that had already started runs to its end
      bash h200/remote_dev.sh wait "$H" "$later" --timeout 3600 >/dev/null 2>&1; echo "$(now) job $later ended rc=$?"
    done
    break
  fi
done
logs_ok=1
for try in 1 2 3; do
  timeout 600 rsync -a "$H:/home/okc/MuseSparkKernelChallenge/$R/" "$R/" >/dev/null 2>&1; rs=$?
  logs_ok=1
  for id in "${IDS[@]}"; do
    timeout 120 bash h200/remote_dev.sh log "$H" "$id" --tail 0 >"$R/joblog_$id.txt" 2>/dev/null
    [[ -s "$R/joblog_$id.txt" ]] || logs_ok=0
  done
  echo "$(now) fetch try $try: rsync rc=$rs, logs $([[ $logs_ok == 1 ]] && echo complete || echo INCOMPLETE)"
  [[ $rs == 0 && $logs_ok == 1 ]] && break
  sleep 15
done
touch h200/HOLD_START
echo "$(now) batch_watch: batch ${IDS[*]} done (fail=$fail${failed_at:+ at $failed_at}, logs_ok=$logs_ok); HOLD_START re-armed, VM stop requested" >>h200/results/vmctl.log
bash h200/vmctl.sh stop; echo "$(now) vmctl stop rc=$?"
[[ $fail == 0 && $logs_ok == 1 ]]
