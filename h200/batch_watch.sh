#!/usr/bin/env bash
# Watch one released box batch to the end, then park the box. Batch mode (Yannic 2026-10-29): run only what was
# approved, stop the VM right after it, never wait for the idle shutdown.
#   bash h200/batch_watch.sh RESULTS_RELDIR[,RELDIR2,...] JOB_ID [JOB_ID ...] [-- JOB_ID ...]
#   (a comma-separated list fetches several result dirs; job logs + LOGS_MISSING go into the FIRST one)
# e.g. bash h200/batch_watch.sh h200/results/feed_probe_2026-10-29 0636 0637 0638
#      bash h200/batch_watch.sh h200/results/moe_round2 0640 0641 0642 0643 -- 0644 0645
# "--" separates INDEPENDENT groups: fail-stop (cancel the rest) applies within a group only, so a failure in one
# chain never cancels another group (match the queue's '+' chains; Opus #1 2026-10-29).
# Order of work (the 2026-10-29 feed-probe lessons, KB infra.md; edge cases from KernelLab 29zk):
#  1. Wait for the jobs in order. Only a job's real end state (done / failed / cancelled, read back from `jobs`)
#     counts. A `wait` exit of 124 (its own timeout) or 255 (ssh) while the job is still queued / running is NOT a
#     failure: keep waiting through ssh blips; after 2 wait timeouts (2 h) cancel the job (--force) and wait for it.
#     On the first real failure, cancel every later job that is still queued (+-chained jobs are cancelled by the
#     worker anyway) and let a job that already started finish.
#  2. Fetch RESULTS_RELDIR and every job's full log (RESULTS_RELDIR/joblog_<id>.txt) BEFORE the stop. Logs must be
#     non-empty: up to 3 tries. If they still are not complete, the VM is stopped anyway (cost first), but loudly:
#     RESULTS_RELDIR/LOGS_MISSING and a vmctl.log line name the job ids, so the next `up` fetches them first.
#  3. Re-arm h200/HOLD_START, log it, stop the VM.
# Exit 0 only if every job ended with rc 0 and every log came back. Never starts the VM.
# EDIT ONLY BY WRITING A NEW FILE AND mv-ING IT.
set -uo pipefail
cd "$(dirname "$0")/.."
[[ $# -ge 2 ]] || { echo "usage: $0 RESULTS_RELDIR JOB_ID [JOB_ID ...] [-- JOB_ID ...]"; exit 2; }
RL=$1; shift; ARGS=("$@"); H=okc-h200p
IFS=, read -r -a RDIRS <<<"$RL"; R=${RDIRS[0]}   # R = the first dir: job logs + LOGS_MISSING
IDS=(); for a in "${ARGS[@]}"; do [[ "$a" == -- ]] || IDS+=("$a"); done   # every job id, for the fetch
(( ${#IDS[@]} )) || { echo "usage: no job ids"; exit 2; }
now() { date -u +%Y-%m-%dT%H:%M:%S+00:00; }
job_state() {  # $1 id or unique prefix -> queued / running / done / failed / cancelled, or "" when the box can't be asked
  timeout 120 bash h200/remote_dev.sh jobs --host "$H" --all 2>/dev/null | awk -v id="$1" 'index($1, id) == 1 {print $2; exit}'
}
JRC=0
wait_job() {  # $1 id -> JRC = the job's own exit code (130 when cancelled, 1 when its state can't be learned)
  local id=$1 rc st tmo=0 blip=0
  while :; do
    bash h200/remote_dev.sh wait "$id" --host "$H" --timeout 3600 >/dev/null 2>&1; rc=$?
    st=$(job_state "$id")
    case "$st" in
      done) JRC=0; return ;;
      cancelled) JRC=130; return ;;
      failed) [[ $rc == 0 || $rc == 255 ]] && JRC=1 || JRC=$rc; return ;;
      queued|running)
        if [[ $rc == 124 ]]; then
          tmo=$((tmo + 1))
          if (( tmo >= 2 )); then
            echo "$(now) job $id still $st after 2 wait timeouts: cancel --force"
            bash h200/remote_dev.sh cancel "$id" --host "$H" --force >/dev/null 2>&1
            bash h200/remote_dev.sh wait "$id" --host "$H" --timeout 600 >/dev/null 2>&1
            JRC=124; return
          fi
        else
          sleep 30   # ssh blip (255) or an early return: ask again
        fi ;;
      *) blip=$((blip + 1)); echo "$(now) job $id: box not answering (wait rc=$rc), try $blip"
         (( blip >= 20 )) && { JRC=1; return; }
         sleep 30 ;;
    esac
  done
}
for d in "${RDIRS[@]}"; do mkdir -p "$d"; done
fail=0; failed_at=""
run_group() {  # fail-stop within one group of job ids
  local G=("$@") i id rc later
  for i in "${!G[@]}"; do
    id=${G[$i]}
    wait_job "$id"; rc=$JRC
    echo "$(now) job $id rc=$rc"
    if [[ $rc != 0 ]]; then
      fail=1; failed_at="$failed_at${failed_at:+,}$id"
      for later in "${G[@]:$((i + 1))}"; do
        bash h200/remote_dev.sh cancel "$later" --host "$H" >/dev/null 2>&1 && echo "$(now) cancelled $later (if still queued)"
      done
      for later in "${G[@]:$((i + 1))}"; do   # a job that had already started runs to its end
        wait_job "$later"; echo "$(now) job $later ended rc=$JRC"
      done
      return
    fi
  done
}
grp=()
for a in "${ARGS[@]}" --; do   # the trailing -- flushes the last group
  if [[ "$a" == -- ]]; then (( ${#grp[@]} )) && run_group "${grp[@]}"; grp=(); else grp+=("$a"); fi
done
logs_ok=1; missing=()
for try in 1 2 3; do
  rs=0
  for d in "${RDIRS[@]}"; do
    # a dir no job wrote on the box (e.g. a local-only log dir) is skipped, not an rsync error (2026-10-29 false LOGS_MISSING)
    timeout 60 ssh -o BatchMode=yes "$H" "test -d /home/okc/MuseSparkKernelChallenge/$d" 2>/dev/null; td=$?
    if [[ $td == 1 ]]; then [[ $try == 1 ]] && echo "$(now) skip $d (not on the box)"; continue; fi   # absent: skip
    [[ $td == 0 ]] || { rs=$td; continue; }                                                           # ssh failed: a fetch error
    timeout 600 rsync -a "$H:/home/okc/MuseSparkKernelChallenge/$d/" "$d/" >/dev/null 2>&1 || rs=$?
  done
  logs_ok=1; missing=()
  for id in "${IDS[@]}"; do
    # 29zl: fetch into a .tmp and keep it only if non-empty, so a retry's ssh blip never overwrites a good log
    timeout 120 bash h200/remote_dev.sh log "$id" --host "$H" --tail 0 >"$R/joblog_$id.txt.tmp" 2>/dev/null
    if [[ -s "$R/joblog_$id.txt.tmp" ]]; then mv -f "$R/joblog_$id.txt.tmp" "$R/joblog_$id.txt"; else rm -f "$R/joblog_$id.txt.tmp"; fi
    [[ -s "$R/joblog_$id.txt" ]] || { logs_ok=0; missing+=("$id"); }
  done
  echo "$(now) fetch try $try: rsync rc=$rs, logs $([[ $logs_ok == 1 ]] && echo complete || echo "MISSING ${missing[*]}")"
  [[ $rs == 0 && $logs_ok == 1 ]] && break
  [[ $rs != 0 ]] && logs_ok=0
  sleep 15
done
if [[ $logs_ok != 1 ]]; then
  printf '%s results / logs NOT fetched before the stop: rsync rc=%s, missing logs: %s. Fetch them first at the next up:\n  rsync -a %s:/home/okc/MuseSparkKernelChallenge/%s/ %s/; bash h200/remote_dev.sh log %s ID --tail 0\n' \
    "$(now)" "$rs" "${missing[*]:-none}" "$H" "$R" "$R" "$H" >"$R/LOGS_MISSING"
  echo "$(now) batch_watch: LOGS_MISSING for jobs ${missing[*]:-?} (rsync rc=$rs); fetch $R and the logs first at the next up" >>h200/results/vmctl.log
fi
touch h200/HOLD_START
echo "$(now) batch_watch: batch ${IDS[*]} done (fail=$fail${failed_at:+ at $failed_at}, logs_ok=$logs_ok); HOLD_START re-armed, VM stop requested" >>h200/results/vmctl.log
bash h200/vmctl.sh stop; echo "$(now) vmctl stop rc=$?"
# the keeper counts NEXTWIN lines logged after its last RUNNING sample as pending; after a finished batch those are
# stale and would make it restart the VM once HOLD_START is lifted (16:35Z 2026-10-29), so reset its count now
echo "0 $(date -u +%s)" > h200/results/.last_queue
[[ $fail == 0 && $logs_ok == 1 ]]
