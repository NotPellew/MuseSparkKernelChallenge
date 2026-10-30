#!/usr/bin/env bash
# Release ONE approved box batch from a spec file. It is the reusable form of h200/release_long_2026-10-29.sh, with
# the same steps and lessons. Batch mode (Yannic 2026-10-29): only what was approved runs, then the VM stops at once.
#   bash h200/release_batch.sh h200/batches/<name>.spec           # release (needs Yannic's GO + KernelLab's review)
#   bash h200/release_batch.sh h200/batches/<name>.spec --check   # validate only: no VM start, no queue edit
# The spec is bash, sourced:
#   NAME=combined_2026-10-30                      # log dir h200/results/$NAME (watch.log, job logs, LOGS_MISSING)
#   GRP=( "lab-a +lab-b" "lab-c" )                # independent groups; within a group fail-stop applies, and a label
#                                                 # written with "+" in queue.txt also runs only after the line above it ends rc 0
#   RDIRS=( h200/results/x h200/results/y )       # result dirs to fetch; h200/results/$NAME is added first
#   WARM=( "problems/p/warm.py all" )             # optional: dev/tools/localwarm.sh pushes before the unhold; leading
#                                                 # VAR=VAL tokens go to its env, e.g. "LOCALWARM_CACHE=$HOME/x warm.py c.py all"
#   CLOCK_GROUPS=( 1 )                            # optional: 0-based GRP indices that need a clock gate PASS
#                                                 # (ncu / absolute-us groups; KernelLab zw b: gate the job, never `up`)
# Steps:
#  0. validate: every label is #HOLD exactly once in h200/next_window/queue.txt, and no other line is pending.
#     Nothing starts on a typo (the one-off checked only after the VM start).
#  1. print the capacity, lift HOLD_START, start via devbox_ensure (one attempt; it logs the clock gate).
#  2. WARM pushes, then unhold ONLY the spec's labels, then flush.
#  3. map each label to its job id via the NEWEST #QUEUED line (a label can recur, 2026-10-29).
#  4. start batch_watch DETACHED (a T3 restart must not kill it). It waits, fetches every dir and the logs, re-arms
#     HOLD_START and stops the VM.
#  0b. (T3 2026-10-31) the labels sit in queue.txt in GRP order and every '+' matches (the flush chains in file order).
# EDIT ONLY BY WRITING A NEW FILE AND mv-ING IT.
set -uo pipefail
cd "$(dirname "$0")/.."
SPEC=${1:-}; MODE=${2:-release}
[[ -f "$SPEC" ]] || { echo "usage: $0 SPEC_FILE [--check]"; exit 2; }
[[ "$MODE" == release || "$MODE" == --check ]] || { echo "unknown mode $MODE"; exit 2; }
NAME=""; GRP=(); RDIRS=(); WARM=(); CLOCK_GROUPS=()
# shellcheck disable=SC1090
source "$SPEC"
[[ "$NAME" =~ ^[A-Za-z0-9._-]+$ ]] || { echo "spec: NAME '$NAME' must be a plain dir name"; exit 2; }
(( ${#GRP[@]} )) || { echo "spec: GRP is empty"; exit 2; }
Q=h200/next_window/queue.txt
now() { date -u +%Y-%m-%dT%H:%M:%S+00:00; }

# --- 0. validate (no side effects) -----------------------------------------------------------------------------------
bad=0; LABELS=()
for g in "${GRP[@]}"; do for l in $g; do
  l=${l#+}
  [[ "$l" =~ ^[A-Za-z0-9._-]+$ ]] || { echo "label '$l': only [A-Za-z0-9._-]"; bad=1; continue; }
  LABELS+=("$l")
  n=$(grep -c -E "^#HOLD [+]?${l//./\\.}\|" "$Q")
  [[ $n == 1 ]] || { echo "label $l is #HOLD $n times in $Q (needs exactly 1)"; bad=1; }
done; done
dups=$(printf '%s\n' "${LABELS[@]}" | sort | uniq -d)
[[ -z "$dups" ]] || { echo "labels listed twice in the spec: $dups"; bad=1; }
# File order + '+' chains (T3 2026-10-31): next_window_flush.sh enqueues the pending lines in FILE order and a '+' line
# waits for the job enqueued just before it. So the labels must sit in queue.txt in GRP order (dev/tools/queue_block.py),
# a '+' in the spec must be a '+' line in queue.txt and vice versa, and a group's first label must not be '+'.
lastln=0; lastlab=""
for g in "${GRP[@]}"; do first=1; for w in $g; do
  l=${w#+}; ln=$(grep -n -E "^#HOLD [+]?${l//./\\.}\|" "$Q" | head -1 | cut -d: -f1)
  if [[ -z "$ln" ]]; then first=0; continue; fi
  if (( ln <= lastln )); then echo "label $l (queue line $ln) is not below $lastlab (line $lastln): queue.txt order != GRP order"; bad=1; fi
  lastln=$ln; lastlab=$l
  qp=0; if sed -n "${ln}p" "$Q" | grep -q -E "^#HOLD [+]"; then qp=1; fi
  sp=0; if [[ "$w" == +* ]]; then sp=1; fi
  if (( qp != sp )); then echo "label $l: '+' in the spec=$sp but in queue.txt line $ln=$qp (they must match)"; bad=1; fi
  if (( first && sp )); then echo "label $l: a group's first label cannot be '+' (it would wait on the previous group's job)"; bad=1; fi
  first=0
done; done
pend=$(grep -c -v -E '^\s*(#|$)' "$Q")
[[ $pend == 0 ]] || { echo "$pend line(s) already pending (not #HOLD / #QUEUED) in $Q: they would run too. Hold or remove them first."; grep -n -v -E '^\s*(#|$)' "$Q" | cut -c1-120; bad=1; }
for d in "${RDIRS[@]}"; do [[ "$d" == h200/results/* ]] || { echo "RDIR $d is not under h200/results/"; bad=1; }; done
for w in "${WARM[@]}"; do read -ra wp <<<"$w"; i=0; while [[ "${wp[$i]:-}" =~ ^[A-Z_][A-Z0-9_]*= ]]; do i=$((i+1)); done
  [[ -f "${wp[$i]:-}" ]] || { echo "WARM file ${wp[$i]:-<none>} missing (entry: $w)"; bad=1; }; done
for c in "${CLOCK_GROUPS[@]}"; do [[ "$c" =~ ^[0-9]+$ ]] && (( c < ${#GRP[@]} )) || { echo "CLOCK_GROUPS entry '$c' is not a GRP index"; bad=1; }; done
[[ -e h200/HOLD_START ]] || echo "note: HOLD_START is not armed right now (the keeper may already start the VM)"
if (( bad )); then echo "VALIDATION FAILED: nothing started, nothing changed"; exit 1; fi
echo "spec OK: ${#LABELS[@]} jobs in ${#GRP[@]} group(s): ${GRP[*]}"
echo "  results: h200/results/$NAME ${RDIRS[*]}"
(( ${#WARM[@]} )) && echo "  warm: ${WARM[*]}"
(( ${#CLOCK_GROUPS[@]} )) && echo "  need a clock gate PASS: group(s) ${CLOCK_GROUPS[*]}"
[[ "$MODE" == --check ]] && { echo "--check: stop here"; exit 0; }

# --- 1. start --------------------------------------------------------------------------------------------------------
mkdir -p "h200/results/$NAME"
echo "$(now) capacity: $(timeout 60 python3 h200/capacity_ok.py 2>&1 | tail -1)"
# WANT_BOX first: the keeper re-arms HOLD_START when it sees a stopped VM + empty queue + no fresh WANT_BOX, and it did so in
# the same second as a release on 2026-10-30 09:58:24Z (start failed rc 7). Removed right after the start attempt, so the
# keeper can't restart the VM after batch_watch stops it.
touch h200/WANT_BOX
rm -f h200/HOLD_START
echo "$(now) orchestrator: HOLD_START removed for batch $NAME ONLY (spec $SPEC)" >> h200/results/vmctl.log
timeout 900 bash h200/devbox_ensure.sh 2>&1 | tail -4; rc=${PIPESTATUS[0]}
rm -f h200/WANT_BOX
if [[ $rc != 0 ]]; then
  touch h200/HOLD_START
  echo "$(now) start failed (devbox_ensure rc=$rc): HOLD_START re-armed, nothing released" | tee -a h200/results/vmctl.log
  # a VM that came up but failed later (ssh / container) still bills: stop it unless it never left STOPPED
  [[ "$(bash h200/vmctl.sh status 2>/dev/null | awk '{print $2}')" == STOPPED ]] || bash h200/vmctl.sh stop
  exit 1
fi

# the clock gate verdict of this window labels every result of the batch (h200/results/$NAME/clock_gate.txt)
gl=$(timeout 120 bash h200/remote_dev.sh status okc-h200p 2>/dev/null | grep '^clock gate:')
echo "$(now) ${gl:-clock gate: no line in status}" | tee "h200/results/$NAME/clock_gate.txt"
gv=$(awk '{print $4}' <<<"$gl")
if [[ "$gv" != PASS ]] && (( ${#CLOCK_GROUPS[@]} )); then
  KEEP=(); LABELS=()
  for i in "${!GRP[@]}"; do
    if printf '%s\n' "${CLOCK_GROUPS[@]}" | grep -qx "$i"; then
      echo "$(now) group $i (${GRP[$i]}) stays #HOLD: clock gate ${gv:-unknown}, not PASS" | tee -a h200/results/vmctl.log
    else KEEP+=("${GRP[$i]}"); for l in ${GRP[$i]}; do LABELS+=("${l#+}"); done; fi
  done
  GRP=("${KEEP[@]}")
  if (( ${#GRP[@]} == 0 )); then
    touch h200/HOLD_START
    echo "$(now) batch $NAME: nothing left to run without a clock PASS; HOLD_START re-armed, VM stop" | tee -a h200/results/vmctl.log
    bash h200/vmctl.sh stop; exit 1
  fi
fi

# --- 2. warm, unhold, flush ------------------------------------------------------------------------------------------
for w in "${WARM[@]}"; do
  read -ra wp <<<"$w"; we=(); while [[ "${wp[0]:-}" =~ ^[A-Z_][A-Z0-9_]*= ]]; do we+=("${wp[0]}"); wp=("${wp[@]:1}"); done
  timeout 900 env LOCALWARM_NOPUSH=0 "${we[@]}" bash dev/tools/localwarm.sh "${wp[@]}" 2>&1 | tail -1
done
for l in "${LABELS[@]}"; do
  n=$(grep -c -E "^#HOLD [+]?${l//./\\.}\|" "$Q")   # re-check: an agent may have edited the queue meanwhile
  [[ $n == 1 ]] || { echo "label $l is now #HOLD $n times: abort"; touch h200/HOLD_START; bash h200/vmctl.sh stop; exit 1; }
  sed -i -E "s/^#HOLD ([+]?${l//./\\.}\|)/\1/" "$Q"
done
echo "$(now) pending after unhold: $(grep -c -v -E '^\s*(#|$)' "$Q") (expected ${#LABELS[@]})"
bash h200/next_window_flush.sh

# --- 3. labels -> job ids --------------------------------------------------------------------------------------------
ARGS=(); first=1
for g in "${GRP[@]}"; do
  (( first )) || ARGS+=(--); first=0
  for l in $g; do
    l=${l#+}
    id=$(awk -v L="$l" '$1 == "#QUEUED" { lab = $4; sub(/^[+]/, "", lab); sub(/\|.*/, "", lab); if (lab == L) id = $2 } END { print id }' "$Q")
    [[ -n "$id" ]] || { echo "no #QUEUED id for $l: NOT watching. Jobs may be queued: check 'remote_dev.sh jobs' and stop the VM yourself"; exit 1; }
    ARGS+=("$id")
  done
done
echo "$(now) watch: ${ARGS[*]}"

# --- 4. detached watcher ---------------------------------------------------------------------------------------------
RL="h200/results/$NAME"; for d in "${RDIRS[@]}"; do RL+=",$d"; done
setsid nohup bash h200/batch_watch.sh "$RL" "${ARGS[@]}" > "h200/results/$NAME/watch.log" 2>&1 < /dev/null &
echo "$(now) watcher detached (pid $!), log h200/results/$NAME/watch.log"
