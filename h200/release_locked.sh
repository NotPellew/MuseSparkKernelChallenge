#!/usr/bin/env bash
# Release the HOST-LOCKED part of a window (power-study window C). release_batch.sh cannot do it: its start path runs `up`, which
# re-applies `-lgc 1980,1980`, so a 1400 MHz lock cannot be held through it (c_falsifier.md 2.2). This script never starts the VM and never
# calls `up`; it runs AFTER release_batch.sh on the VM that script started, as ONE command line:
#   bash h200/release_batch.sh SPEC && bash h200/release_locked.sh SPEC          # needs Yannic's GO + KernelLab's review
#   bash h200/release_locked.sh SPEC --check                                      # validate only: no ssh, no queue edit, no clock change
# The spec is the release_batch spec (NAME, GRP, RDIRS, ...) plus these variables (release_batch.sh ignores them):
#   LOCK_SM=1400 LOCK_SM_FALLBACK=1300 LOCK_MEM=3201      the lock, the step-down, the memory lock
#   LOCK_PROBE=kimi-pc1400-probe                          the D2 probe label (queue.txt #HOLD)
#   LOCK_PROBE_VERDICT=h200/results/power_cap_1400/probe/verdict.json   (repo-relative, on the VM; written by pc_probe.sh / lockvalid.py)
#   LOCK_GRP=( "labels..." ... )                          runs at LOCK_SM when the probe is VALID (groups: fail-stop within, '+' chains)
#   LOCK_GRP_FALLBACK=( ... )                             runs at LOCK_SM_FALLBACK when the probe is INVALID ("same-clock at 1300")
#   LOCK_REQUIRE=( wc-preflight )                         normal-part labels that must end rc 0, else the lock is never taken
#   LOCK_RDIRS=( h200/results/power_cap_1400 ... )        result dirs of the locked part (fetched by the final watcher)
#   AFTER_GRP=( ... )                                     optional later work, released only after the restore readback is clean
# Sequence (power_merge.md 5.1 step 4-5, D2):
#   0  validate, VM RUNNING, kill release_batch's watcher (it would STOP the VM when the normal groups end) -> this script owns the stop
#   1  wait for the normal groups (all GRP jobs); LOCK_REQUIRE jobs must be rc 0
#   2  host: flock -x run.lock; sudo nvidia-smi -lgc SM,SM -lmc MEM,MEM; clock_gate.sh --sm SM --mem MEM --tol 0 --samples 20 (LOADED, exact)
#   3  D2 probe (unhold ONLY the probe label, flush, wait), verdict.json: VALID -> run at LOCK_SM; INVALID -> -lgc LOCK_SM_FALLBACK, re-gate,
#      everything labelled "same-clock at <fallback>"
#   4  unhold ONLY that set's labels, flush, wait (fail-stop within a group)
#   5  restore -lgc 1980,1980 -lmc 3201,3201, read back UNDER LOAD (clock_gate with the `up` target; the box's flat 1830 is the expected,
#      MEASURED steady state, 2026-10-29 KB), then AFTER_GRP if the readback is clean
#   6  detached final batch_watch.sh with EVERY job id and dir: it fetches and STOPS the VM (the only stop; start by hand if this script dies)
# Safety: a TERM / INT / EXIT trap (finalize) cancels queued locked jobs, re-holds labels that were unheld but never enqueued, restores the
# clocks (waits up to 90 s for the run lock so a running job can end, then forces and says so) and starts the final watcher.
# Never calls `up`. --check greps this file to prove it. Long commands run in the background + wait so a TERM interrupts them (c7.sh rev 2).
# Test hooks (env): RL_Q RL_SSH RL_HOST RL_RDEV RL_FLUSH RL_VMCTL RL_WATCH RL_RESULTS RL_POLL_S RL_MAX_NORMAL_S RL_NO_PGREP (test_release_locked.sh).
# Written 2026-10-31 by the window-C builder (Sonnet 5.5). UNTESTED ON THE BOX. EDIT ONLY BY WRITING A NEW FILE AND mv-ING IT.
set -uo pipefail
cd "$(dirname "$0")/.."
SPEC=${1:-}; MODE=${2:-release}
[[ -f "$SPEC" ]] || { echo "usage: $0 SPEC_FILE [--check]"; exit 2; }
[[ "$MODE" == release || "$MODE" == --check ]] || { echo "unknown mode $MODE"; exit 2; }
NAME=""; GRP=(); RDIRS=(); LOCK_SM=1400; LOCK_SM_FALLBACK=1300; LOCK_MEM=3201; LOCK_PROBE=""; LOCK_PROBE_VERDICT=""
LOCK_GRP=(); LOCK_GRP_FALLBACK=(); LOCK_REQUIRE=(); LOCK_RDIRS=(); AFTER_GRP=()
# shellcheck disable=SC1090
source "$SPEC"
Q=${RL_Q:-h200/next_window/queue.txt}; H=${RL_HOST:-okc-h200p}; SSH=${RL_SSH:-ssh -o BatchMode=yes -o ConnectTimeout=20}
RDEV=${RL_RDEV:-h200/remote_dev.sh}; FLUSH=${RL_FLUSH:-h200/next_window_flush.sh}; VMCTL=${RL_VMCTL:-h200/vmctl.sh}
WATCH=${RL_WATCH:-h200/batch_watch.sh}; RESBASE=${RL_RESULTS:-h200/results}; POLL=${RL_POLL_S:-30}
MAXN=${RL_MAX_NORMAL_S:-14400}   # how long to wait for the normal groups (4 h)
now() { date -u +%Y-%m-%dT%H:%M:%S+00:00; }
[[ "$NAME" =~ ^[A-Za-z0-9._-]+$ ]] || { echo "spec: NAME '$NAME' must be a plain dir name"; exit 2; }
RL_DIR="$RESBASE/$NAME"; LOG="$RL_DIR/locked.log"

# --- validation (no side effects) ------------------------------------------------------------------------------------------
bad=0
cnt_hold() { grep -c -E "^#HOLD [+]?${1//./\\.}\|" "$Q"; }
cnt_queued() { grep -c -E "^#QUEUED [0-9]+-[^ ]+ [^ ]+ [+]?${1//./\\.}\|" "$Q"; }
line_of() { grep -n -E "^#HOLD [+]?${1//./\\.}\||^#QUEUED [0-9]+-[^ ]+ [^ ]+ [+]?${1//./\\.}\|" "$Q" | tail -1 | cut -d: -f1; }
labels_of() { local g l; for g in "$@"; do for l in $g; do echo "${l#+}"; done; done; }
mapfile -t NORMAL < <(labels_of "${GRP[@]}")
mapfile -t LK1 < <(labels_of "${LOCK_GRP[@]}")
mapfile -t LK2 < <(labels_of "${LOCK_GRP_FALLBACK[@]}")
mapfile -t AFT < <(labels_of "${AFTER_GRP[@]}")
validate() {
  local l g w ln lastln=0 lastlab="" first qp sp sq h q
  [[ -n "$LOCK_PROBE" ]] || { echo "spec: LOCK_PROBE is empty"; bad=1; }
  [[ -n "$LOCK_PROBE_VERDICT" && "$LOCK_PROBE_VERDICT" == h200/results/* ]] || { echo "spec: LOCK_PROBE_VERDICT must be a repo-relative h200/results/ path"; bad=1; }
  (( ${#LOCK_GRP[@]} && ${#LOCK_GRP_FALLBACK[@]} )) || { echo "spec: LOCK_GRP and LOCK_GRP_FALLBACK must both list jobs"; bad=1; }
  for v in LOCK_SM LOCK_SM_FALLBACK LOCK_MEM; do [[ "${!v}" =~ ^[0-9]+$ ]] || { echo "spec: $v not a whole number"; bad=1; }; done
  [[ "$LOCK_SM_FALLBACK" =~ ^[0-9]+$ && "$LOCK_SM" =~ ^[0-9]+$ ]] && (( LOCK_SM_FALLBACK < LOCK_SM && LOCK_SM < 1830 )) || { echo "spec: need fallback < LOCK_SM < 1830"; bad=1; }
  for d in "${RDIRS[@]}" "${LOCK_RDIRS[@]}"; do [[ "$d" == h200/results/* ]] || { echo "dir $d is not under h200/results/"; bad=1; }; done
  # labels: normal ones are #HOLD (before release_batch) or #QUEUED (after it); every locked / after label is #HOLD exactly once
  for l in "${NORMAL[@]}"; do
    h=$(cnt_hold "$l"); q=$(cnt_queued "$l")
    [[ $h == 1 || ( $h == 0 && $q -ge 1 ) ]] || { echo "normal label $l: #HOLD $h / #QUEUED $q in $Q (need one #HOLD, or none + a #QUEUED)"; bad=1; }
    [[ "$MODE" == release && $h != 0 ]] && { echo "normal label $l is still #HOLD: run release_batch.sh first"; bad=1; }
  done
  for l in "$LOCK_PROBE" "${LK1[@]}" "${LK2[@]}" "${AFT[@]}"; do
    [[ -n "$l" ]] || continue
    [[ "$l" =~ ^[A-Za-z0-9._-]+$ ]] || { echo "label '$l': only [A-Za-z0-9._-]"; bad=1; continue; }
    h=$(cnt_hold "$l"); [[ $h == 1 ]] || { echo "label $l is #HOLD $h times in $Q (needs exactly 1)"; bad=1; }
  done
  local dups; dups=$(printf '%s\n' "${NORMAL[@]}" "$LOCK_PROBE" "${LK1[@]}" "${LK2[@]}" "${AFT[@]}" | grep -v '^$' | sort | uniq -d)
  [[ -z "$dups" ]] || { echo "labels listed twice: $dups"; bad=1; }
  for l in "${LOCK_REQUIRE[@]}"; do printf '%s\n' "${NORMAL[@]}" | grep -qx "$l" || { echo "LOCK_REQUIRE $l is not a normal (GRP) label"; bad=1; }; done
  # file order: [normal GRP among themselves] ; probe < LOCK_GRP < LOCK_GRP_FALLBACK < AFTER_GRP, '+' in the spec == '+' in the queue, a group's first label never '+'
  local seqname
  for seqname in NORMAL_ONE PROBE LOCK FALLBACK AFTER; do
    case $seqname in
      NORMAL_ONE) sq=("${GRP[@]}") ;;
      PROBE) sq=("$LOCK_PROBE") ;;
      LOCK) sq=("${LOCK_GRP[@]}") ;;
      FALLBACK) sq=("${LOCK_GRP_FALLBACK[@]}") ;;
      AFTER) sq=("${AFTER_GRP[@]}") ;;
    esac
    # 2026-10-31 (window-C builder): the normal (release_batch) labels are enqueued BEFORE any locked line is unheld, so their file position relative to the probe is
    # irrelevant; only the order among themselves (release_batch --check) and probe < LOCK_GRP < FALLBACK < AFTER matters. Optional normal groups appended to
    # queue.txt while window B runs sit below the locked lines (append-only), so the "normal < probe" rule is dropped: lastln restarts at the probe.
    [[ $seqname == PROBE ]] && { lastln=0; lastlab=""; }
    for g in "${sq[@]}"; do first=1; for w in $g; do
      l=${w#+}; ln=$(line_of "$l"); [[ -n "$ln" ]] || { first=0; continue; }
      if (( ln <= lastln )); then echo "label $l (queue line $ln) is not below $lastlab (line $lastln): queue.txt order != the release order"; bad=1; fi
      lastln=$ln; lastlab=$l
      qp=0; sed -n "${ln}p" "$Q" | grep -q -E "^#(HOLD|QUEUED [0-9]+-[^ ]+ [^ ]+) [+]" && qp=1
      sp=0; [[ "$w" == +* ]] && sp=1
      (( qp == sp )) || { echo "label $l: '+' in the spec=$sp but in queue.txt line $ln=$qp"; bad=1; }
      (( first && sp )) && { echo "label $l: a group's first label cannot be '+'"; bad=1; }
      first=0
    done; done
  done
  local pend; pend=$(grep -c -v -E '^\s*(#|$)' "$Q")
  [[ $pend == 0 ]] || { echo "$pend line(s) pending (not #HOLD / #QUEUED) in $Q: they would run too"; bad=1; }
  local f
  for f in h200/clock_gate.sh h200/next_window_flush.sh h200/batch_watch.sh h200/vmctl.sh h200/remote_dev.sh h200/spec/windowC/lockvalid.py; do
    [[ -f "$f" ]] || { echo "missing $f"; bad=1; }
  done
  # the two load-bearing promises of this file, checked on its own text (patterns built from pieces so this grep cannot match itself)
  local self="$0" pat_up pat_ens
  pat_up="remote_dev\\.sh[^#]*[[:space:]]u""p([[:space:]]|\$)"; pat_ens="devbox_""ensure"
  if grep -v -E '^[[:space:]]*#' "$self" | grep -v -E "pat_up=|pat_ens=" | grep -q -E "$pat_up|$pat_ens"; then echo "SELF-CHECK FAILED: $self calls up / devbox ensure (it would re-apply 1980 under the lock)"; bad=1; fi
  grep -q -E "^trap finalize EXIT" "$self" && grep -q -E "^trap .*finalize.* TERM INT|^trap '.*' TERM INT" "$self" || { echo "SELF-CHECK FAILED: EXIT / TERM / INT traps missing"; bad=1; }
  bash -n "$self" || { echo "SELF-CHECK FAILED: bash -n"; bad=1; }
  python3 -I -m py_compile h200/spec/windowC/lockvalid.py 2>/dev/null || { echo "lockvalid.py does not compile"; bad=1; }
  rm -rf h200/spec/windowC/__pycache__
}
validate
if (( bad )); then echo "VALIDATION FAILED: nothing touched"; exit 1; fi
echo "release_locked spec OK: normal ${#NORMAL[@]} job(s) [${NORMAL[*]}] (release_batch's), probe $LOCK_PROBE"
echo "  VALID probe   -> lock ${LOCK_SM} MHz: ${LOCK_GRP[*]}"
echo "  INVALID probe -> lock ${LOCK_SM_FALLBACK} MHz (labelled \"same-clock at ${LOCK_SM_FALLBACK}\"): ${LOCK_GRP_FALLBACK[*]}"
echo "  require rc 0: ${LOCK_REQUIRE[*]:-none}; after the restore: ${AFTER_GRP[*]:-none}"
echo "  results: $RL_DIR ${RDIRS[*]} ${LOCK_RDIRS[*]}"
echo "  self-check: no up / devbox-ensure call in this file; EXIT + TERM + INT traps present; bash -n OK; lockvalid.py compiles"
[[ "$MODE" == --check ]] && { echo "--check: stop here (no ssh, no queue edit, no clock change)"; exit 0; }

# --- release ---------------------------------------------------------------------------------------------------------------
mkdir -p "$RL_DIR"
say() { echo "$(now) $*" | tee -a "$LOG"; }
CHILD=""; CLOCK_TOUCHED=0; RESTORED=0; FINALIZED=0; ABORTED=""; UNHELD=(); LOCKED_IDS=(); NORMAL_ARGS=(); LOCKED_ARGS=(); JRC=0; RESTORE_OK=0; RESTORE_NOTE=""
bg() {  # bg CMD...: run in the background (own session, so finalize can kill its whole group) + wait: a trapped TERM interrupts at once
  setsid "$@" & CHILD=$!
  wait "$CHILD"; local rc=$?
  CHILD=""; return "$rc"
}
nap() { bg sleep "$1"; }
id_of() {  # newest #QUEUED line of a label -> job id
  awk -v L="$1" '$1 == "#QUEUED" { lab = $4; sub(/^[+]/, "", lab); sub(/\|.*/, "", lab); if (lab == L) id = $2 } END { print id }' "$Q"
}
job_state() {  # queued / running / done / failed / cancelled / "" (box not answering)
  timeout 120 bash "$RDEV" jobs --host "$H" --all 2>/dev/null | awk -v id="$1" 'index($1, id) == 1 {print $2; exit}'
}
wait_job() {  # wait_job ID LIMIT_S -> JRC 0 done, 1 failed, 130 cancelled, 124 over the limit, 2 box not answering
  local id=$1 limit=$2 t0=$SECONDS st blip=0
  while :; do
    st=$(job_state "$id")
    case "$st" in
      done) JRC=0; return ;;
      failed) JRC=1; return ;;
      cancelled) JRC=130; return ;;
      queued|running) blip=0 ;;
      *) blip=$((blip + 1)); say "job $id: box not answering ($blip)"; (( blip >= 20 )) && { JRC=2; return; } ;;
    esac
    (( SECONDS - t0 > limit )) && { JRC=124; return; }
    bg bash "$RDEV" wait "$id" --host "$H" --timeout 300 >/dev/null 2>&1
    nap "$POLL"
  done
}
hold_back() {  # a label that was unheld but is not #QUEUED must not stay pending (the watchdog flush would enqueue it)
  local l=$1
  grep -q -E "^[+]?${l//./\\.}\|" "$Q" && sed -i -E "s/^([+]?${l//./\\.}\|)/#HOLD \1/" "$Q"
}
unhold() {  # unhold ONLY the given labels (each exactly one #HOLD line), then flush until every label has an id
  local l n tries
  for l in "$@"; do
    n=$(cnt_hold "$l"); [[ $n == 1 ]] || { say "label $l is now #HOLD $n times: abort"; return 1; }
  done
  for l in "$@"; do
    sed -i -E "s/^#HOLD ([+]?${l//./\\.}\|)/\1/" "$Q"; UNHELD+=("$l")
  done
  say "pending after unhold: $(grep -c -v -E '^\s*(#|$)' "$Q") (expected $#)"
  for tries in 1 2 3; do
    bg bash "$FLUSH"
    local miss=0; for l in "$@"; do [[ -n "$(id_of "$l")" ]] && grep -q -E "^#QUEUED [0-9]+-[^ ]+ [^ ]+ [+]?${l//./\\.}\|" "$Q" || miss=1; done
    (( miss == 0 )) && return 0
    say "flush try $tries: not every label is #QUEUED yet"; nap "$POLL"
  done
  return 1
}
host_script() {  # host_script NAME BODY ARGS...: BODY (text) is run on the VM host under flock -x run.lock; output to $RL_DIR/NAME.txt; returns the remote rc
  local nm=$1 body=$2; shift 2
  printf '%s\n' "$body" > "$RL_DIR/.body.$nm"   # no pipeline here: bash defers a trapped TERM until a foreground pipeline ends
  bg bash -c 'cat "$1" | '"$SSH"' "$2" "cd ~/MuseSparkKernelChallenge && flock -x ~/okc_dev/run.lock bash -s -- $3" > "$4" 2>&1' _ "$RL_DIR/.body.$nm" "$H" "$*" "$RL_DIR/$nm.txt"
  local rc=$?; sed 's/^/    [host] /' "$RL_DIR/$nm.txt" | tail -25 | tee -a "$LOG" >/dev/null
  return $rc
}
LOCK_BODY='SM=$1; MEM=$2
cd "$HOME/MuseSparkKernelChallenge" || exit 9
sudo -n nvidia-smi -pm 1 </dev/null
sudo -n nvidia-smi -lgc "$SM,$SM" </dev/null || echo "lgc rc=$?"
sudo -n nvidia-smi -lmc "$MEM,$MEM" </dev/null || echo "lmc rc=$?"
bash h200/clock_gate.sh --state "$HOME/okc_dev" --container okc_dev --docker "sudo -n docker" --sm "$SM" --mem "$MEM" --tol 0 --samples 20 </dev/null
exit $?'
RESTORE_BODY='cd "$HOME/MuseSparkKernelChallenge" || exit 9
sudo -n nvidia-smi -lgc 1980,1980 </dev/null || echo "lgc rc=$?"
sudo -n nvidia-smi -lmc 3201,3201 </dev/null || echo "lmc rc=$?"
bash h200/clock_gate.sh --state "$HOME/okc_dev" --container okc_dev --docker "sudo -n docker" --sm 1980 --mem 3201 --tol 15 --samples 10 </dev/null
exit $?'
lock_to() {  # lock_to SM -> the loaded gate's rc (0 = exactly SM / MEM on every one of 20 loaded samples)
  local sm=$1; CLOCK_TOUCHED=1
  say "host lock: -lgc $sm,$sm -lmc $LOCK_MEM,$LOCK_MEM, then the loaded gate (--tol 0 --samples 20), under flock -x run.lock"
  host_script "gate_lock_$sm" "$LOCK_BODY" "$sm $LOCK_MEM"
}
restore_clocks() {  # restore + loaded readback; sets RESTORE_OK / RESTORE_NOTE
  [[ $RESTORED == 1 ]] && return 0
  local out="$RL_DIR/restore_readback.txt" rc line mn mx
  say "restore: -lgc 1980,1980 -lmc 3201,3201 and a loaded readback (clock_gate with the up target 1980 +-15; this box reads a flat 1830 loaded, so a FAIL verdict with a clean loaded line is the expected one)"
  host_script restore_readback "$RESTORE_BODY" ""; rc=$?
  line=$(grep -E 'loaded: [0-9]+ reads, sm [0-9]+-[0-9]+ MHz' "$out" | tail -1)
  RESTORE_OK=0
  if grep -q '^VERDICT: PASS' "$out" && [[ -z "$line" ]]; then RESTORE_OK=1; RESTORE_NOTE="gate PASS at idle on the 1980 target"
  elif [[ -n "$line" ]]; then
    mn=$(sed -E 's/.*sm ([0-9]+)-([0-9]+) MHz.*/\1/' <<<"$line"); mx=$(sed -E 's/.*sm ([0-9]+)-([0-9]+) MHz.*/\2/' <<<"$line")
    if (( mn >= 1800 && mx <= 1980 )) && ! grep -q 'reasons=' <<<"$line"; then RESTORE_OK=1; RESTORE_NOTE="loaded readback sm $mn-$mx MHz, no power / thermal bit (the box's known steady state is a flat 1830)"
    else RESTORE_NOTE="loaded readback NOT clean: $line"; fi
  else RESTORE_NOTE="no loaded readback line (gate rc $rc)"; fi
  RESTORED=1; say "restore: $RESTORE_NOTE (ok=$RESTORE_OK)"
  return 0
}
start_final_watcher() {
  [[ ${#NORMAL_ARGS[@]} -gt 0 || ${#LOCKED_ARGS[@]} -gt 0 ]] || { say "no job ids to watch: STOP THE VM BY HAND (bash h200/vmctl.sh stop; touch h200/HOLD_START)"; return 1; }
  local A=("${NORMAL_ARGS[@]}"); (( ${#NORMAL_ARGS[@]} && ${#LOCKED_ARGS[@]} )) && A+=(--); A+=("${LOCKED_ARGS[@]}")
  local RL="$RL_DIR" d seen=" $RL_DIR "
  for d in "${RDIRS[@]}" "${LOCK_RDIRS[@]}"; do [[ "$seen" == *" $d "* ]] || { RL+=",$d"; seen+="$d "; }; done
  say "final watcher: batch_watch.sh $RL ${A[*]}"
  setsid nohup bash "$WATCH" "$RL" "${A[@]}" > "$RL_DIR/watch_final.log" 2>&1 < /dev/null &
  local p=$!; sleep 2
  if kill -0 "$p" 2>/dev/null; then say "final watcher detached (pid $p), log $RL_DIR/watch_final.log"
  elif grep -q "vmctl stop rc" "$RL_DIR/watch_final.log" 2>/dev/null; then say "final watcher already finished (VM stop requested), log $RL_DIR/watch_final.log"
  else say "FINAL WATCHER NOT RUNNING (see $RL_DIR/watch_final.log): STOP THE VM BY HAND (bash h200/vmctl.sh stop; touch h200/HOLD_START)"; fi
}
finalize() {  # EXIT trap: idempotent
  trap - EXIT; trap '' TERM INT
  [[ $FINALIZED == 1 ]] && return; FINALIZED=1
  [[ -n "$CHILD" ]] && { kill -TERM -- "-$CHILD" 2>/dev/null; kill -TERM "$CHILD" 2>/dev/null; }
  say "finalize ${ABORTED:+(ABORT: $ABORTED)}: re-hold unqueued labels, cancel queued locked jobs, restore clocks, final watcher"
  local l id
  for l in "${UNHELD[@]}"; do grep -q -E "^#QUEUED [0-9]+-[^ ]+ [^ ]+ [+]?${l//./\\.}\|" "$Q" || hold_back "$l"; done
  if [[ -n "$ABORTED" ]]; then   # only on an abort: a clean run has nothing left to cancel
    for id in "${LOCKED_IDS[@]}"; do timeout 60 bash "$RDEV" cancel "$id" --host "$H" >/dev/null 2>&1 && say "cancel $id (a no-op if it already ended)"; done
  fi
  if [[ $CLOCK_TOUCHED == 1 && $RESTORED == 0 ]]; then
    local frc
    timeout 240 bash -c "printf '%s\n' '$RESTORE_BODY' | $SSH $H 'cd ~/MuseSparkKernelChallenge && flock -x -w 90 -E 75 ~/okc_dev/run.lock bash -s' > '$RL_DIR/restore_readback.txt' 2>&1"; frc=$?
    if [[ $frc == 75 || $frc == 124 || $frc == 255 ]]; then
      # the run lock was not free after 90 s (a locked job is still running) or ssh failed: force it, and say that job is INVALID
      timeout 120 bash -c "$SSH $H 'cd ~/MuseSparkKernelChallenge && sudo -n nvidia-smi -lgc 1980,1980 </dev/null; sudo -n nvidia-smi -lmc 3201,3201 </dev/null' > '$RL_DIR/restore_force.txt' 2>&1" \
        && say "FORCED restore from the trap (flock rc $frc): a job still running was measured across the change, its result is INVALID" \
        || say "RESTORE FAILED from the trap (flock rc $frc): run 'sudo -n nvidia-smi -lgc 1980,1980 ; sudo -n nvidia-smi -lmc 3201,3201' on the VM BY HAND"
    else say "restore from the trap done (gate rc $frc, readback in $RL_DIR/restore_readback.txt)"; fi
    RESTORED=1
  fi
  start_final_watcher
  say "release_locked end (rc ${RC:-?}${ABORTED:+, ABORTED: $ABORTED})"
}
RC=1
trap 'ABORTED="signal"; RC=143; exit 143' TERM INT
trap finalize EXIT
abort() { ABORTED="$*"; say "ABORT: $*"; RC=1; exit 1; }

say "release_locked $SPEC ($NAME): normal [${NORMAL[*]}] probe $LOCK_PROBE lock ${LOCK_SM}/${LOCK_SM_FALLBACK}"
[[ "$(bash "$VMCTL" status 2>/dev/null | awk '{print $2}')" == RUNNING ]] || abort "the VM is not RUNNING (release_batch's watcher may already have stopped it): start a new window"
for l in "${NORMAL[@]}"; do
  id=$(id_of "$l"); [[ -n "$id" ]] || abort "normal label $l has no #QUEUED id: run release_batch.sh first"
done
# group the normal ids exactly like release_batch (groups separated by --)
firstg=1; for g in "${GRP[@]}"; do (( firstg )) || NORMAL_ARGS+=(--); firstg=0; for w in $g; do NORMAL_ARGS+=("$(id_of "${w#+}")"); done; done

# 0. take over the stop: release_batch's detached watcher would stop the VM as soon as the normal groups end
if [[ -z "${RL_NO_PGREP:-}" ]]; then
  wp=$(pgrep -f "^bash h200/batch_watch\\.sh h200/results/${NAME}[, ]" | head -1)
  if [[ -n "$wp" ]]; then
    kill -TERM -- "-$wp" 2>/dev/null || kill -TERM "$wp" 2>/dev/null
    sleep 2; say "release_batch's watcher (pid $wp) stopped: the final watcher started by this script is the only VM stop"
  else say "WARN no release_batch watcher found (already ended or started differently): continuing; VM is RUNNING"; fi
fi

# 1. the normal groups
say "waiting for the normal groups: ${NORMAL_ARGS[*]}"
for id in "${NORMAL_ARGS[@]}"; do
  [[ "$id" == -- ]] && continue
  wait_job "$id" "$MAXN"; r=$JRC
  [[ $r == 124 || $r == 2 ]] && abort "normal job $id not finished (rc $r): the lock is not taken"
  say "normal job $id: $([[ $r == 0 ]] && echo done || echo "ended rc $r")"
  lab=$(awk -v I="$id" '$1 == "#QUEUED" && index($2, I) == 1 { l = $4; sub(/^[+]/, "", l); sub(/\|.*/, "", l); print l }' "$Q" | tail -1)
  if printf '%s\n' "${LOCK_REQUIRE[@]}" | grep -qx "$lab" && [[ $r != 0 ]]; then abort "required job $lab ($id) ended rc $r: the lock is not taken"; fi
done

# 2. the host lock + the loaded gate
lock_to "$LOCK_SM"; grc=$?
tail -3 "$RL_DIR/gate_lock_$LOCK_SM.txt" | sed 's/^/    /' | tee -a "$LOG" >/dev/null
[[ $grc == 0 ]] || abort "loaded gate at ${LOCK_SM} MHz failed (rc $grc): not exact on every sample"
ACTIVE=$LOCK_SM; SET=("${LOCK_GRP[@]}")

# 3. the D2 probe (pre-registered, power_merge D2): VALID -> stay at LOCK_SM, INVALID -> step down and re-gate
unhold "$LOCK_PROBE" || abort "could not enqueue the probe"
pid=$(id_of "$LOCK_PROBE"); LOCKED_IDS+=("$pid"); LOCKED_ARGS+=("$pid")
say "D2 probe $LOCK_PROBE = job $pid"
wait_job "$pid" 2400; r=$JRC
[[ $r == 0 ]] || { [[ $r == 124 ]] && timeout 120 bash "$RDEV" cancel "$pid" --host "$H" --force >/dev/null 2>&1; abort "probe job $pid ended rc $r: no verdict"; }
bg bash -c "$SSH $H 'cat ~/MuseSparkKernelChallenge/$LOCK_PROBE_VERDICT' > '$RL_DIR/probe_verdict.json' 2>'$RL_DIR/probe_verdict.err'"
pv=$(python3 -I -c 'import json,sys; d=json.load(open(sys.argv[1])); print(d["verdict"], int(d["lock"]))' "$RL_DIR/probe_verdict.json" 2>/dev/null)
say "probe verdict: ${pv:-UNREADABLE}  (failures: $(python3 -I -c 'import json,sys; print("; ".join(json.load(open(sys.argv[1]))["failures"]) or "none")' "$RL_DIR/probe_verdict.json" 2>/dev/null))"
case "$pv" in
  "VALID $LOCK_SM") LABEL="same-clock at $LOCK_SM"; ;;
  "INVALID $LOCK_SM")
    lock_to "$LOCK_SM_FALLBACK"; grc=$?
    tail -3 "$RL_DIR/gate_lock_$LOCK_SM_FALLBACK.txt" | sed 's/^/    /' | tee -a "$LOG" >/dev/null
    [[ $grc == 0 ]] || abort "loaded gate at the fallback ${LOCK_SM_FALLBACK} MHz failed (rc $grc)"
    ACTIVE=$LOCK_SM_FALLBACK; SET=("${LOCK_GRP_FALLBACK[@]}"); LABEL="same-clock at $LOCK_SM_FALLBACK" ;;
  *) abort "probe verdict unreadable or for another lock (${pv:-none}): nothing run under the lock" ;;
esac
echo "LOCK_ACTIVE=$ACTIVE LABEL=\"$LABEL\" PROBE=\"$pv\" $(now)" | tee "$RL_DIR/lock_label.txt" >> "$LOG"

# 4. the locked set: ONLY these labels, fail-stop within a group
mapfile -t SETLAB < <(labels_of "${SET[@]}")
unhold "${SETLAB[@]}" || abort "could not enqueue the locked set"
for g in "${SET[@]}"; do
  LOCKED_ARGS+=(--); ids=(); for w in $g; do ids+=("$(id_of "${w#+}")"); done
  LOCKED_ARGS+=("${ids[@]}"); LOCKED_IDS+=("${ids[@]}")
done
say "locked set at ${ACTIVE} MHz (${LABEL}): ${SETLAB[*]}"
for g in "${SET[@]}"; do
  failed=0
  for w in $g; do
    id=$(id_of "${w#+}")
    if (( failed )); then timeout 60 bash "$RDEV" cancel "$id" --host "$H" >/dev/null 2>&1; say "cancelled $id (an earlier job of its group failed)"; continue; fi
    wait_job "$id" 3600; r=$JRC
    [[ $r == 124 ]] && { timeout 120 bash "$RDEV" cancel "$id" --host "$H" --force >/dev/null 2>&1; say "job $id over 1 h: cancel --force"; }
    say "locked job $id (${w#+}): rc-class $r"
    [[ $r != 0 ]] && failed=1
  done
done

# 5. restore + loaded readback, then the optional later work
restore_clocks wait
if (( ${#AFTER_GRP[@]} )); then
  if [[ $RESTORE_OK == 1 ]]; then
    mapfile -t AFTLAB < <(labels_of "${AFTER_GRP[@]}")
    if unhold "${AFTLAB[@]}"; then
      for g in "${AFTER_GRP[@]}"; do LOCKED_ARGS+=(--); ids=(); for w in $g; do ids+=("$(id_of "${w#+}")"); done; LOCKED_ARGS+=("${ids[@]}"); LOCKED_IDS+=("${ids[@]}"); done
      for g in "${AFTER_GRP[@]}"; do for w in $g; do wait_job "$(id_of "${w#+}")" 7200; say "after-work job ${w#+}: rc-class $JRC"; done; done
    else say "could not enqueue the after-restore work"; fi
  else say "restore readback not clean: AFTER_GRP stays #HOLD (${AFTER_GRP[*]})"; fi
fi
RC=0
say "done: lock ${ACTIVE} (${LABEL}); restore ok=${RESTORE_OK}; the final watcher fetches everything and stops the VM"
exit 0
