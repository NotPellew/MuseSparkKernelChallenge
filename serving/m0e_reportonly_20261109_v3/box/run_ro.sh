#!/usr/bin/env bash
# M0e REPORT-ONLY job for patch 8c74d628 on ONE H200 (serving/m0e_reportonly_20261109_v3/PREREG.md; Yannic's decisions of
# 2026-11-09, PREREG section 0). Started detached by box/detached.sh from the operator session; directly:
#   bash serving/m0e_reportonly_20261109_v3/box/run_ro.sh --hard-end-epoch E [--op-dir DIR] [--fix-perms] [--mode-check]
# Order (box/ro_lib.sh): setup (pins, the base tree, preflight, results, the idle guard, the GPU lock, the fetcher, the tree)
# -> 10_decode (ONE container: the decode-width rows of the 20 held-out items) -> 20_companion (ONE container: the
# companion's CPU files, then its GPU file) -> cleanup (verified first), the summary in its own container, publication last
# (v3 rules D, C, P: box/ro_lib.sh header). Report only: no stage verdict; nothing here reads, mounts or writes the main
# job's results (h200/results/m0e_<UTC>_*), its scratch or its containers.
# Exit: 0 published COMPLETE; 3 published INCOMPLETE; 2 refused before any container; 6 cleanup NOT verified (the summary
# withheld, the launcher's INCOMPLETE report published, the watchdog left armed: a container, the weight scratch or a host
# process of this job may remain, check the VM first); 143 signal (after the cleanup).
# No VM, price, okc or git action. The numerics-only exemption applies (no timing claim; PREREG section 0).
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
PK="serving/m0e_reportonly_20261109_v3"
RPB="serving/m0_20261104_realprobe"
IMAGE=lmsysorg/sglang:dev-muse-spark-open
FIX=0
MODE_CHECK=0
OP=""
HARD_END=0
while (($#)); do
  case "$1" in
    --fix-perms) FIX=1; shift ;;
    --op-dir) OP="$2"; shift 2 ;;
    --hard-end-epoch) HARD_END="$2"; shift 2 ;;
    --mode-check) MODE_CHECK=1; shift ;;
    -h|--help) sed -n '2,13p' "$0"; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done
cd "$REPO" || exit 2
[[ "$(timeout --signal=KILL 10 md5sum "$RPB/box/rp_lib.sh" | awk '{print $1}')" == 229f9acb3c148d20e43a1de9ca89ea99 ]] \
  || { echo "[ro] rp_lib.sh pin mismatch" >&2; exit 2; }
# shellcheck source=../../m0_20261104_realprobe/box/rp_lib.sh
source "$RPB/box/rp_lib.sh"
# shellcheck source=ro_lib.sh
source "$PK/box/ro_lib.sh"
START=$(rp_now)
[[ "$HARD_END" =~ ^[0-9]+$ ]] && (( HARD_END > START + RO_FINAL_RESERVE + 60 )) \
  || { echo "[ro] --hard-end-epoch is required and must leave more than $(( RO_FINAL_RESERVE + 60 )) s" >&2; exit 2; }
CLEAN_AT=$(( HARD_END - RO_FINAL_RESERVE ))
STAGE_END=$(( CLEAN_AT + 5 ))   # rp_lib's watchdog: TERM at STAGE_END unless .cleanup_done (v3: written only at publication), KILL at HARD_END - 15
# R6 (v2): every host child gets its own session, recorded here from the first command on; the traps are set before any
# command, so a TERM at any point reaches the cleanup, which kills and verifies every recorded session.
RO_SESS_FILE="$(timeout --signal=KILL 5 mktemp /tmp/m0e_ro_sess_XXXXXX)" || { echo "[ro] no session record file" >&2; exit 2; }
WD_STATE="$(timeout --signal=KILL 5 mktemp /tmp/m0e_ro_wd_XXXXXX)" || { echo "[ro] no watchdog state file" >&2; rm -f "$RO_SESS_FILE"; exit 2; }
watchdog $$ "$(proc_start $$)" "$WD_STATE" > /dev/null 2>&1 < /dev/null &
WD_PID=$!
WD_START="$(proc_start "$WD_PID")"
disown "$WD_PID" 2>/dev/null || true
stop_watchdog() { signal_bound TERM "$WD_PID" "$WD_START"; }   # its own EXIT trap removes its state file
RESULTS=""
TREE=""
SCRATCH=""
KEEP=0
DOCKER=(docker)
ro_end() {  # RC: the launcher's one exit path after the cleanup: 6 if it is not verified (rule P: then the published
  # report is the launcher's INCOMPLETE one and the watchdog is still armed); the session record removed
  local c=$(( HARD_END - CL_JOB_TAIL - $(rp_now) ))   # rule D: by CL_JOB_END (the CL_WD phase's last 3 s), else it is left
  (( c > 3 )) && c=3
  # only a record that never moved into a results dir (a refusal before it) is removed here
  [[ "$RO_SESS_FILE" == */m0e_ro_sess_* ]] && (( c >= 1 )) && timeout --signal=KILL "$c" rm -f "$RO_SESS_FILE" 2>/dev/null
  ((CLEANUP_VERIFIED)) || exit 6
  exit "$1"
}
on_signal() { ro_log "signal: cleanup (bounded)"; ro_cleanup; ro_end 143; }
on_exit() { local rc=$?; ro_cleanup; ro_end "$rc"; }
trap on_signal INT TERM
trap on_exit EXIT
date -u
echo "[ro] repo=$REPO clean at $(date -u -d "@$CLEAN_AT" +%H:%M:%S), hard end $(date -u -d "@$HARD_END" +%H:%M:%S) UTC"
SETUP_END=$(( START + RO_SETUP_CAP ))
(( SETUP_END > CLEAN_AT )) && SETUP_END=$CLEAN_AT

# ------------------------------------------------------------------------------------------ 0. pins, GPU (nothing created yet)
ro_t "$SETUP_END" 60 md5sum -c --quiet "$PK/PINS.md5" || { echo "[ro] PIN MISMATCH: an input differs from $PK/PINS.md5" >&2; exit 2; }
( cd "$PK" && ro_t "$SETUP_END" 60 md5sum -c --quiet MD5SUMS ) || { echo "[ro] the packet differs from its MD5SUMS" >&2; exit 2; }
ro_t "$SETUP_END" 120 md5sum -c --quiet "$RPB/manifest/sglang_base_tree.md5" \
  || { echo "[ro] serving/sglang/python differs from the pinned a55ab7d5 base" >&2; exit 2; }
GPU="$(ro_t "$SETUP_END" 20 nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)" || { echo "[ro] nvidia-smi failed" >&2; exit 2; }
[[ "$(printf '%s\n' "$GPU" | grep -c .)" == 1 && "$GPU" == *H200* ]] || { echo "[ro] not exactly one H200: $GPU" >&2; exit 2; }
APPS="$(ro_t "$SETUP_END" 20 nvidia-smi --query-compute-apps=pid --format=csv,noheader)" || { echo "[ro] nvidia-smi failed" >&2; exit 2; }
[[ -z "$APPS" ]] || { echo "[ro] GPU compute processes present: $APPS" >&2; exit 2; }
echo "[ro] pins OK; gpu: $GPU"
((MODE_CHECK)) && exit 0

# ------------------------------------------------------------------------------------------ 1. host preflight
for c in docker flock timeout mktemp md5sum sha256sum df python3 find git setsid sudo; do command -v "$c" >/dev/null || { echo "[ro] missing: $c" >&2; exit 2; }; done
ro_t "$SETUP_END" 20 docker info >/dev/null 2>&1 || DOCKER=(sudo -n docker)
ro_t "$SETUP_END" 20 "${DOCKER[@]}" info >/dev/null 2>&1 || { echo "[ro] docker not usable" >&2; exit 2; }
echo "DOCKER=${DOCKER[*]}" >> "$WD_STATE"
IMAGE_ID="$(ro_t "$SETUP_END" 20 "${DOCKER[@]}" image inspect -f '{{.Id}}' "$IMAGE")" || { echo "[ro] image $IMAGE absent (never pulled here)" >&2; exit 2; }
FREE_GB=$(ro_t "$SETUP_END" 10 df -BG --output=avail /var/tmp | tail -1 | tr -dc 0-9)
(( ${FREE_GB:-0} >= 30 )) || { echo "[ro] only ${FREE_GB:-?} GB free on /var/tmp (the 18-GB weight scratch)" >&2; exit 2; }
ro_t "$SETUP_END" 5 mkdir -p h200/results 2>/dev/null || true
probe="$(ro_t "$SETUP_END" 5 mktemp -d "$REPO/h200/results/.m0e_ro_probe_XXXXXX" 2>/dev/null)" || probe=""
if [[ -z "$probe" || ( -e h200/results/.gpu.lock && ! -w h200/results/.gpu.lock ) ]]; then
  if ((FIX)); then
    ro_t "$SETUP_END" 20 sudo -n chown "$(id -u):$(id -g)" h200/results
    [[ -e h200/results/.gpu.lock ]] && ro_t "$SETUP_END" 20 sudo -n chown "$(id -u):$(id -g)" h200/results/.gpu.lock
    probe="$(ro_t "$SETUP_END" 5 mktemp -d "$REPO/h200/results/.m0e_ro_probe_XXXXXX")" || { echo "[ro] h200/results not writable" >&2; exit 2; }
  else
    echo "[ro] h200/results or its .gpu.lock not writable by $(id -un); rerun with --fix-perms" >&2; exit 2
  fi
fi
ro_t "$SETUP_END" 5 rmdir "$probe"

# ------------------------------------------------------------------------------------------ 2. results, scratch, guard, lock
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
RESULTS="$(ro_t "$SETUP_END" 5 mktemp -d "$REPO/h200/results/m0e_ro_${STAMP}_XXXXXX")" || { echo "[ro] no results dir" >&2; RESULTS=""; exit 2; }
echo "RESULTS=$RESULTS" >> "$WD_STATE"
# the live session record moves into the results dir (one bounded mv, not itself a recorded session), so nothing of it is
# left in /tmp at the end whatever time remains then; the final sweep writes the ledger it covered, host_sessions.txt
timeout --signal=KILL 5 mv "$RO_SESS_FILE" "$RESULTS/host_sessions.live.txt" && RO_SESS_FILE="$RESULTS/host_sessions.live.txt"
[[ -n "$OP" ]] && printf '%s\n' "$RESULTS" > "$OP/results_path"
ro_t "$SETUP_END" 5 mkdir -p "$RESULTS/00_setup" "$RESULTS/fetch" || { echo "[ro] cannot create the result subdirs" >&2; exit 2; }
TREE="$(ro_t "$SETUP_END" 5 mktemp -d /tmp/m0e_ro_tree_XXXXXX)" || TREE=""
SCRATCH="$(ro_t "$SETUP_END" 5 mktemp -d /var/tmp/m0e_ro_weights_XXXXXX)" || SCRATCH=""
printf 'TREE=%s\nSCRATCH=%s\nKEEP=0\n' "$TREE" "$SCRATCH" >> "$WD_STATE"
[[ -n "$TREE" && -n "$SCRATCH" ]] || { echo "[ro] could not create the tree or scratch directory" >&2; exit 2; }
{
  echo "utc=$STAMP"; echo "host=$(hostname)"; echo "user=$(id -un)"; echo "gpu=$GPU"; echo "image=$IMAGE"; echo "image_id=$IMAGE_ID"
  echo "scratch=$SCRATCH"; echo "tree=$TREE"; echo "start_epoch=$START"; echo "setup_end_epoch=$SETUP_END"; echo "clean_at_epoch=$CLEAN_AT"
  echo "hard_end_epoch=$HARD_END"; echo "watchdog_pid=$WD_PID"; echo "watchdog_start=$WD_START"
} > "$RESULTS/batch_env.txt"
ro_t "$SETUP_END" 5 cp "$PK/PINS.md5" "$RESULTS/PINS.md5"
ro_t "$SETUP_END" 10 md5sum "$PK/patch.diff" | awk '{print $1}' > "$RESULTS/patch_md5.txt"
# Decision E's minimal guard (box/idle_guard.py = v12's bytes): the box's idle auto-shutdown would power the VM off in a
# GPU-free gap; the guard keeps its documented flag fresh while this launcher lives, until HARD_END, or the job refuses.
ro_t "$SETUP_END" 30 python3 -I "$PK/box/idle_guard.py" start "$RESULTS" "$HARD_END" "$$" > "$RESULTS/idle_guard.log" 2>&1 \
  || { echo "[ro] the idle guard could not be set: refusing to run without it" >&2; exit 2; }
exec 9>>"$REPO/h200/results/.gpu.lock"
ro_t "$SETUP_END" 35 flock -w 30 9 || { echo "[ro] the GPU lock is held by another job: refusing to share the GPU" >&2; exit 2; }
echo "[ro] results=$RESULTS"

# ------------------------------------------------------------------------------------------ 3. fetcher, tree
ro_fetch_start || ro_log "the fetcher did not start (fetch/not_started)"
ro_tree || ro_log "the tree was not built and verified (00_setup/tree.log)"

# ------------------------------------------------------------------------------------------ 4. observations, cleanup, summary
if [[ "$(cat "$RESULTS/00_setup/tree.rc" 2>/dev/null)" == 0 ]]; then
  ro_decode
else
  ro_t "$CLEAN_AT" 5 mkdir -p "$RESULTS/10_decode" && ro_outcome "$RESULTS/10_decode" "not run: the tree was not built and verified"
fi
ro_companion
trap - EXIT
ro_cleanup
echo "[ro] results=$RESULTS publication=$PUBLISHED cleanup_verified=$CLEANUP_VERIFIED elapsed $(( $(rp_now) - START )) s"
((CLEANUP_VERIFIED)) || echo "[ro] CLEANUP NOT VERIFIED: check the VM's m0e_ro_* containers, weight scratch and host processes NOW (exit 6)" >&2
trap - INT TERM
[[ "$PUBLISHED" == 0 ]] && ro_end 0
ro_end 3
