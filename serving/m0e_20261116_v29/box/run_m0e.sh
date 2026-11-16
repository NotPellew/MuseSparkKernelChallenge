#!/usr/bin/env bash
# M0e v14 box job on ONE H200: stage 2b (tiny model, serving/tools/STAGES.md) then stage 3 (real weights: the held-out
# items on the one-build patch, PREREG_m0e.md section 5), in one launcher run (PREREG_m0e.md). Normally started detached by box/detached.sh; directly:
#   bash serving/m0e_20261116_v29/box/run_m0e.sh [--fix-perms] [--image IMAGE] [--op-dir DIR] [--hard-end-epoch E] [--mode-check]
# v17 (base SGLang 297e54fd, judge image f832b5c3, patch 11cb23e8 since v24 (v2d; v23 ran v2c 75f5bab8); PREREG_m0e.md section 0): before stage 2b the launcher
# pulls the pinned image by digest (section 2a, bounded by IMG_PULL) and builds the base tree from that image's own
# package (/sgl-workspace/sglang, the organizers' base.source), cut to 297e54fd's git file list and md5-checked file by
# file; the stage 2b health window is 900 s (Yannic, 2026-11-10 19:14 UTC). The pull, the base tree and stage 2b share
# one window, LAUNCH_WINDOW (v24: 1890 s; v17-v23: 3520 s; = stop_plan.py's, which derives every session deadline); a step past it
# is clipped and fails closed (the stage 2b steps' caps now sum to 4420 s).
# v18 / v19 (Sol's v17 and v18 QA, B1): section 2a's two helper containers (the write test, the base-tree copy) run one
# after the other under the stage 2b container's own tracked name C2B (= CNAME until stage 3), each with a KILL timeout
# inside the container as well as the client's, and each is removed by name and verified gone (docker ps -a) before the
# next step. So before stage 3 no container name exists but C2B, which the receipt (rp_verify_cleanup), the watchdog and
# the operator session already verify on every path; stage 3's container is named only after its handoff check has
# verified C2B gone. cleanup() and batch_env.txt are v17's again (v18's separate helper names are gone).
# v20 (Sol's v19 QA, B1): a helper client that timed out or was killed may leave its create request in flight, so C2B
# can appear after every check found it absent. Such a create counts as unresolved for the rest of the session (the
# "create gate" below: no detection, no wait); while it is, no caller may write a verified receipt or .cleanup_done.
# v21: the same rule for EVERY container start of the job: the two helpers, stage 2b's container and stage 3's.
# v22 (Sol's v21 QA, B1): the records are default-deny: verified cleanup needs both of them present, readable, well
# formed, complete, identical and resolved; a lost, unreadable, truncated or inconsistent record counts as unresolved.
# v26 (PREREG_m0e.md section 0): stage 3's window S3_WINDOW 1500 s (v2-v25: 960) for the v2e extension (section 4b),
# LAUNCH_WINDOW 1350 and IMG_PULL 120: the image must already be on the VM (it was in v23 and v25, MEASURED); absent,
# section 2a's bounded pull fails and the launcher exits 2 before any GPU work: a lost start, never a verdict.
# v24 (PREREG_m0e.md section 0): LAUNCH_WINDOW 1890 (was 3520) and IMG_PULL 600 (was 900), for the 60-GPU-min cap; and
# the memory part (section 0.M), REPORT ONLY: after stage 3's Part B, inside stage 3's own window (mem_part below), three
# arms (stock, v2c, v2d), each a fresh process in the stage 3 container; it never gates stage 2b or 3 and never changes
# the exit code (box/mem_report.py runs after verdicts.py; its result is 60_memory/MEMORY.md).
# No VM, price, git-repository or okc action. Derived from serving/m0e_20261105_v2/box/run_m0e.sh: the same preflight, pinned
# rp_lib.sh (clip / bounded / cap_for, identity-bound signals, watchdog, rp_verify_cleanup) and pinned hfrange.py fetcher.
# Order (box/flow.sh): 02b_tiny (container 2b: make_tiny + verify_tiny, the overlay = the image's package + the patch, then
# three fresh servers stock_a, stock_b, patched, each with client.py at c=1 and c=4, each gated by the stage 2b scorer;
# teardown and handoff checks; stage 2b scorer final) -> ONLY on STAGE 2 PASS: stage 3 (its own container, M0e build-cache
# check, fetcher, NVML, 01_warm, 20_part_b; m0e_score.py keeps v2's main-build rules and bounds; one build, no
# calibration stage, no finalizer; each item's two iso1024 runs are judged by the main bounds).
# HARD_END = launch + LAUNCH_WINDOW + 960 (lowered by --hard-end-epoch); stage 3 then gets min(its start + 960, HARD_END),
# as v2's launch + 960. No timing claim; the numerics-only exemption (no A/A, balanced order, P4 clock gate or nsys
# pass) is GRANTED for this v14 job (Yannic, 2026-11-09 GO; PREREG_m0e.md section 9).
# Exit: stage 2b not PASS -> 20 (stage 3 not run); stage 3 refused by its handoff checks -> 21; else m0e_score.py final's code
# (0 PASS smoke, 1 FAIL, 3 INCOMPLETE, 4 fetch failed closed, 7 INVALID); 2 preflight, image or base tree refused; 143 signal;
# 6 cleanup NOT verified (check the VM for the containers and /var/tmp/m0e_weights_* first).
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
M0E="serving/m0e_20261116_v29"
RPB="serving/m0_20261104_realprobe"
TINYT="serving/tools/tiny_muse_297e54fd"   # v17: make_tiny, st_io, verify_tiny, launch_tiny for 297e54fd (its REPORT.md section 6)
CLIENTT="serving/tools/tiny_muse"          # v17: client.py stays here (md5 9d00f2b1, unchanged)
IMAGE=lmsysorg/sglang@sha256:f832b5c39559c9caa900b22ad37c76fcce66470676855c42052102c537812f1f   # v17: the judge image, by digest
IMAGE_INDEX=sha256:f832b5c39559c9caa900b22ad37c76fcce66470676855c42052102c537812f1f              # its index (manifest/image/)
IMAGE_CONFIG=sha256:f3a303d4028dc4597e312c96ada28fa19509f46559601a94e89dc630ac1ef152             # its linux/amd64 config
IMAGE_SRC=/sgl-workspace/sglang/python/sglang   # the image's package = git 297e54fd + _version.py + 5 .so (MEASURED, REPORT.md)
FIX=0
KEEP=0
MODE_CHECK=0
OP=""
HARD_END_ARG=0
# Stage 2b step caps (s). Bases (PREREG_m0e.md section 2): make_tiny 11-31 s and verify_tiny 2 s on the H200 (MEASURED,
# h200/results/dev_20261027/session3 jobs 0089, 0117, 0100); a cold tiny server not healthy after 361 s (0118, prefill graph
# capture 280.41 s), warm ones healthy after 81 and 87 s (0119, 0120); client runs 1.0 s and 1.3 s (0120). Caps are CLAIMED.
# v17: S2B_HEALTH 900 (was 600; Yannic 2026-11-10 19:14 UTC: the new image runs a FlashInfer autotune before graph capture).
S2B_SNAP=20 S2B_RUN=120 S2B_PROBE=30 S2B_MAKE=120 S2B_VERIFY=60 S2B_MD5=60 S2B_OVERLAY=240
S2B_HEALTH=900 S2B_CLIENT=60 S2B_PROOF=30 S2B_STOP=90 S2B_ARM_MARGIN=20 S2B_GATE=20
S2B_TD_MD5=60 S2B_TD_RM=30 S2B_TD_DOCKER=30 S2B_TD_SCRATCH=20 S2B_TD_CHECK=60 S2B_SCORE=30
S2B_SETUP=$(( S2B_SNAP + S2B_RUN + S2B_PROBE + S2B_MAKE + S2B_VERIFY + S2B_MD5 + S2B_OVERLAY ))   # 650
S2B_ARM=$(( S2B_HEALTH + 2 * S2B_CLIENT + S2B_PROOF + S2B_STOP ))                                   # 1140, inside the driver
S2B_TEARDOWN=$(( S2B_TD_MD5 + S2B_TD_RM + S2B_TD_DOCKER + S2B_TD_SCRATCH + S2B_TD_CHECK ))          # 200
STAGE2B_CAP=$(( S2B_SETUP + 3 * (S2B_ARM + S2B_ARM_MARGIN + S2B_GATE) + S2B_TEARDOWN + S2B_SCORE ))  # 4420, the steps' cap sum
# v17 section 2a caps (CLAIMED; PREREG_m0e.md section 0): the pull by digest (11.79 GB compressed / about 32.4 GB unpacked
# are new, MEASURED from the registry manifests and the image's layer sizes), its read-back, and the base tree from the image.
IMG_PULL=120 IMG_INSPECT=30 IMG_WRITE=60 IMG_TREE=180 IMG_TREE_MD5=120
IMG_FREE_GB=100   # /var/tmp before a pull: v16's 50 GB floor + 45 GB for the pull's new layers and their compressed downloads
LAUNCH_WINDOW=1350  # stop_plan.py LAUNCH_WINDOW: section 2a and stage 2b share it (v26: 1350; v24-v25: 1890; v17-v23: 3520)
S3_WINDOW=1500     # stop_plan.py S3_WINDOW: stage 3's own window, from its start (v26: 1500 for the extension; v2-v25: 960)
# v24 memory part caps (s; CLAIMED, PREREG_m0e.md section 0.M): its fetch, its two extra trees, the three arms
MEM_FETCH=120 MEM_TREE=60 MEM_STOCK=150 MEM_V2C=180 MEM_V2D=180
while (($#)); do
  case "$1" in
    --image) IMAGE="$2"; shift 2 ;;
    --fix-perms) FIX=1; shift ;;
    --op-dir) OP="$2"; shift 2 ;;
    --hard-end-epoch) HARD_END_ARG="$2"; shift 2 ;;
    --mode-check) MODE_CHECK=1; shift ;;
    -h|--help) sed -n '2,23p' "$0"; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done
cd "$REPO"
[[ "$(md5sum "$RPB/box/rp_lib.sh" | awk '{print $1}')" == 229f9acb3c148d20e43a1de9ca89ea99 ]] || { echo "[m0e] rp_lib.sh pin mismatch" >&2; exit 2; }
# shellcheck source=../../m0_20261104_realprobe/box/rp_lib.sh
source "$RPB/box/rp_lib.sh"
# shellcheck source=flow.sh
source "$M0E/box/flow.sh"
# >>> create gate (v20: Sol's v19 QA, B1; v21: every container start; v22: default-deny records)
# A container start whose docker client timed out or was killed (rc 124 or >= 128), or got no result from the daemon
# (125), may have left its create request in flight: the daemon can still create the container after every check has
# found it absent. No attempt is made to detect when such a request ends: from then on the job's container creation counts
# as UNRESOLVED for the rest of the session. Every start runs through create_run, which records the state BEFORE its client
# starts (pending; a start whose pending cannot be recorded is not run) and after the client returns (resolved /
# unresolved; unresolved is final), in the watchdog's state file (CREATE_STATE=) and in create_state.txt in the results
# dir, so a gone launcher cannot lose it (one killed during a start leaves it pending). The three starts: section 2a's two
# helpers (run_helper, C2B), stage 2b's container (s2b_setup, C2B) and stage 3's (s3_run, CNAME); each one's failure
# already fails its stage (2a: exit 2; 2b: s2b_setup returns 1, no arm runs; 3: set -e ends the launcher), so the rule
# costs no PASS. While either record says pending or unresolved, rp_verify_cleanup, gated here by name before the
# watchdog is forked (rp_lib.sh is not edited; its watchdog calls rp_verify_cleanup by name), writes the receipt with
# "verified": false and "container_absent": null (unknown) and no .cleanup_done, for the launcher and the watchdog alike:
# the launcher exits 6, the watchdog never stands down, and the session's stop follows (HOLD_START restored, VM stopped).
# Every docker rm -f still runs (helper_gone, s2b_teardown, cleanup(), the watchdog).
# v22 (Sol's v21 QA, B1), DEFAULT DENY: "no start yet" is a record of its own (CREATE_STATE=none in the watchdog's state
# file before the watchdog is forked; "none ... session" as the first line of create_state.txt when the results dir is
# made), and the launcher keeps its own copy of the sequence (CREATE_SEQ). Verified cleanup needs: both records present,
# readable and well formed; both state sequences identical, starting with none, every start pending then resolved (a
# trailing pending is incomplete; one unresolved anywhere is final, since nothing can remove it but losing the record,
# which is itself a denial); for the launcher, the sequence equal to its own copy; the container of the last recorded
# start equal to the receipt's container (CNAME); and the receipt's inputs known (CNAME in the launcher's scheme, SCRATCH,
# DOCKER), so the shared rp_lib.sh reads (wd_get turns a failed read into an empty value) cannot turn a loss into
# "absent". The records are read once each; no read error becomes an empty value (no || true on these reads).
# Limit (CLAIMED): a coordinated rollback of both files to an earlier valid prefix is caught on the launcher's path (its
# own copy) but not by a watchdog whose launcher is gone, which has nothing else to compare with.
CREATE_TS='[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z'
create_state() {  # STATE WHAT: pending | resolved | unresolved, appended to both records, then to the launcher's own copy
  echo "CREATE_STATE=$1" >> "$WD_STATE" && echo "$1 $(date -u +%Y-%m-%dT%H:%M:%SZ) $2" >> "$RESULTS/create_state.txt" && CREATE_SEQ+="$1 "
}
create_resolved() {  # BY: 0 only when everything above holds; anything else (missing, unreadable, malformed, truncated,
  # inconsistent, pending, unresolved, unknown inputs) is UNRESOLVED
  local w f s1 s2 last
  [[ -n "${WD_STATE:-}" && -f "$WD_STATE" && -r "$WD_STATE" ]] || return 1
  [[ -n "${RESULTS:-}" && -f "$RESULTS/create_state.txt" && -r "$RESULTS/create_state.txt" ]] || return 1
  w="$(grep -a '^CREATE_STATE=' "$WD_STATE")" || return 1
  f="$(cat "$RESULTS/create_state.txt")" || return 1
  grep -qavE '^CREATE_STATE=(none|pending|resolved|unresolved)$' <<< "$w" && return 1
  grep -qavE "^none $CREATE_TS session\$|^(pending|resolved|unresolved) $CREATE_TS (helper|stage2b|stage3) m0e(2b)?_[0-9]+_[0-9]+\$" <<< "$f" && return 1
  s1="$(sed 's/^CREATE_STATE=//' <<< "$w" | tr '\n' ' ')"
  s2="$(cut -d' ' -f1 <<< "$f" | tr '\n' ' ')"
  [[ "$s1" == "$s2" && "$s1" =~ ^none\ (pending\ resolved\ )*$ ]] || return 1
  [[ "${1:-}" != launcher || "$s1" == "${CREATE_SEQ:-}" ]] || return 1
  last="$(tail -n 1 <<< "$f")"
  [[ "$last" == none\ * || "${last##* }" == "${CNAME:-}" ]] || return 1
  [[ "${CNAME:-}" =~ ^m0e(2b)?_[0-9]+_[0-9]+$ && -n "${SCRATCH:-}" && -n "${DOCKER[*]:-}" ]]
}
create_run() {  # WHAT CMD...: one container start (CMD: its bounded client); returns CMD's exit code (125: not started)
  local what="$1" rc=0
  shift
  create_state pending "$what" || return 125
  "$@" || rc=$?
  if (( rc == 124 || rc == 125 || rc >= 128 )); then create_state unresolved "$what" || true; else create_state resolved "$what" || true; fi
  return "$rc"
}
eval "rp_shared_verify_cleanup() $(declare -f rp_verify_cleanup | tail -n +2)"   # the shared function's own text
rp_verify_cleanup() {  # BY: the shared check when every create is resolved; else an unverified receipt and no marker
  local sj=false
  if create_resolved "${1:-}"; then rp_shared_verify_cleanup "$@"; return; fi
  rm -f "$RESULTS/.cleanup_done" 2>/dev/null || true
  [[ -z "${SCRATCH:-}" || ! -e "${SCRATCH:-}" ]] && sj=true
  printf '{"verified": false, "by": "%s", "container": "%s", "container_absent": null, "scratch": "%s", "scratch_absent": %s, "checked_utc": "%s"}\n' \
    "$1" "${CNAME:-}" "${SCRATCH:-}" "$sj" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$RESULTS/cleanup_receipt.json" 2>/dev/null || true
  return 1
}
# <<< create gate
START=$(date +%s)
HARD_END=$(( START + LAUNCH_WINDOW + S3_WINDOW ))   # v17: the window (v26: 1350 + 1500 s; v24: 1890 + 960 s)
(( HARD_END_ARG > 0 && HARD_END_ARG < HARD_END )) && HARD_END=$HARD_END_ARG
STAGE_END=$(( HARD_END - 120 ))
WD_STATE="$(mktemp /tmp/m0e_wd_XXXXXX)"
echo "CREATE_STATE=none" >> "$WD_STATE"; CREATE_SEQ="none "   # v22: "no start yet", recorded before the watchdog is forked
watchdog $$ "$(proc_start $$)" "$WD_STATE" > /dev/null 2>&1 < /dev/null &
WD_PID=$!
WD_START="$(proc_start "$WD_PID")"
disown "$WD_PID" 2>/dev/null || true
stop_watchdog() { signal_bound TERM "$WD_PID" "$WD_START"; rm -f "$WD_STATE" "$WD_STATE.log" 2>/dev/null || true; }
trap stop_watchdog EXIT
date -u
echo "[m0e] repo=$REPO image=$IMAGE window ${LAUNCH_WINDOW}s (stage 2b caps ${STAGE2B_CAP}s), stage end $(date -u -d "@$STAGE_END" +%H:%M:%S) hard end $(date -u -d "@$HARD_END" +%H:%M:%S) UTC"

# ------------------------------------------------------------------------------------------ 0. pins, GPU
bounded 120 md5sum -c --quiet "$M0E/PINS_m0e.md5" || { echo "[m0e] PIN MISMATCH: an input differs from $M0E/PINS_m0e.md5" >&2; exit 2; }
echo "[m0e] pins OK ($(wc -l < "$M0E/PINS_m0e.md5") files; PREREG_m0e.md sealed)"
# v17: no serving/sglang check: the base tree comes from the pinned image (section 2a), md5-checked there file by file
command -v nvidia-smi >/dev/null || { echo "[m0e] missing: nvidia-smi" >&2; exit 2; }
GPU="$(bounded 30 nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1)"
[[ "$GPU" == *H200* ]] || { echo "[m0e] not an H200: $GPU" >&2; exit 2; }
echo "[m0e] gpu: $GPU"
((MODE_CHECK)) && exit 0

# ------------------------------------------------------------------------------------------ 1. host preflight
for c in docker flock timeout mktemp md5sum sha256sum df python3 find pgrep git; do command -v "$c" >/dev/null || { echo "[m0e] missing: $c" >&2; exit 2; }; done
DOCKER=(docker)
bounded 30 docker info >/dev/null 2>&1 || DOCKER=(sudo -n docker)
bounded 30 "${DOCKER[@]}" info >/dev/null || { echo "[m0e] docker not usable" >&2; exit 2; }
echo "DOCKER=${DOCKER[*]}" >> "$WD_STATE"
# v17: the image is pulled in section 2a when absent; its presence and identity are checked there
FREE_GB=$(df -BG --output=avail /var/tmp | tail -1 | tr -dc 0-9)
((FREE_GB >= 30)) || { echo "[m0e] only ${FREE_GB} GB free on /var/tmp (tiny model 3 GB + overlay, then the 25-GB weight scratch)" >&2; exit 2; }
mkdir -p h200/results 2>/dev/null || true
probe="$(mktemp -d "$REPO/h200/results/.m0e_probe_XXXXXX" 2>/dev/null)" || probe=""
if [[ -z "$probe" || ( -e h200/results/.gpu.lock && ! -w h200/results/.gpu.lock ) ]]; then
  if ((FIX)); then
    bounded 20 sudo -n chown "$(id -u):$(id -g)" h200/results
    [[ -e h200/results/.gpu.lock ]] && bounded 20 sudo -n chown "$(id -u):$(id -g)" h200/results/.gpu.lock
    probe="$(mktemp -d "$REPO/h200/results/.m0e_probe_XXXXXX")"
  else
    echo "[m0e] h200/results or its .gpu.lock not writable by $(id -un); rerun with --fix-perms" >&2; exit 2
  fi
fi
rmdir "$probe"

# ------------------------------------------------------------------------------------------ 2. results, tree, scratch
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
RESULTS="$(mktemp -d "$REPO/h200/results/m0e_${STAMP}_XXXXXX")"     # a fresh directory every run, never reused
[[ -z "$(ls -A "$RESULTS")" ]] || { echo "[m0e] results dir not empty" >&2; exit 2; }
TREE="$(mktemp -d /tmp/m0e_tree_XXXXXX)"
SCRATCH="$(mktemp -d /var/tmp/m0e_weights_XXXXXX)"     # real weights live ONLY here; stage 2b's tiny model and overlay too, removed before stage 3
S2B="$SCRATCH/stage2b"
printf 'RESULTS=%s\nSCRATCH=%s\nKEEP=%s\nTREE=%s\n' "$RESULTS" "$SCRATCH" "$KEEP" "$TREE" >> "$WD_STATE"
[[ -n "$OP" ]] && printf '%s\n' "$RESULTS" > "$OP/results_path"
# The box's own idle auto-shutdown ignores run.lock and would power the VM off in a GPU-free gap of this up-to-76-min job
# (box/idle_guard.py has the source lines); keep its documented flag fresh until HARD_END, or refuse to run. v7 (Yannic,
# 2026-11-08, decision A): the MINIMAL guard. v8 (decision D): a regular flag last modified before this boot is deleted
# (logged; v10, decision E: nothing but this job writes in ~/okc_dev during a session, so a plain unlink under the lock);
# anything else already at the path still refuses. It creates its own regular file and
# refreshes it while this launcher ($$) lives; cleanup and the early EXIT trap only stop the refresher (the flag stays for
# the session's fetch); the operator session deletes it after its final fetch. No owner, state or releaser machinery: a
# leftover flag is covered by the PC-side stop plan, the independent fuse and STOP_NOT_CONFIRMED (PREREG section 1).
python3 -I "$M0E/box/idle_guard.py" start "$RESULTS" "$HARD_END" "$$" > "$RESULTS/idle_guard.log" 2>&1 \
  || { echo "[m0e] the idle guard could not be set: refusing to run without it" >&2; exit 2; }
trap 'rm -rf "$TREE" "$SCRATCH" 2>/dev/null; python3 -I "$M0E/box/idle_guard.py" stop "$RESULTS" >>"$RESULTS/idle_guard.log" 2>&1; stop_watchdog' EXIT
mkdir -p "$TREE/python" "$RESULTS/fetch" "$RESULTS/02b_tiny" "$RESULTS/00_image" "$S2B"
# v17: the base tree is built in section 2a, from the pinned image (v16 copied the synced serving/sglang here)
C2B="m0e2b_$$_$(date +%s)"      # stage 2b's container; the stage 3 container gets its own name later
CNAME="$C2B"
echo "CNAME=$CNAME" >> "$WD_STATE"
echo "none $(date -u +%Y-%m-%dT%H:%M:%SZ) session" > "$RESULTS/create_state.txt"   # v22: "no start yet", before any start
# v19 (Sol's v18 QA, B1): section 2a's helpers run under C2B itself, so the receipt's, the watchdog's and the session's
# checks of C2B cover them; helper_gone removes one by name and requires the daemon to list it no more (gone, not
# stopped) before the next container may take the name.
helper_gone() {  # NAME: rm -f by name, then the daemon must list no container of that exact name (up to 5 reads, 1 s apart)
  local c out i
  for i in 1 2 3 4 5; do
    c="$(clip 20)"; (( c > 0 )) || return 1
    timeout --signal=KILL "$c" "${DOCKER[@]}" rm -f "$1" >/dev/null 2>&1 || true
    c="$(clip 10)"; (( c > 0 )) || return 1
    out="$(timeout --signal=KILL "$c" "${DOCKER[@]}" ps -a -q --filter "name=^$1\$" 2>/dev/null)" && [[ -z "$out" ]] && return 0
    sleep 1
  done
  return 1
}
run_helper() {  # NAME CAP LOG DOCKER-RUN-ARGS... -- CMD...: one named --rm helper, KILL-bounded by the client and inside
  # the container (CAP - 5 s), then removed and verified gone whatever its exit; 97 = could not be verified gone
  local name="$1" cap="$2" log="$3" s rc a=()
  shift 3
  while (($#)) && [[ "$1" != -- ]]; do a+=("$1"); shift; done
  shift
  s="$(clip "$cap")"; (( s > 6 )) || return 124
  set +e
  create_run "helper $name" timeout --signal=KILL "$s" "${DOCKER[@]}" run --rm --pull=never --network none --name "$name" --user "$(id -u):$(id -g)" \
    "${a[@]}" "$IMAGE" timeout --signal=KILL $(( s - 5 )) "$@" > "$log" 2>&1
  rc=$?
  set -e
  helper_gone "$name" || rc=97
  echo "$name rc=$rc" >> "$RESULTS/00_image/helpers.txt"
  return "$rc"
}
stop_fetcher() {
  local pid="" st="" n
  { read -r pid st < "$RESULTS/fetch/fetcher.pid"; } 2>/dev/null || true
  signal_bound TERM "$pid" "$st"
  n="$(clip 30)"
  for _ in $(seq 1 "$n"); do same_proc "$pid" "$st" || break; sleep 1; done
  signal_bound KILL "$pid" "$st"
  same_proc "$pid" "$st" || rm -f "$RESULTS/fetch/fetcher.pid" 2>/dev/null || true
}
CLEANUP_VERIFIED=0
cleanup() {  # idempotent, each step clipped to HARD_END: scratch first, both containers removed by name, then rp_verify_cleanup
  trap - EXIT
  stop_fetcher
  [[ -n "${NVML_PID:-}" ]] && signal_bound TERM "$NVML_PID" "$NVML_START"
  local c n
  for n in "$C2B" "$CNAME"; do   # root-owned files under SCRATCH are removed from inside the containers first
    c="$(clip 20)"; (( c > 0 )) && timeout --signal=KILL "$c" "${DOCKER[@]}" exec "$n" rm -rf "$S2B" >/dev/null 2>&1 || true
  done
  if [[ -n "${SCRATCH:-}" && -d "${SCRATCH:-}" ]]; then
    du -sb "$SCRATCH" 2>/dev/null | awk '{print "scratch_bytes_before_delete=" $1}' > "$RESULTS/scratch_removed.txt" || true
    c="$(clip 40)"; (( c > 0 )) && { timeout --signal=KILL "$c" rm -rf "$SCRATCH" 2>/dev/null || timeout --signal=KILL "$(clip 10)" sudo -n rm -rf "$SCRATCH" 2>/dev/null || true; }
    [[ -e "$SCRATCH" ]] && echo "scratch_removed=NO ($SCRATCH)" >> "$RESULTS/scratch_removed.txt" || echo "scratch_removed=yes" >> "$RESULTS/scratch_removed.txt"
  fi
  for n in "$C2B" "$CNAME"; do
    c="$(clip 20)"; (( c > 0 )) && timeout --signal=KILL "$c" "${DOCKER[@]}" exec "$n" chown -R "$(id -u):$(id -g)" "$RESULTS" >/dev/null 2>&1 || true
    c="$(clip 20)"; (( c > 0 )) && timeout --signal=KILL "$c" "${DOCKER[@]}" rm -f "$n" >/dev/null 2>&1 || true
  done
  if [[ -n "$(find "$RESULTS" -not -user "$(id -u)" -print -quit 2>/dev/null)" ]]; then
    c="$(clip 15)"; (( c > 0 )) && timeout --signal=KILL "$c" sudo -n chown -R "$(id -u):$(id -g)" "$RESULTS" 2>/dev/null || true
  fi
  [[ -n "${TREE:-}" ]] && timeout --signal=KILL "$(( $(clip 10) > 0 ? $(clip 10) : 1 ))" rm -rf "$TREE" 2>/dev/null || true
  # rp_verify_cleanup asks the daemon about CNAME (the stage 3 container, or the stage 2b one if stage 3 never ran);
  # the stage 2b container's absence is asked here too and recorded beside the receipt.
  c="$(clip 10)"
  if (( c > 0 )) && [[ -z "$(timeout --signal=KILL "$c" "${DOCKER[@]}" ps -a -q --filter "name=^${C2B}\$" 2>/dev/null)" ]]; then
    echo "absent" > "$RESULTS/02b_tiny/container_final.txt"
  else
    echo "PRESENT_OR_UNKNOWN" > "$RESULTS/02b_tiny/container_final.txt"
  fi
  if rp_verify_cleanup launcher && [[ "$(cat "$RESULTS/02b_tiny/container_final.txt")" == absent ]]; then CLEANUP_VERIFIED=1; else CLEANUP_VERIFIED=0; fi
  # stop refreshing the idle flag; it stays fresh for the session's fetch, which deletes it before the stop (v7: no delayed
  # release on the box; a leftover flag is covered by the PC-side stop plan and fuse)
  python3 -I "$M0E/box/idle_guard.py" stop "$RESULTS" >> "$RESULTS/idle_guard.log" 2>&1 || true
  return 0
}
on_signal() { echo "[m0e] signal: cleaning up (bounded)" >&2; cleanup; ((CLEANUP_VERIFIED)) && { stop_watchdog; exit 143; }; exit 6; }
on_exit() { local rc=$?; cleanup; if ((CLEANUP_VERIFIED)); then stop_watchdog; exit "$rc"; fi; exit 6; }
trap on_signal INT TERM
trap on_exit EXIT
chmod 0755 "$TREE"

# ------------------------------------------------------------------------------------------ 2a. v17: the image and the base tree
# The judge image by digest: inspect it; only when absent, pull it (one bounded attempt, IMG_PULL s, inside LAUNCH_WINDOW;
# the idle guard above keeps the box's idle shutdown off meanwhile). Then, as v16's preflight and launcher required of
# the old tag: its identity, no token variable in its environment (remote_preflight.sh's predicate), and a container
# running as this user can write the results dir. Any failure: exit 2 before any GPU work (the session fetches and stops).
D0="$RESULTS/00_image"
img_ok() {  # the pinned digest is among the image's repo digests and its Id is its config (classic store) or its index
  bounded "$IMG_INSPECT" "${DOCKER[@]}" image inspect --format '{{.Id}} {{json .RepoDigests}}' "$IMAGE" > "$D0/inspect_$1.txt" 2> "$D0/inspect_$1.err" || return 1
  local id dig; read -r id dig < "$D0/inspect_$1.txt"
  [[ "$id" == "$IMAGE_CONFIG" || "$id" == "$IMAGE_INDEX" ]] && [[ "$dig" == *"\"lmsysorg/sglang@$IMAGE_INDEX\""* ]]
}
if img_ok before; then
  echo "present" > "$D0/pull.txt"
else
  FREE_GB=$(df -BG --output=avail /var/tmp | tail -1 | tr -dc 0-9)
  ((FREE_GB >= IMG_FREE_GB)) || { echo "[m0e] only ${FREE_GB} GB free on /var/tmp; the pull needs ${IMG_FREE_GB} GB" >&2; exit 2; }
  echo "[m0e] pulling $IMAGE (cap ${IMG_PULL}s) $(date -u +%H:%M:%S)"
  t0=$(date +%s); set +e
  bounded "$IMG_PULL" "${DOCKER[@]}" pull "$IMAGE" > "$D0/pull.log" 2>&1
  rc=$?; set -e
  echo "pulled rc=$rc seconds=$(( $(date +%s) - t0 ))" > "$D0/pull.txt"
  echo "[m0e] pull exit $rc after $(( $(date +%s) - t0 )) s"
  ((rc == 0)) || { echo "[m0e] the image pull failed or ran past its cap (00_image/pull.log)" >&2; exit 2; }
  img_ok after || { echo "[m0e] the pulled image is not the pinned digest (00_image/inspect_after.txt)" >&2; exit 2; }
fi
FREE_GB=$(df -BG --output=avail /var/tmp | tail -1 | tr -dc 0-9)
((FREE_GB >= 30)) || { echo "[m0e] only ${FREE_GB} GB free on /var/tmp after the image (v16's 30-GB floor)" >&2; exit 2; }
bounded "$IMG_INSPECT" "${DOCKER[@]}" image inspect --format '{{json .Config.Env}}' "$IMAGE" > "$D0/env.json" \
  || { echo "[m0e] cannot read the image's environment" >&2; exit 2; }
python3 -I -c 'import json, sys
e = dict(x.split("=", 1) for x in (json.load(open(sys.argv[1])) or []) if "=" in x)
bad = sum(1 for k in e if ("TOKEN" in k.upper() or "API_KEY" in k.upper()) and k.upper().startswith(("HF_", "HUGGINGFACE", "HUGGING_FACE")))
print(json.dumps({"token_variable_present": bad > 0, "presence_only": True}))
sys.exit(1 if bad else 0)' "$D0/env.json" > "$D0/token_audit.json" || { echo "[m0e] TOKEN_PRESENCE_REFUSED: the image sets a token variable" >&2; exit 2; }
rm -f "$D0/env.json"
run_helper "$C2B" "$IMG_WRITE" "$D0/write_test.log" -v "$D0:$D0" -- \
  bash -c 'set -eu; touch "$1/write_test"; rm "$1/write_test"; echo CONTAINER_RESULTS_WRITABLE' bash "$D0" \
  && grep -qx CONTAINER_RESULTS_WRITABLE "$D0/write_test.log" || { echo "[m0e] a container cannot write the results dir" >&2; exit 2; }
# The base tree: the image's own package (base.source, the tree the judge applies the patch to), copied out by a container
# running as this user, then exactly 297e54fd's git file list (its 6 extras, _version.py and the bundled .so files, removed;
# its 6 symlinks recreated) and every file's md5 (manifest/base_297e54fd.md5), then the patch and the 14 patched files' md5s.
run_helper "$C2B" "$IMG_TREE" "$D0/tree_copy.log" -v "$TREE:$TREE" -- \
  cp -r "$IMAGE_SRC" "$TREE/python/" || { echo "[m0e] cannot copy the image's package" >&2; exit 2; }
find "$TREE/python/sglang" -name __pycache__ -prune -o \( -type f -o -type l \) -print | sed "s#^$TREE/##" | LC_ALL=C sort > "$RESULTS/tree_files_copied.txt"
LC_ALL=C comm -23 "$RESULTS/tree_files_copied.txt" "$M0E/manifest/297e54fd_files.txt" > "$RESULTS/tree_files_removed.txt"
while read -r f; do rm -f "$TREE/$f"; done < "$RESULTS/tree_files_removed.txt"
while IFS=$'\t' read -r f target; do [[ -L "$TREE/$f" && "$(readlink "$TREE/$f")" == "$target" ]] || { rm -rf "$TREE/$f"; ln -s "$target" "$TREE/$f"; }; done < "$M0E/manifest/297e54fd_symlinks.tsv"
find "$TREE/python/sglang" -name __pycache__ -prune -o \( -type f -o -type l \) -print | sed "s#^$TREE/##" | LC_ALL=C sort > "$RESULTS/tree_files_before_patch.txt"
cmp -s "$RESULTS/tree_files_before_patch.txt" "$M0E/manifest/297e54fd_files.txt" \
  || { echo "[m0e] the base tree's file list is not 297e54fd's (manifest/297e54fd_files.txt)" >&2; exit 2; }
( cd "$TREE" && bounded "$IMG_TREE_MD5" md5sum -c --quiet "$REPO/$M0E/manifest/base_297e54fd.md5" ) || { echo "[m0e] the base tree differs from 297e54fd" >&2; exit 2; }
( cd "$TREE" && bounded 60 git apply --whitespace=error-all "$REPO/$M0E/patch.diff" ) || { echo "[m0e] the M0e patch does not apply to the base" >&2; exit 2; }
( cd "$TREE" && bounded 60 md5sum -c --quiet "$REPO/$M0E/manifest/tree_m0e.md5" ) || { echo "[m0e] the patched tree differs from manifest/tree_m0e.md5" >&2; exit 2; }
cp "$M0E/manifest/tree_m0e.md5" "$RESULTS/tree_m0e.md5"
echo "[m0e] image and base tree ready $(date -u +%H:%M:%S)"
{
  echo "utc=$STAMP"; echo "host=$(hostname)"; echo "user=$(id -un)"; echo "gpu=$GPU"
  echo "image=$(bounded 30 "${DOCKER[@]}" image inspect -f '{{.Id}}' "$IMAGE")"
  echo "scratch=$SCRATCH"; echo "tree=$TREE"; echo "start_epoch=$START"; echo "stage_end_epoch=$STAGE_END"; echo "hard_end_epoch=$HARD_END"
  echo "stage2b_cap_s=$STAGE2B_CAP"; echo "launch_window_s=$LAUNCH_WINDOW"; echo "container_2b=$C2B"; echo "watchdog_pid=$WD_PID"; echo "watchdog_start=$WD_START"
} > "$RESULTS/batch_env.txt"
cp "$M0E/PINS_m0e.md5" "$RESULTS/PINS_m0e.md5"
md5sum "$M0E/patch.diff" | awk '{print $1}' > "$RESULTS/patch_md5.txt"
echo "[m0e] results=$RESULTS"
exec 9>>"$REPO/h200/results/.gpu.lock"
flock -w 60 9 || { echo "[m0e] the GPU lock is held by another job: refusing to share the GPU" >&2; exit 2; }

# ------------------------------------------------------------------------------------------ 3. stage 2b steps (tiny model)
D2B="$RESULTS/02b_tiny"
T2B_END=$(( $(date +%s) + STAGE2B_CAP ))
(( T2B_END > HARD_END - S3_WINDOW )) && T2B_END=$(( HARD_END - S3_WINDOW ))
T2B_ARMS_END=$(( T2B_END - S2B_TEARDOWN - S2B_SCORE ))     # teardown and the final scorer keep their reserve
echo "t2b_end_epoch=$T2B_END" >> "$RESULTS/batch_env.txt"
X2B=("${DOCKER[@]}" exec "$C2B")
c2b() { local s; s="$(clip "$1" "$T2B_END")"; shift; (( s > 0 )) || return 124; timeout --signal=KILL "$s" "$@"; }
c2a() { local s; s="$(clip "$1" "$T2B_ARMS_END")"; shift; (( s > 0 )) || return 124; timeout --signal=KILL "$s" "$@"; }

s2b_setup() {
  local rc
  echo "[m0e] stage 2b: setup $(date -u +%H:%M:%S)"
  c2a "$S2B_SNAP" python3 -I "$M0E/box/stage2b_handoff.py" snapshot --out "$D2B/host_before.json" --docker "${DOCKER[*]}" --container "$C2B" \
    --scratch "$S2B" > /dev/null 2>&1 || true
  md5sum "$TINYT/make_tiny.py" "$TINYT/st_io.py" "$TINYT/verify_tiny.py" "$TINYT/launch_tiny.sh" "$CLIENTT/client.py" > "$D2B/tools_md5.txt"
  set +e
  create_run "stage2b $C2B" c2a "$S2B_RUN" "${DOCKER[@]}" run -d --pull=never --name "$C2B" --gpus all --ipc=host --ulimit memlock=-1 \
    -v "$REPO:$REPO:ro" -v "$RESULTS:$RESULTS" -v "$TREE:$TREE:ro" -v "$S2B:$S2B" -w "$REPO" \
    "$IMAGE" sleep infinity > "$D2B/container_id.txt" 2> "$D2B/container_run.err"
  rc=$?; echo "$rc" > "$D2B/container_run.rc"; ((rc == 0)) || { set -e; return 1; }
  c2a "$S2B_PROBE" "${X2B[@]}" env -u PYTHONPATH python3 -c "import os, sglang; print(os.path.dirname(os.path.realpath(sglang.__file__)))" \
    > "$D2B/image_pkg.txt" 2> "$D2B/image_pkg.err"
  rc=$?; echo "$rc" > "$D2B/image_pkg.rc"; ((rc == 0)) || { set -e; return 1; }
  c2a "$S2B_MAKE" "${X2B[@]}" python3 -I "$TINYT/make_tiny.py" --out "$S2B/tiny" > "$D2B/make_tiny.log" 2>&1   # v17: -I, no --draft
  rc=$?; echo "$rc" > "$D2B/make_tiny.rc"; ((rc == 0)) || { set -e; return 1; }
  c2a "$S2B_VERIFY" "${X2B[@]}" python3 -I "$TINYT/verify_tiny.py" "$S2B/tiny" > "$D2B/verify_tiny.log" 2>&1
  rc=$?; echo "$rc" > "$D2B/verify_tiny.rc"; ((rc == 0)) || { set -e; return 1; }
  c2a "$S2B_MD5" "${X2B[@]}" bash -c "cd '$S2B/tiny' && md5sum *" > "$D2B/tiny_md5_before.txt" 2>&1
  rc=$?; ((rc == 0)) || { set -e; return 1; }
  c2a "$S2B_OVERLAY" "${X2B[@]}" python3 -I "$M0E/box/make_overlay_m0e.py" --patch "$REPO/$M0E/patch.diff" --out "$S2B/overlay" \
    --expect-tree "$TREE/python" --record "$D2B/overlay.json" > "$D2B/overlay.log" 2>&1
  rc=$?; echo "$rc" > "$D2B/overlay.rc"; set -e
  ((rc == 0))
}

s2b_arm() {  # ARM: one fresh server and its client runs, inside container 2b (the driver records; the scorer judges)
  local arm="$1" s rc extra=()
  s="$(clip $(( S2B_ARM + S2B_ARM_MARGIN )) $(( T2B_ARMS_END - S2B_GATE )))"
  # the health window is what is left after the fixed client / proof / stop allowances; at least 60 s or the arm is not run
  (( s >= S2B_ARM_MARGIN + 2 * S2B_CLIENT + S2B_PROOF + S2B_STOP + 60 )) \
    || { mkdir -p "$D2B/$arm"; echo "not run: no time left before the stage 2b end" > "$D2B/$arm/not_run"; return 1; }
  [[ "$arm" == patched ]] && extra=(--overlay-pkg "$S2B/overlay/python/sglang" --pythonpath "$S2B/overlay/python")
  echo "[m0e] stage 2b: arm $arm, cap ${s}s, start $(date -u +%H:%M:%S)"
  set +e
  timeout --signal=KILL "$s" "${X2B[@]}" python3 -u "$M0E/box/stage2b_arm.py" --arm "$arm" --out "$D2B/$arm" --model "$S2B/tiny" \
    --image-pkg "$(cat "$D2B/image_pkg.txt")" --health-s $(( s - S2B_ARM_MARGIN - 2 * S2B_CLIENT - S2B_PROOF - S2B_STOP )) \
    --client-s "$S2B_CLIENT" --stop-s "$S2B_STOP" "${extra[@]}" > "$D2B/$arm.driver.log" 2>&1
  rc=$?; set -e
  echo "$rc" > "$D2B/$arm.driver.rc"
  echo "[m0e] stage 2b: arm $arm exit $rc, end $(date -u +%H:%M:%S)"
  return "$rc"
}

s2b_gate_arm() {  # ARM: the scorer's per-arm checks; a failure ends stage 2b (no later arm starts)
  local rc
  set +e
  c2b "$S2B_GATE" python3 -I "$M0E/box/stage2b_score.py" arm --results "$RESULTS" --arm "$1" > "$D2B/$1.gate.log" 2>&1
  rc=$?; set -e
  echo "[m0e] stage 2b: arm $1 gate exit $rc: $(tail -1 "$D2B/$1.gate.log")"
  return "$rc"
}

s2b_skip_rest() {  # ARM that failed: every later arm is recorded as not run
  local a after=0
  for a in $S2B_ARMS; do
    if ((after)); then mkdir -p "$D2B/$a"; echo "not run: arm $1 failed its stage 2b checks" > "$D2B/$a/not_run"; fi
    [[ "$a" == "$1" ]] && after=1
  done
  return 0
}

s2b_teardown() {  # servers, tiny model, overlay and container 2b gone; then the host-side handoff record
  local c
  echo "[m0e] stage 2b: teardown $(date -u +%H:%M:%S)"
  set +e
  c2b "$S2B_TD_MD5" "${X2B[@]}" bash -c "cd '$S2B/tiny' 2>/dev/null && md5sum *" > "$D2B/tiny_md5_after.txt" 2>&1
  c2b "$S2B_TD_RM" "${X2B[@]}" rm -rf "$S2B/tiny" "$S2B/overlay" >/dev/null 2>&1
  c2b "$S2B_TD_DOCKER" "${DOCKER[@]}" rm -f "$C2B" > "$D2B/container_rm.log" 2>&1
  c2b $(( S2B_TD_SCRATCH / 2 )) rm -rf "$S2B" 2>/dev/null
  [[ -e "$S2B" ]] && c2b $(( S2B_TD_SCRATCH / 2 )) sudo -n rm -rf "$S2B" 2>/dev/null
  c2b "$S2B_TD_CHECK" python3 -I "$M0E/box/stage2b_handoff.py" check --out "$D2B/handoff.json" --docker "${DOCKER[*]}" --container "$C2B" \
    --scratch "$S2B" --before "$D2B/host_before.json" > "$D2B/handoff.log" 2>&1
  set -e
  return 0
}

s2b_score_final() {
  local rc
  set +e
  c2b "$S2B_SCORE" python3 -I "$M0E/box/stage2b_score.py" final --results "$RESULTS" > "$D2B/score.log" 2>&1
  rc=$?; set -e
  echo "[m0e] stage 2b scorer exit $rc: $(tail -1 "$D2B/score.log")"
  return "$rc"
}

# ------------------------------------------------------------------------------------------ 4. stage 3 (v2, unchanged rules)
s3_not_run() {
  mkdir -p "$RESULTS/30_stage3"
  if [[ "${STAGE2B:-FAIL}" != PASS ]]; then
    echo "not run: stage 2b did not pass (02b_tiny/score.json); no weights fetched, no stage 3 container" > "$RESULTS/30_stage3/not_run"
  else
    echo "not run: the stage 3 handoff checks refused (30_stage3/handoff.json)" > "$RESULTS/30_stage3/not_run"
  fi
  echo "[m0e] stage 3: $(cat "$RESULTS/30_stage3/not_run")"
}

s3_handoff_ok() {  # right before stage 3: the stage 2b container, servers and GPU memory are gone (host view, recorded)
  mkdir -p "$RESULTS/30_stage3"
  bounded 60 python3 -I "$M0E/box/stage2b_handoff.py" check --out "$RESULTS/30_stage3/handoff.json" --docker "${DOCKER[*]}" \
    --container "$C2B" --scratch "$S2B" --before "$D2B/host_before.json" --require-clean > "$RESULTS/30_stage3/handoff.log" 2>&1
}

s3_run() {
  local T3S H3 rc
  T3S=$(date +%s)
  H3=$(( T3S + S3_WINDOW ))
  (( H3 < HARD_END )) && HARD_END=$H3
  STAGE_END=$(( HARD_END - 120 ))
  echo "stage3_start_epoch=$T3S" >> "$RESULTS/batch_env.txt"; echo "stage3_hard_end_epoch=$HARD_END" >> "$RESULTS/batch_env.txt"
  echo "[m0e] stage 3: start $(date -u +%H:%M:%S), stage end $(date -u -d "@$STAGE_END" +%H:%M:%S), hard end $(date -u -d "@$HARD_END" +%H:%M:%S)"
  FREE_GB=$(df -BG --output=avail /var/tmp | tail -1 | tr -dc 0-9)
  ((FREE_GB >= 25)) || { echo "not run: only ${FREE_GB} GB free on /var/tmp after stage 2b" > "$RESULTS/30_stage3/not_run"; return 0; }
  CNAME="m0e_$$_$(date +%s)"
  echo "CNAME=$CNAME" >> "$WD_STATE"
  echo "container=$CNAME" >> "$RESULTS/batch_env.txt"
  create_run "stage3 $CNAME" bounded 120 "${DOCKER[@]}" run -d --pull=never --name "$CNAME" --gpus all --ipc=host \
    -v "$REPO:$REPO:ro" -v "$RESULTS:$RESULTS" -v "$TREE:$TREE:ro" -v "$SCRATCH:$SCRATCH:ro" -w "$REPO" \
    -e PYTHONPATH="$TREE/python" -e RP_SCRATCH="$SCRATCH" -e RP_FETCH_DIR="$RESULTS/fetch" \
    "$IMAGE" sleep infinity > "$RESULTS/container_id.txt"
  EXEC=("${DOCKER[@]}" exec "$CNAME")
  bounded 30 "${EXEC[@]}" bash -c "touch '$RESULTS/.container_probe' && rm '$RESULTS/.container_probe'" \
    || { echo "[m0e] the container cannot write the results dir" >&2; exit 2; }
  bounded 30 "${EXEC[@]}" python3 -c "import sglang.srt.layers.moe.muse_spark_wgs.build as b, hashlib; \
print(hashlib.sha256(b.cuda_source().encode()).hexdigest())" > "$RESULTS/cuda_sha256.txt"
  [[ "$(cat "$RESULTS/cuda_sha256.txt")" == b3a158cece92cfef99bc788c259fa288966034465a9573259c8c95c32bff1ab9 ]] \
    || { echo "[m0e] the container's assembled CUDA is not the one-build patch's (b3a158ce)" >&2; exit 2; }
  # A fresh container carries no M0e build cache: the warm-up must build its one library itself (the scorer: 1 build).
  # (M0e's load_inline uses torch's default build root: $TORCH_EXTENSIONS_DIR or ~/.cache/torch_extensions[/<py>_<cu>].)
  bounded 30 "${EXEC[@]}" python3 -c "import glob, os; from torch.utils.cpp_extension import get_default_build_root as r; \
root = r(); hits = glob.glob(os.path.join(root, 'sgl_muse_wgs_moe_*')) + glob.glob(os.path.join(root, '*', 'sgl_muse_wgs_moe_*')); \
print('ROOT', root); [print('HIT', h) for h in hits]; print('CHECKED')" > "$RESULTS/30_stage3/m0e_build_dirs_before_warm.txt" 2>&1 || true
  if ! grep -qx CHECKED "$RESULTS/30_stage3/m0e_build_dirs_before_warm.txt" || grep -q '^HIT ' "$RESULTS/30_stage3/m0e_build_dirs_before_warm.txt"; then
    echo "not run: the fresh stage 3 container has an M0e build directory, or the check did not complete" > "$RESULTS/30_stage3/not_run"
    return 0
  fi
  # ---- from here on: v2 section 3 and 4, unchanged except their position after the container (fetch starts after the checks)
  ( set +e; python3 -I "$RPB/box/hfrange.py" fetch --plan "$M0E/manifest/fetch_plan.json" --manifest "$RPB/manifest/PINNED_MANIFEST.json" \
      --scratch "$SCRATCH" --state-dir "$RESULTS/fetch" --cap-bytes 25000000000 --deadline-epoch $(( STAGE_END - 300 )) --workers 8 --rps 6 \
      > "$RESULTS/fetch/fetcher.log" 2>&1; echo $? > "$RESULTS/fetch/fetcher.exitcode" ) &
  echo "[m0e] fetcher started"
  # NVML memory sampler (report; the scorer requires it): 500 ms, bounded by HARD_END, identity-bound stop at cleanup.
  timeout --signal=TERM "$(( HARD_END - $(date +%s) ))" nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu \
    --format=csv,noheader -lms 500 > "$RESULTS/nvml_memory.csv" 2>&1 &
  NVML_PID=$!; NVML_START="$(proc_start "$NVML_PID")"
  m0e_stage 01_warm 420 warm 30
  set +e
  bounded 30 python3 -I "$M0E/box/m0e_score.py" warm --results "$RESULTS" > "$RESULTS/01_warm/score.log" 2>&1
  wrc=$?
  set -e
  # Part B follows a clean warm-up directly: there is no calibration stage (one build, judged by the main bounds)
  if (( wrc == 0 )); then
    m0e_stage 20_part_b 420 part_b 25
  else
    echo "[m0e] warm-up not clean (scorer exit $wrc): Part B does not run"
    mkdir -p "$RESULTS/20_part_b"; echo "skipped: warm-up scorer exit $wrc" > "$RESULTS/20_part_b/skipped"
  fi
  stop_fetcher
  echo "[m0e] fetcher: $(tail -1 "$RESULTS/fetch/fetcher.log" 2>/dev/null | cut -c1-240)"
  S3_RAN=1
  ext_part "$wrc" || true                        # v26: the stage 3 extension (section 0.X); it gates stage 3 through its records
  mem_part || true                               # v24: report only (section 0.M); stage 3's records are complete by now
}

m0e_stage() {  # DIR NOMINAL_CAP_S STAGE MARGIN_S [ARGS...]: one probe stage in the container (TERM cap inside, KILL outside)
  local d="$1" nominal="$2" name="$3" margin="$4" cap rc
  shift 4
  cap="$(cap_for "$nominal")"
  if (( cap == 0 )); then mkdir -p "$RESULTS/$d"; echo "skipped: no time left before the stage end" > "$RESULTS/$d/skipped"; return 0; fi
  mkdir -p "$RESULTS/$d/run"
  echo "[m0e] stage $name: cap ${cap}s, start $(date -u +%H:%M:%S)"
  set +e
  timeout --signal=KILL $(( cap + 25 )) "${EXEC[@]}" timeout --signal=TERM --kill-after=15s "${cap}s" \
    python3 -u "$M0E/box/m0e_probe.py" "$name" --out "$RESULTS/$d/run" --budget-s $(( cap - margin )) "$@" > "$RESULTS/$d/$name.log" 2>&1
  rc=$?
  set -e
  echo "$rc" > "$RESULTS/$d/exitcode"
  if (( rc == 124 || rc == 137 )); then bounded 10 "${EXEC[@]}" pkill -9 -f wgs_build_child >/dev/null 2>&1 || true; fi
  echo "[m0e] stage $name: exit $rc, end $(date -u +%H:%M:%S)"
  return 0
}

# ------------------------------------------------------------------------------------------ 4x. v26: the stage 3 extension
# PREREG_m0e.md section 0.X; serving/m0e_v2e_20261114/DECISION_fable.md section 4. Runs inside s3_run after Part B, as
# `ext_part "$wrc" || true`, only after a clean warm-up (wrc 0), and ends by EXT_END = stage 3's STAGE_END - 180. It
# GATES stage 3 through its records: box/v2e_score.py (final_verdicts) reads them, and a missing or cut-short record is
# INCOMPLETE, never a pass. Nothing here exits; every step is clipped to EXT_END; a step left with less than 60 s is
# recorded as skipped. The stock tree is $TREE/ext/stock (the patched tree with this job's patch reversed, checked
# against 297e54fd's file list and md5s). The fetch is the pinned hfrange.py in the foreground (manifest/fetch_plan_ext.json:
# layer 59's six ranks and three routers) into $SCRATCH/ext, its own state dir 50_v2e/fetch. The probe stages
# (box/v2e_probe.py), each a fresh process in the stage 3 container, in this order: stock (stock tree), num, the three
# timing blocks (a 3 x 3 Latin square of arm orders, each inside its own P4 clock log, rp_lib.sh p4_start / p4_stop),
# then nsys (report only). Their work files (inputs, M outputs) live in the container's own /tmp/v2e_work.
# v28 (PREREG section 0): in v27's run the stock stage spent its whole 240 s in the stock path's one-time JIT build
# (sglang.kernels.jit's Marlin MoE GEMM, nvcc on first use: 0 % GPU, memory flat). Two report-only steps now make those
# builds first, each under its own cap, into one JIT cache shared by every extension stage (SGLANG_JIT_CACHE_DIR=
# /tmp/v2e_jit, in the container, which keeps /tmp across these docker exec calls): jit (the stock tree, as the stock
# stage calls it) and jit_forced (the patched tree's forced-stock layer, as num's B2 calls it).
EXT_FETCH=90 EXT_TREE=60 EXT_JIT=480 EXT_JIT_FORCED=480 EXT_JIT_FAST=300 EXT_STOCK=240 EXT_NUM=300 EXT_TIME=200 EXT_NSYS=180 EXT_NSYS_STATS=90
EXT_BLOCKS="b1:L,G,H,G2,D b2:H,G2,D,L,G b3:D,L,G,H,G2"   # v29: five arms, each in three positions
xcap() {  # NOMINAL -> min(nominal, EXT_END - now - 30), 0 when < 60 s remain
  local left=$(( EXT_END - $(rp_now) - 30 ))
  if (( left < 60 )); then echo 0; elif (( left < $1 )); then echo "$left"; else echo "$1"; fi
}

xb() {  # NOMINAL_S cmd...: cmd under a KILL timeout clipped to EXT_END; skipped (rc 124) when no time is left
  local s; s="$(clip "$1" "$EXT_END")"; shift; (( s > 0 )) || return 124; timeout --signal=KILL "$s" "$@"
}

ext_not_run() { echo "not run: $1" > "$DX/not_run" 2>/dev/null; echo "[m0e] extension: not run: $1"; return 0; }

ext_tree() {  # the stock tree under $TREE/ext (host, each step bounded); 0 only when it verifies
  local m="$TREE/ext"
  rm -rf "$m" && mkdir -p "$m/stock" || return 1
  xb "$EXT_TREE" cp -a "$TREE/python" "$m/stock/" || return 1
  ( cd "$m/stock" && xb 60 git apply -R --whitespace=nowarn "$REPO/$M0E/patch.diff" ) || return 1
  find "$m/stock/python/sglang" -name __pycache__ -prune -o \( -type f -o -type l \) -print | sed "s#^$m/stock/##" | LC_ALL=C sort > "$DX/tree_stock_files.txt" || return 1
  cmp -s "$DX/tree_stock_files.txt" "$M0E/manifest/297e54fd_files.txt" || return 1
  ( cd "$m/stock" && xb "$IMG_TREE_MD5" md5sum -c --quiet "$REPO/$M0E/manifest/base_297e54fd.md5" ) || return 1
  return 0
}

ext_stage() {  # NAME TREE NOMINAL_CAP_S [PREFIX...] -- PROBE_ARGS...: one probe stage (TERM cap inside, KILL outside)
  local name="$1" t="$2" nominal="$3" cap rc pre=()
  shift 3
  while (($#)) && [[ "$1" != -- ]]; do pre+=("$1"); shift; done
  shift
  mkdir -p "$DX/$name/run" || return 0
  cap="$(xcap "$nominal")"
  if (( cap == 0 )); then echo "skipped: no time left before the extension's end" > "$DX/$name/skipped"; echo "[m0e] extension $name: skipped"; return 0; fi
  echo "$cap" > "$DX/$name/cap"
  echo "[m0e] extension $name: cap ${cap}s, start $(date -u +%H:%M:%S)"
  set +e
  timeout --signal=KILL $(( cap + 25 )) "${EXEC[@]}" env PYTHONPATH="$t/python" RP_SCRATCH="$SCRATCH" RP_EXT_SCRATCH="$SCRATCH/ext" \
    V2E_WORK=/tmp/v2e_work SGLANG_JIT_CACHE_DIR=/tmp/v2e_jit TRITON_CACHE_DIR=/tmp/v2e_triton timeout --signal=TERM --kill-after=15s "${cap}s" "${pre[@]}" python3 -u "$M0E/box/v2e_probe.py" "$@" \
    --out "$DX/$name/run" --budget-s $(( cap - 30 )) > "$DX/$name/$name.log" 2>&1
  rc=$?
  set -e
  echo "$rc" > "$DX/$name/exitcode"
  if (( rc == 124 || rc == 137 )); then bounded 10 "${EXEC[@]}" pkill -9 -f wgs_build_child >/dev/null 2>&1 || true; fi
  echo "[m0e] extension $name: exit $rc, end $(date -u +%H:%M:%S) | $(tail -1 "$DX/$name/$name.log" 2>/dev/null | cut -c1-160)"
  return 0
}

ext_part() {  # WARM_SCORER_EXIT: the extension; returns 0 on every path (its records decide, in final_verdicts)
  local rc b o
  DX="$RESULTS/50_v2e"
  mkdir -p "$DX/fetch" || return 0
  EXT_END=$(( STAGE_END - 180 ))
  { echo "ext_start_epoch=$(date +%s)"; echo "ext_end_epoch=$EXT_END"; } >> "$RESULTS/batch_env.txt"
  echo "[m0e] extension: start $(date -u +%H:%M:%S), end by $(date -u -d "@$EXT_END" +%H:%M:%S)"
  [[ "${1:-}" == 0 ]] || { ext_not_run "the warm-up was not clean (scorer exit ${1:-none})"; return 0; }
  set +e
  ext_tree > "$DX/tree.log" 2>&1
  rc=$?
  set -e
  (( rc == 0 )) || { ext_not_run "the stock tree did not verify (50_v2e/tree.log)"; return 0; }
  rc="$(xcap "$EXT_FETCH")"
  (( rc > 0 )) || { ext_not_run "no time left for the extension's fetch"; return 0; }
  mkdir -p "$SCRATCH/ext" || { ext_not_run "cannot make the extension's scratch"; return 0; }
  set +e
  timeout --signal=KILL "$rc" python3 -I "$RPB/box/hfrange.py" fetch --plan "$M0E/manifest/fetch_plan_ext.json" --manifest "$RPB/manifest/PINNED_MANIFEST.json" \
    --scratch "$SCRATCH/ext" --state-dir "$DX/fetch" --cap-bytes 6500000000 --deadline-epoch $(( $(date +%s) + rc - 10 )) --workers 8 --rps 6 \
    > "$DX/fetch/fetcher.log" 2>&1
  rc=$?
  set -e
  echo "$rc" > "$DX/fetch/fetcher.exitcode"
  echo "[m0e] extension fetch: exit $rc, $(tail -1 "$DX/fetch/fetcher.log" 2>/dev/null | cut -c1-200)"
  (( rc == 0 )) || { ext_not_run "the extension's fetch did not complete (exit $rc; 50_v2e/fetch/fetcher.log)"; return 0; }
  ext_stage jit "$TREE/ext/stock" "$EXT_JIT" -- jit --kind stock          # v28: the stock path's JIT builds, report only
  ext_stage jit_forced "$TREE" "$EXT_JIT_FORCED" -- jit --kind forced    # v28: B2's forced-stock path (a cache hit if shared)
  ext_stage jit_fast "$TREE" "$EXT_JIT_FAST" -- jit --kind fast           # v29: v2f's Triton decoder and GEMMs, report only
  ext_stage stock "$TREE/ext/stock" "$EXT_STOCK" -- stock
  ext_stage num "$TREE" "$EXT_NUM" -- num
  for b in $EXT_BLOCKS; do
    o="${b#*:}"; b="${b%%:*}"
    mkdir -p "$DX/time_$b"
    p4_start "$DX/time_$b/clk.csv"
    ext_stage "time_$b" "$TREE" "$EXT_TIME" -- time --order "$o"
    p4_stop
  done
  ext_stage nsys "$TREE" "$EXT_NSYS" nsys profile -t cuda,nvtx --capture-range=cudaProfilerApi --capture-range-end=stop -o "$DX/nsys/run/v2e" -- nsys
  if [[ -f "$DX/nsys/run/v2e.nsys-rep" ]]; then   # report only
    set +e
    xb "$EXT_NSYS_STATS" "${EXEC[@]}" nsys stats --report cuda_gpu_kern_sum,nvtx_sum --format csv -o "$DX/nsys/stats" "$DX/nsys/run/v2e.nsys-rep" \
      > "$DX/nsys/stats.log" 2>&1
    set -e
  fi
  xb 30 rm -rf "$SCRATCH/ext" 2>/dev/null || true   # else cleanup() removes it with $SCRATCH
  echo "ext_end_actual_epoch=$(date +%s)" >> "$RESULTS/batch_env.txt"
  return 0
}

# ------------------------------------------------------------------------------------------ 4m. v24: the memory part (REPORT ONLY)
# PREREG_m0e.md section 0.M; dev/research/memory_gap_v2c_20261113/DECISION_fable.md section 7. Runs inside s3_run after
# S3_RAN=1 (stage 3's records are complete), as `mem_part || true`, and ends by its own MEM_END = stage 3's STAGE_END - 180,
# so cleanup and the verdicts keep their reserve. Nothing here exits, writes outside 60_memory/ and $SCRATCH/mem and
# $TREE/mem, or touches stage 3's fetch state: every failure is recorded in 60_memory/not_run (or an arm's exitcode) and
# returns. The trees: stock = the patched tree with this job's patch reversed, checked against 297e54fd's file list and
# md5s (as section 2a checks the base); v2c = stock + manifest/v2c_patch.diff, checked against manifest/tree_v2c.md5;
# v2d = $TREE itself (section 2a's). The fetch: the pinned hfrange.py, in the foreground under a KILL timeout, its own
# plan (manifest/fetch_plan_mem.json: EP8 rank 0, layers 1-12), state dir (60_memory/fetch) and scratch ($SCRATCH/mem,
# removed with $SCRATCH). The arms: one fresh process each (box/mem_probe.py), TERM cap inside, KILL outside, in order
# stock, v2c, v2d. box/mem_report.py derives every value from their raw snapshots after the verdicts (final_verdicts).
cap_until() {  # NOMINAL END -> min(nominal, END - now - 30), 0 when < 60 s remain (rp_lib.sh cap_for with this part's end)
  local left=$(( $2 - $(rp_now) - 30 ))
  if (( left < 60 )); then echo 0; elif (( left < $1 )); then echo "$left"; else echo "$1"; fi
}

mb() {  # NOMINAL_S cmd...: cmd under a KILL timeout clipped to MEM_END (rp_lib.sh clip); skipped (rc 124) when no time is left
  local s; s="$(clip "$1" "$MEM_END")"; shift; (( s > 0 )) || return 124; timeout --signal=KILL "$s" "$@"
}

mem_not_run() { echo "not run: $1" > "$DM/not_run" 2>/dev/null; echo "[m0e] memory (report only): not run: $1"; return 0; }

mem_trees() {  # the stock and v2c trees under $TREE/mem (host, each step bounded); 0 only when both verify
  local m="$TREE/mem"
  rm -rf "$m" && mkdir -p "$m/stock" "$m/v2c" || return 1
  mb "$MEM_TREE" cp -a "$TREE/python" "$m/stock/" || return 1
  ( cd "$m/stock" && mb 60 git apply -R --whitespace=nowarn "$REPO/$M0E/patch.diff" ) || return 1
  find "$m/stock/python/sglang" -name __pycache__ -prune -o \( -type f -o -type l \) -print | sed "s#^$m/stock/##" | LC_ALL=C sort > "$DM/tree_stock_files.txt" || return 1
  cmp -s "$DM/tree_stock_files.txt" "$M0E/manifest/297e54fd_files.txt" || return 1
  ( cd "$m/stock" && mb "$IMG_TREE_MD5" md5sum -c --quiet "$REPO/$M0E/manifest/base_297e54fd.md5" ) || return 1
  mb "$MEM_TREE" cp -a "$m/stock/python" "$m/v2c/" || return 1
  ( cd "$m/v2c" && mb 60 git apply --whitespace=nowarn "$REPO/$M0E/manifest/v2c_patch.diff" ) || return 1
  ( cd "$m/v2c" && mb 60 md5sum -c --quiet "$REPO/$M0E/manifest/tree_v2c.md5" ) || return 1
  return 0
}

mem_part() {  # report only: returns 0 on every path
  local c rc
  DM="$RESULTS/60_memory"
  mkdir -p "$DM/fetch" || return 0
  MEM_END=$(( STAGE_END - 180 ))
  { echo "mem_start_epoch=$(date +%s)"; echo "mem_end_epoch=$MEM_END"; } >> "$RESULTS/batch_env.txt"
  echo "[m0e] memory (report only): start $(date -u +%H:%M:%S), end by $(date -u -d "@$MEM_END" +%H:%M:%S)"
  set +e
  mem_trees > "$DM/trees.log" 2>&1
  rc=$?
  set -e
  (( rc == 0 )) || { mem_not_run "the stock or v2c tree did not verify (60_memory/trees.log)"; return 0; }
  c="$(cap_until "$MEM_FETCH" "$MEM_END")"
  (( c > 0 )) || { mem_not_run "no time left for the memory fetch"; return 0; }
  mkdir -p "$SCRATCH/mem" || { mem_not_run "cannot make the memory scratch"; return 0; }
  set +e
  timeout --signal=KILL "$c" python3 -I "$RPB/box/hfrange.py" fetch --plan "$M0E/manifest/fetch_plan_mem.json" --manifest "$RPB/manifest/PINNED_MANIFEST.json" \
    --scratch "$SCRATCH/mem" --state-dir "$DM/fetch" --cap-bytes 12000000000 --deadline-epoch $(( $(date +%s) + c - 10 )) --workers 8 --rps 6 \
    > "$DM/fetch/fetcher.log" 2>&1
  rc=$?
  set -e
  echo "$rc" > "$DM/fetch/fetcher.exitcode"
  echo "[m0e] memory fetch: exit $rc, $(tail -1 "$DM/fetch/fetcher.log" 2>/dev/null | cut -c1-200)"
  (( rc == 0 )) || { mem_not_run "the memory fetch did not complete (exit $rc; 60_memory/fetch/fetcher.log)"; return 0; }
  mem_arm stock "$TREE/mem/stock" "$MEM_STOCK"
  mem_arm v2c "$TREE/mem/v2c" "$MEM_V2C"
  mem_arm v2d "$TREE" "$MEM_V2D"
  mb 30 rm -rf "$SCRATCH/mem" 2>/dev/null || true   # else cleanup() removes it with $SCRATCH
  echo "mem_end_actual_epoch=$(date +%s)" >> "$RESULTS/batch_env.txt"
  return 0
}

mem_arm() {  # ARM TREE NOMINAL_CAP_S: one fresh process in the stage 3 container, inside MEM_END; returns 0
  local arm="$1" t="$2" cap rc
  mkdir -p "$DM/$arm/run" || return 0
  mb 15 nvidia-smi --query-gpu=memory.used --format=csv,noheader > "$DM/$arm/gpu_before.txt" 2>&1 || true
  cap="$(cap_until "$3" "$MEM_END")"
  if (( cap == 0 )); then echo "skipped: no time left before the memory part's end" > "$DM/$arm/skipped"; echo "[m0e] memory $arm: skipped"; return 0; fi
  echo "$cap" > "$DM/$arm/cap"
  echo "[m0e] memory $arm: cap ${cap}s, start $(date -u +%H:%M:%S)"
  set +e
  timeout --signal=KILL $(( cap + 25 )) "${EXEC[@]}" env PYTHONPATH="$t/python" RP_SCRATCH="$SCRATCH/mem" \
    timeout --signal=TERM --kill-after=15s "${cap}s" python3 -u "$M0E/box/mem_probe.py" --arm "$arm" --out "$DM/$arm/run" \
    --budget-s $(( cap - 30 )) > "$DM/$arm/$arm.log" 2>&1
  rc=$?
  set -e
  echo "$rc" > "$DM/$arm/exitcode"
  if (( rc == 124 || rc == 137 )); then bounded 10 "${EXEC[@]}" pkill -9 -f wgs_build_child >/dev/null 2>&1 || true; fi
  mb 15 nvidia-smi --query-gpu=memory.used --format=csv,noheader > "$DM/$arm/gpu_after.txt" 2>&1 || true
  echo "[m0e] memory $arm: exit $rc, end $(date -u +%H:%M:%S) | $(tail -1 "$DM/$arm/$arm.log" 2>/dev/null | cut -c1-200)"
  return 0
}

# ------------------------------------------------------------------------------------------ 5. cleanup, verdicts (host, stdlib)
S3_RAN=0
final_cleanup() {
  cleanup
  trap - EXIT INT TERM
  ((CLEANUP_VERIFIED)) && stop_watchdog
  return 0
}

final_verdicts() {
  local src=none xrc=none vrc
  set +e
  if ((S3_RAN)); then
    bounded 60 python3 -I "$M0E/box/m0e_score.py" final --results "$RESULTS" 2>&1 | tee "$RESULTS/summary.log"
    src=${PIPESTATUS[0]}
  fi
  if ((S3_RAN)) && [[ -d "$RESULTS/50_v2e" ]]; then   # v26: the extension's records (they gate stage 3: verdicts.py)
    bounded 120 python3 -I "$M0E/box/v2e_score.py" --results "$RESULTS" 2>&1 | tee "$RESULTS/v2e_score.log"
    xrc=${PIPESTATUS[0]}
  fi
  bounded 30 python3 -I "$M0E/box/verdicts.py" --results "$RESULTS" --stage3-exit "$src" --ext-exit "$xrc" 2>&1 | tee "$RESULTS/verdicts.log"
  vrc=${PIPESTATUS[0]}
  if [[ -d "$RESULTS/60_memory" ]]; then   # v24: report only, after the verdicts; its exit code is recorded, never used
    bounded 30 python3 -I "$M0E/box/mem_report.py" --results "$RESULTS" --write > "$RESULTS/memory_report.log" 2>&1
    echo "$?" > "$RESULTS/60_memory/report_exitcode"
    echo "[m0e] $(head -1 "$RESULTS/memory_report.log" 2>/dev/null | cut -c1-200)"
  fi
  set -e
  date -u
  echo "[m0e] results=$RESULTS job_exit=$vrc cleanup_verified=$CLEANUP_VERIFIED elapsed $(( $(date +%s) - START )) s"
  if ((CLEANUP_VERIFIED == 0)); then
    echo "[m0e] CLEANUP NOT VERIFIED: $(cat "$RESULTS/cleanup_receipt.json" 2>/dev/null): check the VM's containers and weight scratch NOW (exit 6)" >&2
    exit 6
  fi
  exit "$vrc"
}

flow_main
