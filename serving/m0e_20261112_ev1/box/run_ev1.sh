#!/usr/bin/env bash
# ev1 box job on ONE H200, REPORT ONLY (PREREG_ev1.md): Part 1, the v2c companion tests on the GPU (141 cases), the CPU
# companion (72) and a negative control that must FAIL (the SC6 cases on a deliberately broken decode); Part 2, matched
# stock-vs-patched memory accounting for EP8 rank 0's 60 real NVFP4 experts layers. Normally started detached by
# box/detached.sh; directly:
#   bash serving/m0e_20261112_ev1/box/run_ev1.sh [--fix-perms] [--image IMAGE] [--op-dir DIR] [--hard-end-epoch E] [--mode-check]
# Built on v23's CLEAN harness (serving/m0e_20261111_v23/box/run_m0e.sh; decision G), whose process control is kept: the
# pinned rp_lib.sh (clip / bounded / cap_for, identity-bound signals, watchdog, rp_verify_cleanup), the create gate with
# its default-deny records (v20-v22; only the labels of the starts change: helper | companion | memory), section 2a's
# helpers under C2B with helper_gone, cleanup() and the traps. Its stage 2b and stage 3 are replaced:
#   02a  (v23's section 2a, no pull: the pinned image must be present, else exit 2) the base tree from the image's own
#        package, cut to 297e54fd's file list and md5-checked, kept as the STOCK tree; a copy with the v2c patch (the
#        PATCHED tree, manifest/tree_m0e.md5); a copy of that with manifest/nc_mutation.diff (the NC tree,
#        manifest/nc_tree.md5); companion/test copied into the patched and NC trees (manifest/companion_tests.md5)
#   fetch EP8 rank 0's slices of layers 1-60 (manifest/fetch_plan_ev1.json, 54.36 GB) into SCRATCH, on the host, from
#        here on, so it overlaps Part 1
#   40_companion  one container (named C2B, v23's scheme): the CPU run, the GPU run, the NC run (pytest -v --junitxml,
#        each a TERM cap inside and a KILL cap outside, all inside the companion window COMP_END); then the container is
#        removed by name and verified gone
#   50_memory     only after the handoff check (container gone, GPU idle: v23's stage2b_handoff.py --require-clean) the
#        memory container (CNAME, v23's stage 3 scheme): ev1_mem.py --arm stock, then --arm patched, each a fresh process
# There is NO gating between the parts (decision F: report only): Part 2 runs whatever Part 1 found. The verdicts
# (box/ev1_companion.py, box/ev1_mem_score.py, box/ev1_summary.py) are written after the verified cleanup.
# HARD_END = launch + LAUNCH_WINDOW + 960 = launch + 1950 (lowered by --hard-end-epoch; the session passes S + 2040);
# STAGE_END = HARD_END - 120; COMP_END = min(launch + 960, STAGE_END). No timing claim (no A/A, P4 clock or nsys pass: a
# report-only memory and test job; PREREG_ev1.md section 6).
# Exit: ev1_summary.py's code (0 both parts complete, whatever they found; 3 a part incomplete); 2 preflight, image or
# trees refused; 143 signal; 6 cleanup NOT verified (check the VM for the containers and /var/tmp/m0e_weights_* first).
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
M0E="serving/m0e_20261112_ev1"
RPB="serving/m0_20261104_realprobe"
IMAGE=lmsysorg/sglang@sha256:f832b5c39559c9caa900b22ad37c76fcce66470676855c42052102c537812f1f   # the judge image, by digest
IMAGE_INDEX=sha256:f832b5c39559c9caa900b22ad37c76fcce66470676855c42052102c537812f1f              # its index (manifest/image/)
IMAGE_CONFIG=sha256:f3a303d4028dc4597e312c96ada28fa19509f46559601a94e89dc630ac1ef152             # its linux/amd64 config
IMAGE_SRC=/sgl-workspace/sglang/python/sglang   # the image's package = git 297e54fd + _version.py + 5 .so (MEASURED, v17)
CUDA_SHA=b3a158cece92cfef99bc788c259fa288966034465a9573259c8c95c32bff1ab9     # the v2c patch's assembled CUDA (tag 738f2613)
NC_CUDA_SHA=c7966bbe128003820804f4166c4566d2fb73c2383f9ee386bc38f1889266c82f  # the NC tree's (tag aab91cd6; MEASURED here)
FIX=0
KEEP=0
MODE_CHECK=0
OP=""
HARD_END_ARG=0
# Caps (s; CLAIMED, PREREG_ev1.md section 5). Section 2a: v23's helpers and checks, no pull.
IMG_INSPECT=30 IMG_WRITE=60 IMG_TREE=180 IMG_TREE_MD5=120
# Part 1 (all inside COMP_END): the container start, the identity reads, then the three pytest runs.
COMP_SECTION=960 COMP_RUN=120 COMP_ID=60 COMP_CPU=120 COMP_GPU=600 COMP_NC=240
# Part 2: each arm a TERM cap inside, a KILL cap outside, clipped to STAGE_END (rp_lib.sh cap_for).
MEM_STOCK=420 MEM_PATCHED=600
FETCH_CAP_BYTES=56000000000
WEIGHT_FREE_GB=80   # /var/tmp before the fetch: the plan's 54.36 GB + hfrange's 2 GiB margin + the trees and slack
LAUNCH_WINDOW=990   # stop_plan.py LAUNCH_WINDOW: HARD_END = launch + 990 + 960 = launch + 1950 (v17's formula)
while (($#)); do
  case "$1" in
    --image) IMAGE="$2"; shift 2 ;;
    --fix-perms) FIX=1; shift ;;
    --op-dir) OP="$2"; shift 2 ;;
    --hard-end-epoch) HARD_END_ARG="$2"; shift 2 ;;
    --mode-check) MODE_CHECK=1; shift ;;
    -h|--help) sed -n '2,32p' "$0"; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done
cd "$REPO"
[[ "$(md5sum "$RPB/box/rp_lib.sh" | awk '{print $1}')" == 229f9acb3c148d20e43a1de9ca89ea99 ]] || { echo "[ev1] rp_lib.sh pin mismatch" >&2; exit 2; }
# shellcheck source=../../m0_20261104_realprobe/box/rp_lib.sh
source "$RPB/box/rp_lib.sh"
# shellcheck source=flow.sh
source "$M0E/box/flow.sh"
# shellcheck source=companion_args.sh
source "$M0E/box/companion_args.sh"
# >>> create gate (v23's, v20-v22; ev1: the starts are labelled helper | companion | memory)
# A container start whose docker client timed out or was killed (rc 124 or >= 128), or got no result from the daemon
# (125), may have left its create request in flight: the daemon can still create the container after every check has
# found it absent. No attempt is made to detect when such a request ends: from then on the job's container creation counts
# as UNRESOLVED for the rest of the session. Every start runs through create_run, which records the state BEFORE its client
# starts (pending; a start whose pending cannot be recorded is not run) and after the client returns (resolved /
# unresolved; unresolved is final), in the watchdog's state file (CREATE_STATE=) and in create_state.txt in the results
# dir, so a gone launcher cannot lose it (one killed during a start leaves it pending). The four starts: section 2a's two
# helpers (run_helper, C2B), the companion container (comp_setup, C2B) and the memory container (mem_run, CNAME); each
# one's failure already ends its part (2a: exit 2; companion: comp_setup returns 1, no pytest runs; memory: set -e ends
# the launcher). While either record says pending or unresolved, rp_verify_cleanup, gated here by name before the
# watchdog is forked (rp_lib.sh is not edited; its watchdog calls rp_verify_cleanup by name), writes the receipt with
# "verified": false and "container_absent": null (unknown) and no .cleanup_done, for the launcher and the watchdog alike:
# the launcher exits 6, the watchdog never stands down, and the session's stop follows (HOLD_START restored, VM stopped).
# Every docker rm -f still runs (helper_gone, comp_teardown, cleanup(), the watchdog).
# DEFAULT DENY (v22): "no start yet" is a record of its own (CREATE_STATE=none in the watchdog's state file before the
# watchdog is forked; "none ... session" as the first line of create_state.txt when the results dir is made), and the
# launcher keeps its own copy of the sequence (CREATE_SEQ). Verified cleanup needs: both records present, readable and
# well formed; both state sequences identical, starting with none, every start pending then resolved (a trailing pending
# is incomplete; one unresolved anywhere is final, since nothing can remove it but losing the record, which is itself a
# denial); for the launcher, the sequence equal to its own copy; the container of the last recorded start equal to the
# receipt's container (CNAME); and the receipt's inputs known (CNAME in the launcher's scheme, SCRATCH, DOCKER), so the
# shared rp_lib.sh reads (wd_get turns a failed read into an empty value) cannot turn a loss into "absent". The records
# are read once each; no read error becomes an empty value (no || true on these reads).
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
  grep -qavE "^none $CREATE_TS session\$|^(pending|resolved|unresolved) $CREATE_TS (helper|companion|memory) m0e(2b)?_[0-9]+_[0-9]+\$" <<< "$f" && return 1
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
HARD_END=$(( START + LAUNCH_WINDOW + 960 ))   # v17's formula; ev1: LAUNCH_WINDOW 990, so launch + 1950
(( HARD_END_ARG > 0 && HARD_END_ARG < HARD_END )) && HARD_END=$HARD_END_ARG
STAGE_END=$(( HARD_END - 120 ))
COMP_END=$(( START + COMP_SECTION ))
(( COMP_END > STAGE_END )) && COMP_END=$STAGE_END
WD_STATE="$(mktemp /tmp/m0e_wd_XXXXXX)"
echo "CREATE_STATE=none" >> "$WD_STATE"; CREATE_SEQ="none "   # v22: "no start yet", recorded before the watchdog is forked
watchdog $$ "$(proc_start $$)" "$WD_STATE" > /dev/null 2>&1 < /dev/null &
WD_PID=$!
WD_START="$(proc_start "$WD_PID")"
disown "$WD_PID" 2>/dev/null || true
stop_watchdog() { signal_bound TERM "$WD_PID" "$WD_START"; rm -f "$WD_STATE" "$WD_STATE.log" 2>/dev/null || true; }
trap stop_watchdog EXIT
date -u
echo "[ev1] repo=$REPO image=$IMAGE companion end $(date -u -d "@$COMP_END" +%H:%M:%S), stage end $(date -u -d "@$STAGE_END" +%H:%M:%S) hard end $(date -u -d "@$HARD_END" +%H:%M:%S) UTC"

# ------------------------------------------------------------------------------------------ 0. pins, GPU
bounded 120 md5sum -c --quiet "$M0E/PINS_ev1.md5" || { echo "[ev1] PIN MISMATCH: an input differs from $M0E/PINS_ev1.md5" >&2; exit 2; }
echo "[ev1] pins OK ($(wc -l < "$M0E/PINS_ev1.md5") files; PREREG_ev1.md sealed)"
command -v nvidia-smi >/dev/null || { echo "[ev1] missing: nvidia-smi" >&2; exit 2; }
GPU="$(bounded 30 nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1)"
[[ "$GPU" == *H200* ]] || { echo "[ev1] not an H200: $GPU" >&2; exit 2; }
echo "[ev1] gpu: $GPU"
((MODE_CHECK)) && exit 0

# ------------------------------------------------------------------------------------------ 1. host preflight
for c in docker flock timeout mktemp md5sum sha256sum df python3 find pgrep git; do command -v "$c" >/dev/null || { echo "[ev1] missing: $c" >&2; exit 2; }; done
DOCKER=(docker)
bounded 30 docker info >/dev/null 2>&1 || DOCKER=(sudo -n docker)
bounded 30 "${DOCKER[@]}" info >/dev/null || { echo "[ev1] docker not usable" >&2; exit 2; }
echo "DOCKER=${DOCKER[*]}" >> "$WD_STATE"
FREE_GB=$(df -BG --output=avail /var/tmp | tail -1 | tr -dc 0-9)
((FREE_GB >= WEIGHT_FREE_GB)) || { echo "[ev1] only ${FREE_GB} GB free on /var/tmp (the weight scratch needs ${WEIGHT_FREE_GB} GB)" >&2; exit 2; }
mkdir -p h200/results 2>/dev/null || true
probe="$(mktemp -d "$REPO/h200/results/.m0e_probe_XXXXXX" 2>/dev/null)" || probe=""
if [[ -z "$probe" || ( -e h200/results/.gpu.lock && ! -w h200/results/.gpu.lock ) ]]; then
  if ((FIX)); then
    bounded 20 sudo -n chown "$(id -u):$(id -g)" h200/results
    [[ -e h200/results/.gpu.lock ]] && bounded 20 sudo -n chown "$(id -u):$(id -g)" h200/results/.gpu.lock
    probe="$(mktemp -d "$REPO/h200/results/.m0e_probe_XXXXXX")"
  else
    echo "[ev1] h200/results or its .gpu.lock not writable by $(id -un); rerun with --fix-perms" >&2; exit 2
  fi
fi
rmdir "$probe"

# ------------------------------------------------------------------------------------------ 2. results, trees, scratch
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
RESULTS="$(mktemp -d "$REPO/h200/results/m0e_${STAMP}_XXXXXX")"     # a fresh directory every run, never reused
[[ -z "$(ls -A "$RESULTS")" ]] || { echo "[ev1] results dir not empty" >&2; exit 2; }
TROOT="$(mktemp -d /tmp/m0e_tree_XXXXXX)"          # the three trees (stock, patched, nc); the watchdog's TREE
TREE_STOCK="$TROOT/stock"; TREE="$TROOT/patched"; TREE_NC="$TROOT/nc"
SCRATCH="$(mktemp -d /var/tmp/m0e_weights_XXXXXX)"     # real weights live ONLY here
printf 'RESULTS=%s\nSCRATCH=%s\nKEEP=%s\nTREE=%s\n' "$RESULTS" "$SCRATCH" "$KEEP" "$TROOT" >> "$WD_STATE"
[[ -n "$OP" ]] && printf '%s\n' "$RESULTS" > "$OP/results_path"
# The box's own idle auto-shutdown ignores run.lock and would power the VM off in a GPU-free gap (v23's box/idle_guard.py,
# the same bytes and rules): keep its flag fresh until HARD_END, or refuse to run.
python3 -I "$M0E/box/idle_guard.py" start "$RESULTS" "$HARD_END" "$$" > "$RESULTS/idle_guard.log" 2>&1 \
  || { echo "[ev1] the idle guard could not be set: refusing to run without it" >&2; exit 2; }
trap 'rm -rf "$TROOT" "$SCRATCH" 2>/dev/null; python3 -I "$M0E/box/idle_guard.py" stop "$RESULTS" >>"$RESULTS/idle_guard.log" 2>&1; stop_watchdog' EXIT
mkdir -p "$TREE_STOCK/python" "$RESULTS/fetch" "$RESULTS/40_companion" "$RESULTS/50_memory" "$RESULTS/00_image"
C2B="m0e2b_$$_$(date +%s)"      # the companion container (v23's stage 2b name scheme); the memory container gets its own name later
CNAME="$C2B"
echo "CNAME=$CNAME" >> "$WD_STATE"
echo "none $(date -u +%Y-%m-%dT%H:%M:%SZ) session" > "$RESULTS/create_state.txt"   # v22: "no start yet", before any start
# v19: section 2a's helpers run under C2B itself, so the receipt's, the watchdog's and the session's checks of C2B cover
# them; helper_gone removes one by name and requires the daemon to list it no more before the next container may take it.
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
  [[ -n "${APPS_PID:-}" ]] && signal_bound TERM "$APPS_PID" "$APPS_START"
  local c n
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
  [[ -n "${TROOT:-}" ]] && timeout --signal=KILL "$(( $(clip 10) > 0 ? $(clip 10) : 1 ))" rm -rf "$TROOT" 2>/dev/null || true
  # rp_verify_cleanup asks the daemon about CNAME (the memory container, or the companion one if Part 2 never named one);
  # the companion container's absence is asked here too and recorded beside the receipt.
  c="$(clip 10)"
  if (( c > 0 )) && [[ -z "$(timeout --signal=KILL "$c" "${DOCKER[@]}" ps -a -q --filter "name=^${C2B}\$" 2>/dev/null)" ]]; then
    echo "absent" > "$RESULTS/40_companion/container_final.txt"
  else
    echo "PRESENT_OR_UNKNOWN" > "$RESULTS/40_companion/container_final.txt"
  fi
  if rp_verify_cleanup launcher && [[ "$(cat "$RESULTS/40_companion/container_final.txt")" == absent ]]; then CLEANUP_VERIFIED=1; else CLEANUP_VERIFIED=0; fi
  python3 -I "$M0E/box/idle_guard.py" stop "$RESULTS" >> "$RESULTS/idle_guard.log" 2>&1 || true
  return 0
}
on_signal() { echo "[ev1] signal: cleaning up (bounded)" >&2; cleanup; ((CLEANUP_VERIFIED)) && { stop_watchdog; exit 143; }; exit 6; }
on_exit() { local rc=$?; cleanup; if ((CLEANUP_VERIFIED)); then stop_watchdog; exit "$rc"; fi; exit 6; }
trap on_signal INT TERM
trap on_exit EXIT
chmod 0755 "$TROOT"

# ------------------------------------------------------------------------------------------ 2a. the image and the trees
# The judge image by digest must be PRESENT (no pull in ev1: it is on the VM since v17's runs; absent = exit 2). Then, as
# v23: its identity, no token variable in its environment, a container running as this user can write the results dir,
# and the base tree from its own package, cut to 297e54fd's files and md5-checked (the STOCK tree). Then the patched tree
# (the v2c patch, manifest/tree_m0e.md5), the NC tree (the patched tree + manifest/nc_mutation.diff, manifest/nc_tree.md5)
# and the companion tests in both (manifest/companion_tests.md5). Any failure: exit 2 before any GPU work.
D0="$RESULTS/00_image"
img_ok() {  # the pinned digest is among the image's repo digests and its Id is its config (classic store) or its index
  bounded "$IMG_INSPECT" "${DOCKER[@]}" image inspect --format '{{.Id}} {{json .RepoDigests}}' "$IMAGE" > "$D0/inspect_$1.txt" 2> "$D0/inspect_$1.err" || return 1
  local id dig; read -r id dig < "$D0/inspect_$1.txt"
  [[ "$id" == "$IMAGE_CONFIG" || "$id" == "$IMAGE_INDEX" ]] && [[ "$dig" == *"\"lmsysorg/sglang@$IMAGE_INDEX\""* ]]
}
img_ok before || { echo "absent or not the pinned digest: no pull in ev1" > "$D0/pull.txt"; echo "[ev1] the pinned image is not present (00_image/inspect_before.txt): no pull in ev1" >&2; exit 2; }
echo "present" > "$D0/pull.txt"
bounded "$IMG_INSPECT" "${DOCKER[@]}" image inspect --format '{{json .Config.Env}}' "$IMAGE" > "$D0/env.json" \
  || { echo "[ev1] cannot read the image's environment" >&2; exit 2; }
python3 -I -c 'import json, sys
e = dict(x.split("=", 1) for x in (json.load(open(sys.argv[1])) or []) if "=" in x)
bad = sum(1 for k in e if ("TOKEN" in k.upper() or "API_KEY" in k.upper()) and k.upper().startswith(("HF_", "HUGGINGFACE", "HUGGING_FACE")))
print(json.dumps({"token_variable_present": bad > 0, "presence_only": True}))
sys.exit(1 if bad else 0)' "$D0/env.json" > "$D0/token_audit.json" || { echo "[ev1] TOKEN_PRESENCE_REFUSED: the image sets a token variable" >&2; exit 2; }
rm -f "$D0/env.json"
run_helper "$C2B" "$IMG_WRITE" "$D0/write_test.log" -v "$D0:$D0" -- \
  bash -c 'set -eu; touch "$1/write_test"; rm "$1/write_test"; echo CONTAINER_RESULTS_WRITABLE' bash "$D0" \
  && grep -qx CONTAINER_RESULTS_WRITABLE "$D0/write_test.log" || { echo "[ev1] a container cannot write the results dir" >&2; exit 2; }
run_helper "$C2B" "$IMG_TREE" "$D0/tree_copy.log" -v "$TREE_STOCK:$TREE_STOCK" -- \
  cp -r "$IMAGE_SRC" "$TREE_STOCK/python/" || { echo "[ev1] cannot copy the image's package" >&2; exit 2; }
find "$TREE_STOCK/python/sglang" -name __pycache__ -prune -o \( -type f -o -type l \) -print | sed "s#^$TREE_STOCK/##" | LC_ALL=C sort > "$RESULTS/tree_files_copied.txt"
LC_ALL=C comm -23 "$RESULTS/tree_files_copied.txt" "$M0E/manifest/297e54fd_files.txt" > "$RESULTS/tree_files_removed.txt"
while read -r f; do rm -f "$TREE_STOCK/$f"; done < "$RESULTS/tree_files_removed.txt"
while IFS=$'\t' read -r f target; do [[ -L "$TREE_STOCK/$f" && "$(readlink "$TREE_STOCK/$f")" == "$target" ]] || { rm -rf "$TREE_STOCK/$f"; ln -s "$target" "$TREE_STOCK/$f"; }; done < "$M0E/manifest/297e54fd_symlinks.tsv"
find "$TREE_STOCK/python/sglang" -name __pycache__ -prune -o \( -type f -o -type l \) -print | sed "s#^$TREE_STOCK/##" | LC_ALL=C sort > "$RESULTS/tree_files_before_patch.txt"
cmp -s "$RESULTS/tree_files_before_patch.txt" "$M0E/manifest/297e54fd_files.txt" \
  || { echo "[ev1] the base tree's file list is not 297e54fd's (manifest/297e54fd_files.txt)" >&2; exit 2; }
( cd "$TREE_STOCK" && bounded "$IMG_TREE_MD5" md5sum -c --quiet "$REPO/$M0E/manifest/base_297e54fd.md5" ) || { echo "[ev1] the base tree differs from 297e54fd" >&2; exit 2; }
cp -a "$TREE_STOCK" "$TREE"
( cd "$TREE" && bounded 60 git apply --whitespace=error-all "$REPO/$M0E/patch.diff" ) || { echo "[ev1] the v2c patch does not apply to the base" >&2; exit 2; }
( cd "$TREE" && bounded 60 md5sum -c --quiet "$REPO/$M0E/manifest/tree_m0e.md5" ) || { echo "[ev1] the patched tree differs from manifest/tree_m0e.md5" >&2; exit 2; }
cp -a "$TREE" "$TREE_NC"
( cd "$TREE_NC" && bounded 60 git apply --whitespace=error-all "$REPO/$M0E/manifest/nc_mutation.diff" ) || { echo "[ev1] the NC mutation does not apply" >&2; exit 2; }
( cd "$TREE_NC" && bounded 60 md5sum -c --quiet "$REPO/$M0E/manifest/nc_tree.md5" ) || { echo "[ev1] the NC tree differs from manifest/nc_tree.md5" >&2; exit 2; }
for t in "$TREE" "$TREE_NC"; do
  cp -r "$M0E/companion/test" "$t/test"
  ( cd "$t" && bounded 60 md5sum -c --quiet "$REPO/$M0E/manifest/companion_tests.md5" ) || { echo "[ev1] the companion tests differ from manifest/companion_tests.md5" >&2; exit 2; }
done
( cd "$TREE_STOCK" && bounded 60 md5sum -c --quiet "$REPO/$M0E/manifest/base_297e54fd.md5" ) || { echo "[ev1] the stock tree changed" >&2; exit 2; }
chmod -R a+rX "$TROOT"
cp "$M0E/manifest/tree_m0e.md5" "$RESULTS/tree_m0e.md5"
cp "$M0E/manifest/companion_tests.md5" "$RESULTS/companion_tests.md5"
echo "[m0e] image and base tree ready $(date -u +%H:%M:%S)"
{
  echo "utc=$STAMP"; echo "host=$(hostname)"; echo "user=$(id -un)"; echo "gpu=$GPU"
  echo "image=$(bounded 30 "${DOCKER[@]}" image inspect -f '{{.Id}}' "$IMAGE")"
  echo "scratch=$SCRATCH"; echo "tree=$TROOT"; echo "start_epoch=$START"; echo "comp_end_epoch=$COMP_END"; echo "stage_end_epoch=$STAGE_END"
  echo "hard_end_epoch=$HARD_END"; echo "launch_window_s=$LAUNCH_WINDOW"; echo "container_2b=$C2B"; echo "watchdog_pid=$WD_PID"; echo "watchdog_start=$WD_START"
} > "$RESULTS/batch_env.txt"
cp "$M0E/PINS_ev1.md5" "$RESULTS/PINS_ev1.md5"
md5sum "$M0E/patch.diff" | awk '{print $1}' > "$RESULTS/patch_md5.txt"
echo "[ev1] results=$RESULTS"
exec 9>>"$REPO/h200/results/.gpu.lock"
flock -w 60 9 || { echo "[ev1] the GPU lock is held by another job: refusing to share the GPU" >&2; exit 2; }
# The fetch (host, pinned hfrange.py; v23's flags) from here on, so it overlaps Part 1; the host NVML samplers (report).
( set +e; python3 -I "$RPB/box/hfrange.py" fetch --plan "$M0E/manifest/fetch_plan_ev1.json" --manifest "$RPB/manifest/PINNED_MANIFEST.json" \
    --scratch "$SCRATCH" --state-dir "$RESULTS/fetch" --cap-bytes "$FETCH_CAP_BYTES" --deadline-epoch $(( STAGE_END - 300 )) --workers 8 --rps 6 \
    > "$RESULTS/fetch/fetcher.log" 2>&1; echo $? > "$RESULTS/fetch/fetcher.exitcode" ) &
echo "[ev1] fetcher started"
timeout --signal=TERM "$(( HARD_END - $(date +%s) ))" nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu \
  --format=csv,noheader -lms 500 > "$RESULTS/nvml_memory.csv" 2>&1 &
NVML_PID=$!; NVML_START="$(proc_start "$NVML_PID")"
timeout --signal=TERM "$(( HARD_END - $(date +%s) ))" nvidia-smi --query-compute-apps=timestamp,pid,used_memory \
  --format=csv,noheader -lms 500 > "$RESULTS/nvml_apps.csv" 2>&1 &
APPS_PID=$!; APPS_START="$(proc_start "$APPS_PID")"

# ------------------------------------------------------------------------------------------ 3. Part 1: the companion tests
DC="$RESULTS/40_companion"
c_comp() { local s; s="$(clip "$1" "$COMP_END")"; shift; (( s > 0 )) || return 124; timeout --signal=KILL "$s" "$@"; }
cap_until() {  # NOMINAL END -> min(nominal, END - now - 30), 0 when < 60 s remain (rp_lib.sh cap_for with this part's end)
  local left=$(( $2 - $(rp_now) - 30 ))
  if (( left < 60 )); then echo 0; elif (( left < $1 )); then echo "$left"; else echo "$1"; fi
}
XC=("${DOCKER[@]}" exec "$C2B")

comp_setup() {
  local rc
  echo "[ev1] companion: setup $(date -u +%H:%M:%S)"
  echo "$C2B" > "$DC/container_name.txt"
  c_comp 20 python3 -I "$M0E/box/stage2b_handoff.py" snapshot --out "$DC/host_before.json" --docker "${DOCKER[*]}" --container "$C2B" \
    --scratch "$SCRATCH/companion" > /dev/null 2>&1 || true
  set +e
  create_run "companion $C2B" c_comp "$COMP_RUN" "${DOCKER[@]}" run -d --pull=never --name "$C2B" --gpus all --ipc=host \
    -v "$REPO:$REPO:ro" -v "$RESULTS:$RESULTS" -v "$TROOT:$TROOT:ro" -e PYTHONDONTWRITEBYTECODE=1 -w "$REPO" \
    "$IMAGE" sleep infinity > "$DC/container_id.txt" 2> "$DC/container_run.err"
  rc=$?; echo "$rc" > "$DC/container_run.rc"; ((rc == 0)) || { set -e; return 1; }
  # identity, read inside the container from each tree: the package path and the assembled CUDA (sha256)
  c_comp "$COMP_ID" "${XC[@]}" env PYTHONPATH="$TREE/python" python3 -c "import sglang, hashlib, sglang.srt.layers.moe.muse_spark_wgs.build as b; \
print(sglang.__file__); print(hashlib.sha256(b.cuda_source().encode()).hexdigest())" > "$DC/identity_patched.txt" 2> "$DC/identity_patched.err"
  rc=$?; set -e
  ((rc == 0)) && [[ "$(sed -n 1p "$DC/identity_patched.txt")" == "$TREE/python/sglang/__init__.py" ]] || return 1
  sed -n 2p "$DC/identity_patched.txt" > "$RESULTS/cuda_sha256.txt"
  [[ "$(cat "$RESULTS/cuda_sha256.txt")" == "$CUDA_SHA" ]] || return 1
  set +e
  c_comp "$COMP_ID" "${XC[@]}" env PYTHONPATH="$TREE_NC/python" python3 -c "import sglang, hashlib, sglang.srt.layers.moe.muse_spark_wgs.build as b; \
print(sglang.__file__); print(hashlib.sha256(b.cuda_source().encode()).hexdigest())" > "$DC/identity_nc.txt" 2> "$DC/identity_nc.err"
  rc=$?; set -e
  ((rc == 0)) && [[ "$(sed -n 1p "$DC/identity_nc.txt")" == "$TREE_NC/python/sglang/__init__.py" ]] || return 1
  sed -n 2p "$DC/identity_nc.txt" > "$RESULTS/nc_cuda_sha256.txt"
  [[ "$(cat "$RESULTS/nc_cuda_sha256.txt")" == "$NC_CUDA_SHA" ]]
}

comp_run() {  # NAME: one pytest run in the companion container (TERM cap inside, KILL outside), inside COMP_END
  local n="$1" nominal w env=() args=() cap rc
  case "$n" in
    cpu) nominal=$COMP_CPU; w="$TREE"; env=(CUDA_VISIBLE_DEVICES= PYTHONPATH="$TREE/python"); args=("${COMP_CPU_ARGS[@]}") ;;
    gpu) nominal=$COMP_GPU; w="$TREE"; env=(CUDA_VISIBLE_DEVICES=0 PYTHONPATH="$TREE/python" TORCH_EXTENSIONS_DIR=/tmp/ev1_ext_gpu); args=("${COMP_GPU_ARGS[@]}") ;;
    nc) nominal=$COMP_NC; w="$TREE_NC"; env=(CUDA_VISIBLE_DEVICES=0 PYTHONPATH="$TREE_NC/python" TORCH_EXTENSIONS_DIR=/tmp/ev1_ext_nc); args=("${COMP_NC_ARGS[@]}") ;;
  esac
  mkdir -p "$DC/$n"
  cap="$(cap_until "$nominal" "$COMP_END")"
  if (( cap == 0 )); then echo "skipped: no time left before the companion end" > "$DC/$n/skipped"; echo "[ev1] companion $n: skipped"; return 0; fi
  echo "$cap" > "$DC/$n/cap"
  echo "[ev1] companion $n: cap ${cap}s, start $(date -u +%H:%M:%S)"
  set +e
  timeout --signal=KILL $(( cap + 25 )) "${DOCKER[@]}" exec -w "$w" "$C2B" env "${env[@]}" timeout --signal=TERM --kill-after=15s "${cap}s" \
    python3 -m pytest -v -p no:cacheprovider --junitxml="$DC/$n/${n}_companion.xml" "${args[@]}" > "$DC/$n/$n.log" 2>&1
  rc=$?
  set -e
  echo "$rc" > "$DC/$n/exitcode"
  if (( rc == 124 || rc == 137 )); then c_comp 10 "${XC[@]}" pkill -9 -f wgs_build_child >/dev/null 2>&1 || true; fi
  echo "[ev1] companion $n: exit $rc, end $(date -u +%H:%M:%S)"
  return 0
}

comp_not_run() { echo "not run: the companion container or its identity checks failed (40_companion/)" > "$DC/not_run"; echo "[ev1] companion: $(cat "$DC/not_run")"; }

comp_teardown() {  # the companion container removed by name and verified gone (helper_gone), recorded
  echo "[ev1] companion: teardown $(date -u +%H:%M:%S)"
  c_comp 20 "${XC[@]}" chown -R "$(id -u):$(id -g)" "$DC" >/dev/null 2>&1 || true
  if helper_gone "$C2B"; then echo "gone" > "$DC/container_rm.txt"; else echo "NOT_VERIFIED_GONE" > "$DC/container_rm.txt"; fi
  return 0
}

# ------------------------------------------------------------------------------------------ 4. Part 2: memory accounting
DM="$RESULTS/50_memory"
mem_not_run() {
  echo "not run: the handoff checks refused (50_memory/handoff.json): the companion container or GPU memory was not clean" > "$DM/not_run"
  echo "[ev1] memory: $(cat "$DM/not_run")"
}

mem_handoff_ok() {  # before naming the memory container: the companion container gone, no server, GPU idle (host view)
  bounded 60 python3 -I "$M0E/box/stage2b_handoff.py" check --out "$DM/handoff.json" --docker "${DOCKER[*]}" \
    --container "$C2B" --scratch "$SCRATCH/companion" --before "$DC/host_before.json" --require-clean > "$DM/handoff.log" 2>&1
}

mem_run() {
  echo "mem_start_epoch=$(date +%s)" >> "$RESULTS/batch_env.txt"
  echo "[ev1] memory: start $(date -u +%H:%M:%S), stage end $(date -u -d "@$STAGE_END" +%H:%M:%S)"
  CNAME="m0e_$$_$(date +%s)"
  echo "CNAME=$CNAME" >> "$WD_STATE"
  echo "container=$CNAME" >> "$RESULTS/batch_env.txt"
  create_run "memory $CNAME" bounded 120 "${DOCKER[@]}" run -d --pull=never --name "$CNAME" --gpus all --ipc=host \
    -v "$REPO:$REPO:ro" -v "$RESULTS:$RESULTS" -v "$TROOT:$TROOT:ro" -v "$SCRATCH:$SCRATCH:ro" -w "$REPO" \
    -e RP_SCRATCH="$SCRATCH" -e RP_FETCH_DIR="$RESULTS/fetch" -e PYTHONDONTWRITEBYTECODE=1 \
    "$IMAGE" sleep infinity > "$RESULTS/container_id.txt"
  EXEC=("${DOCKER[@]}" exec "$CNAME")
  bounded 30 "${EXEC[@]}" bash -c "touch '$DM/.container_probe' && rm '$DM/.container_probe'" \
    || { echo "[ev1] the memory container cannot write the results dir" >&2; exit 2; }
  mem_arm stock "$TREE_STOCK" "$MEM_STOCK"
  mem_arm patched "$TREE" "$MEM_PATCHED"
  stop_fetcher
  echo "[ev1] fetcher: $(tail -1 "$RESULTS/fetch/fetcher.log" 2>/dev/null | cut -c1-240)"
}

mem_arm() {  # ARM TREE NOMINAL_CAP_S: one fresh process (TERM cap inside, KILL outside), clipped to STAGE_END
  local arm="$1" t="$2" cap rc
  mkdir -p "$DM/$arm/run"
  bounded 15 nvidia-smi --query-gpu=memory.used --format=csv,noheader > "$DM/$arm/gpu_before.txt" 2>&1 || true
  cap="$(cap_for "$3")"
  if (( cap == 0 )); then echo "skipped: no time left before the stage end" > "$DM/$arm/skipped"; echo "[ev1] memory $arm: skipped"; return 0; fi
  echo "$cap" > "$DM/$arm/cap"
  echo "[ev1] memory $arm: cap ${cap}s, start $(date -u +%H:%M:%S)"
  set +e
  timeout --signal=KILL $(( cap + 25 )) "${EXEC[@]}" env PYTHONPATH="$t/python" TORCH_EXTENSIONS_DIR="/tmp/ev1_ext_mem_$arm" \
    timeout --signal=TERM --kill-after=15s "${cap}s" python3 -u "$M0E/box/ev1_mem.py" --arm "$arm" --out "$DM/$arm/run" \
    --budget-s $(( cap - 30 )) > "$DM/$arm/$arm.log" 2>&1
  rc=$?
  set -e
  echo "$rc" > "$DM/$arm/exitcode"
  if (( rc == 124 || rc == 137 )); then bounded 10 "${EXEC[@]}" pkill -9 -f wgs_build_child >/dev/null 2>&1 || true; fi
  bounded 15 nvidia-smi --query-gpu=memory.used --format=csv,noheader > "$DM/$arm/gpu_after.txt" 2>&1 || true
  echo "[ev1] memory $arm: exit $rc, end $(date -u +%H:%M:%S) | $(tail -1 "$DM/$arm/$arm.log" 2>/dev/null | cut -c1-200)"
  return 0
}

# ------------------------------------------------------------------------------------------ 5. cleanup, verdicts (host, stdlib)
final_cleanup() {
  cleanup
  trap - EXIT INT TERM
  ((CLEANUP_VERIFIED)) && stop_watchdog
  return 0
}

final_verdicts() {
  local vrc
  set +e
  bounded 60 python3 -I "$M0E/box/ev1_companion.py" --results "$RESULTS" --write > "$RESULTS/companion_verdict.log" 2>&1
  bounded 60 python3 -I "$M0E/box/ev1_mem_score.py" --results "$RESULTS" --write > "$RESULTS/memory_score.log" 2>&1
  bounded 30 python3 -I "$M0E/box/ev1_summary.py" --results "$RESULTS" 2>&1 | tee "$RESULTS/summary.log"
  vrc=${PIPESTATUS[0]}
  set -e
  date -u
  echo "[ev1] results=$RESULTS job_exit=$vrc cleanup_verified=$CLEANUP_VERIFIED elapsed $(( $(date +%s) - START )) s"
  if ((CLEANUP_VERIFIED == 0)); then
    echo "[ev1] CLEANUP NOT VERIFIED: $(cat "$RESULTS/cleanup_receipt.json" 2>/dev/null): check the VM's containers and weight scratch NOW (exit 6)" >&2
    exit 6
  fi
  exit "$vrc"
}

flow_main
