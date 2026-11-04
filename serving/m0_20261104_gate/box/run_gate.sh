#!/usr/bin/env bash
# Gate measurement on ONE H200, ROUND 3 (README.md, PREREG_v3.md on top of v2 / v1). Normally started detached by box/detached.sh; directly:
#   bash serving/m0_20261104_gate/box/run_gate.sh [--fix-perms] [--image IMAGE] [--op-dir DIR] [--mode-check]
# No VM, price, git or okc action. Reuses serving/m0_20261104_realprobe/box/rp_lib.sh (md5-checked before it is sourced:
# clip / bounded / cap_for, identity-bound signals, rp_verify_cleanup, the watchdog) and box/hfrange.py (the checked,
# capped range fetcher) by pinned md5. HARD_END = launch + 16 min: stages end by STAGE_END = HARD_END - 120 s; every Docker /
# cleanup / summary step is clipped to HARD_END; the identity-bound watchdog is armed at the start.
# Exit: gate_summary.py's code (0 supports the fix; 1 does not support; 3 incomplete; 4 fetch failed closed); 2 preflight
# refused; 143 stopped by a signal; 6 cleanup NOT verified (check the VM for the container and /var/tmp/gate_weights_* first).
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
GATE="serving/m0_20261104_gate"
RPB="serving/m0_20261104_realprobe"
IMAGE=lmsysorg/sglang:dev-muse-spark-open
FIX=0
KEEP=0
MODE_CHECK=0
OP=""
while (($#)); do
  case "$1" in
    --image) IMAGE="$2"; shift 2 ;;
    --fix-perms) FIX=1; shift ;;
    --op-dir) OP="$2"; shift 2 ;;
    --mode-check) MODE_CHECK=1; shift ;;
    -h|--help) sed -n '2,9p' "$0"; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done
cd "$REPO"
[[ "$(md5sum "$RPB/box/rp_lib.sh" | awk '{print $1}')" == 229f9acb3c148d20e43a1de9ca89ea99 ]] || { echo "[gate] rp_lib.sh pin mismatch" >&2; exit 2; }
# shellcheck source=../../m0_20261104_realprobe/box/rp_lib.sh
source "$RPB/box/rp_lib.sh"
START=$(date +%s)
HARD_END=$(( START + 960 ))           # 16 min after launch: nothing of this launcher runs past it (README "Time")
STAGE_END=$(( HARD_END - 120 ))       # the cleanup reserve: fetcher stop, scratch deletion, container removal, verification, summary
WD_STATE="$(mktemp /tmp/gate_wd_XXXXXX)"
watchdog $$ "$(proc_start $$)" "$WD_STATE" > /dev/null 2>&1 < /dev/null &
WD_PID=$!
WD_START="$(proc_start "$WD_PID")"
disown "$WD_PID" 2>/dev/null || true
stop_watchdog() { signal_bound TERM "$WD_PID" "$WD_START"; rm -f "$WD_STATE" "$WD_STATE.log" 2>/dev/null || true; }
trap stop_watchdog EXIT
date -u
echo "[gate] repo=$REPO image=$IMAGE stage end $(date -u -d "@$STAGE_END" +%H:%M:%S) hard end $(date -u -d "@$HARD_END" +%H:%M:%S) UTC"

# ------------------------------------------------------------------------------------------ 0. pins, GPU
bounded 120 md5sum -c --quiet "$GATE/PINS_v3.md5" || { echo "[gate] PIN MISMATCH: an input differs from $GATE/PINS_v3.md5" >&2; exit 2; }
echo "[gate] pins OK ($(wc -l < "$GATE/PINS_v3.md5") files; PREREG_v3.md sealed)"
bounded 180 md5sum -c --quiet "$RPB/manifest/sglang_base_tree.md5" \
  || { echo "[gate] serving/sglang/python differs from the pinned a55ab7d5 base" >&2; exit 2; }
command -v nvidia-smi >/dev/null || { echo "[gate] missing: nvidia-smi" >&2; exit 2; }
GPU="$(bounded 30 nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1)"
[[ "$GPU" == *H200* ]] || { echo "[gate] not an H200: $GPU" >&2; exit 2; }
echo "[gate] gpu: $GPU"
((MODE_CHECK)) && exit 0

# ------------------------------------------------------------------------------------------ 1. host preflight
for c in docker flock timeout mktemp md5sum df python3 find pgrep; do command -v "$c" >/dev/null || { echo "[gate] missing: $c" >&2; exit 2; }; done
DOCKER=(docker)
bounded 30 docker info >/dev/null 2>&1 || DOCKER=(sudo -n docker)
bounded 30 "${DOCKER[@]}" info >/dev/null || { echo "[gate] docker not usable" >&2; exit 2; }
echo "DOCKER=${DOCKER[*]}" >> "$WD_STATE"
bounded 30 "${DOCKER[@]}" image inspect "$IMAGE" >/dev/null || { echo "[gate] image $IMAGE absent (never pulled here)" >&2; exit 2; }
FREE_GB=$(df -BG --output=avail /var/tmp | tail -1 | tr -dc 0-9)
((FREE_GB >= 25)) || { echo "[gate] only ${FREE_GB} GB free on /var/tmp (the weight scratch needs 25)" >&2; exit 2; }
mkdir -p h200/results 2>/dev/null || true
probe="$(mktemp -d "$REPO/h200/results/.gate_probe_XXXXXX" 2>/dev/null)" || probe=""
if [[ -z "$probe" || ( -e h200/results/.gpu.lock && ! -w h200/results/.gpu.lock ) ]]; then
  if ((FIX)); then
    bounded 20 sudo -n chown "$(id -u):$(id -g)" h200/results
    [[ -e h200/results/.gpu.lock ]] && bounded 20 sudo -n chown "$(id -u):$(id -g)" h200/results/.gpu.lock
    probe="$(mktemp -d "$REPO/h200/results/.gate_probe_XXXXXX")"
  else
    echo "[gate] h200/results or its .gpu.lock not writable by $(id -un); rerun with --fix-perms" >&2; exit 2
  fi
fi
rmdir "$probe"

# ------------------------------------------------------------------------------------------ 2. results, tree, scratch
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
RESULTS="$(mktemp -d "$REPO/h200/results/gate_${STAMP}_XXXXXX")"
TREE="$(mktemp -d /tmp/gate_tree_XXXXXX)"
SCRATCH="$(mktemp -d /var/tmp/gate_weights_XXXXXX)"     # outside the repo and the results: real weights live ONLY here
printf 'RESULTS=%s\nSCRATCH=%s\nKEEP=%s\nTREE=%s\n' "$RESULTS" "$SCRATCH" "$KEEP" "$TREE" >> "$WD_STATE"
[[ -n "$OP" ]] && printf '%s\n' "$RESULTS" > "$OP/results_path"
trap 'rm -rf "$TREE" "$SCRATCH" 2>/dev/null; stop_watchdog' EXIT
mkdir -p "$TREE/python" "$RESULTS/fetch"
bounded 120 cp -r serving/sglang/python/sglang "$TREE/python/"
for f in python/sglang/srt/environ.py python/sglang/srt/layers/muse_spark_fp4_moe.py \
         python/sglang/srt/layers/quantization/muse_spark_nvfp4_moe.py python/sglang/srt/layers/moe/muse_spark_fast_moe.py; do
  cp "serving/m0_20261103/out_m0d/overlay/$f" "$TREE/$f"   # tree = base a55ab7d5 + the frozen M0d patch (its 4 files)
done
( cd "$TREE" && md5sum python/sglang/srt/environ.py python/sglang/srt/layers/muse_spark_fp4_moe.py \
    python/sglang/srt/layers/quantization/muse_spark_nvfp4_moe.py python/sglang/srt/layers/moe/muse_spark_fast_moe.py ) > "$RESULTS/tree_overlay.md5"
diff <(awk '{print $1}' "$RESULTS/tree_overlay.md5") <(printf '%s\n' b01e23c9fc1a3844cd43af763d3caad6 c810cff8827a4dfb220d2d8978dba7cd \
  83f62721ac62777a608bfd3918c01b5c 36e9d2b9711455b78be3d1de0f9525e4) >/dev/null \
  || { echo "[gate] the tree's overlay files differ from the frozen M0d files" >&2; exit 2; }
CNAME="gate_$$_$(date +%s)"
echo "CNAME=$CNAME" >> "$WD_STATE"
stop_fetcher() {  # identity-bound TERM to the fetcher (its "<pid> <start>" pid file), up to 30 s (clipped), then KILL
  local pid="" st="" n
  read -r pid st < "$RESULTS/fetch/fetcher.pid" 2>/dev/null || true
  signal_bound TERM "$pid" "$st"
  n="$(clip 30)"
  for _ in $(seq 1 "$n"); do same_proc "$pid" "$st" || break; sleep 1; done
  signal_bound KILL "$pid" "$st"
  same_proc "$pid" "$st" || rm -f "$RESULTS/fetch/fetcher.pid" 2>/dev/null || true
}
CLEANUP_VERIFIED=0
cleanup() {  # idempotent; each step clipped to HARD_END; the weight scratch first; the container removed BY NAME; success
  # only when the daemon and the filesystem confirm (rp_verify_cleanup -> cleanup_receipt.json, .cleanup_done)
  trap - EXIT
  stop_fetcher
  local c
  if [[ -n "${SCRATCH:-}" && -d "${SCRATCH:-}" ]]; then
    du -sb "$SCRATCH" 2>/dev/null | awk '{print "scratch_bytes_before_delete=" $1}' > "$RESULTS/scratch_removed.txt" || true
    c="$(clip 40)"; (( c > 0 )) && { timeout --signal=KILL "$c" rm -rf "$SCRATCH" 2>/dev/null || timeout --signal=KILL "$(clip 10)" sudo -n rm -rf "$SCRATCH" 2>/dev/null || true; }
    [[ -e "$SCRATCH" ]] && echo "scratch_removed=NO ($SCRATCH)" >> "$RESULTS/scratch_removed.txt" || echo "scratch_removed=yes" >> "$RESULTS/scratch_removed.txt"
  fi
  c="$(clip 20)"; (( c > 0 )) && timeout --signal=KILL "$c" "${DOCKER[@]}" exec "$CNAME" chown -R "$(id -u):$(id -g)" "$RESULTS" >/dev/null 2>&1 || true
  c="$(clip 20)"; (( c > 0 )) && timeout --signal=KILL "$c" "${DOCKER[@]}" rm -f "$CNAME" >/dev/null 2>&1 || true
  if [[ -n "$(find "$RESULTS" -not -user "$(id -u)" -print -quit 2>/dev/null)" ]]; then
    c="$(clip 15)"; (( c > 0 )) && timeout --signal=KILL "$c" sudo -n chown -R "$(id -u):$(id -g)" "$RESULTS" 2>/dev/null || true
  fi
  [[ -n "${TREE:-}" ]] && timeout --signal=KILL "$(( $(clip 10) > 0 ? $(clip 10) : 1 ))" rm -rf "$TREE" 2>/dev/null || true
  if rp_verify_cleanup launcher; then CLEANUP_VERIFIED=1; else CLEANUP_VERIFIED=0; fi
  return 0
}
on_signal() { echo "[gate] signal: cleaning up (bounded)" >&2; cleanup; ((CLEANUP_VERIFIED)) && { stop_watchdog; exit 143; }; exit 6; }
on_exit() { local rc=$?; cleanup; if ((CLEANUP_VERIFIED)); then stop_watchdog; exit "$rc"; fi; exit 6; }
trap on_signal INT TERM
trap on_exit EXIT
chmod 0755 "$TREE"
{
  echo "utc=$STAMP"; echo "host=$(hostname)"; echo "user=$(id -un)"; echo "gpu=$GPU"
  echo "image=$(bounded 30 "${DOCKER[@]}" image inspect -f '{{.Id}}' "$IMAGE")"
  echo "scratch=$SCRATCH"; echo "tree=$TREE"; echo "start_epoch=$START"; echo "stage_end_epoch=$STAGE_END"; echo "hard_end_epoch=$HARD_END"
  echo "container=$CNAME"; echo "watchdog_pid=$WD_PID"; echo "watchdog_start=$WD_START"
} > "$RESULTS/batch_env.txt"
cp "$GATE/PINS_v3.md5" "$RESULTS/PINS_v3.md5"
echo "[gate] results=$RESULTS"

# ------------------------------------------------------------------------------------------ 3. GPU lock, fetcher, container
exec 9>>"$REPO/h200/results/.gpu.lock"
flock -w 60 9 || { echo "[gate] the GPU lock is held by another job: refusing to share the GPU" >&2; exit 2; }
( set +e; python3 -I "$RPB/box/hfrange.py" fetch --plan "$GATE/manifest/fetch_plan.json" --manifest "$RPB/manifest/PINNED_MANIFEST.json" \
    --scratch "$SCRATCH" --state-dir "$RESULTS/fetch" --cap-bytes 25000000000 --deadline-epoch $(( STAGE_END - 300 )) --workers 8 --rps 6 \
    > "$RESULTS/fetch/fetcher.log" 2>&1; echo $? > "$RESULTS/fetch/fetcher.exitcode" ) &
echo "[gate] fetcher started"
bounded 120 "${DOCKER[@]}" run -d --pull=never --name "$CNAME" --gpus all --ipc=host \
  -v "$REPO:$REPO:ro" -v "$RESULTS:$RESULTS" -v "$TREE:$TREE:ro" -v "$SCRATCH:$SCRATCH:ro" -w "$REPO" \
  -e PYTHONPATH="$TREE/python" -e RP_SCRATCH="$SCRATCH" -e RP_FETCH_DIR="$RESULTS/fetch" \
  "$IMAGE" sleep infinity > "$RESULTS/container_id.txt"
EXEC=("${DOCKER[@]}" exec "$CNAME")
bounded 30 "${EXEC[@]}" bash -c "touch '$RESULTS/.container_probe' && rm '$RESULTS/.container_probe'" \
  || { echo "[gate] the container cannot write the results dir" >&2; exit 2; }

gate_stage() {  # DIR NOMINAL_CAP_S SCRIPT STAGE MARGIN_S: one stage in the container (TERM cap inside, KILL cap outside)
  local d="$1" nominal="$2" script="$3" name="$4" margin="$5" cap rc
  cap="$(cap_for "$nominal")"
  if (( cap == 0 )); then echo "skipped: no time left before the stage end" > "$RESULTS/$d.skipped"; return 0; fi
  mkdir -p "$RESULTS/$d/run"
  echo "[gate] stage $name: cap ${cap}s, start $(date -u +%H:%M:%S)"
  set +e
  timeout --signal=KILL $(( cap + 25 )) "${EXEC[@]}" timeout --signal=TERM --kill-after=15s "${cap}s" \
    python3 -u "$script" "$name" --out "$RESULTS/$d/run" --budget-s $(( cap - margin )) > "$RESULTS/$d/$name.log" 2>&1
  rc=$?
  set -e
  echo "$rc" > "$RESULTS/$d/exitcode"
  if (( rc == 124 || rc == 137 )); then bounded 10 "${EXEC[@]}" pkill -9 -f msfm_build_child >/dev/null 2>&1 || true; fi
  echo "[gate] stage $name: exit $rc, end $(date -u +%H:%M:%S)"
  return 0
}

# ------------------------------------------------------------------------------------------ 4. warm-up (beside the download), measure
( gate_stage 01_m0dwarm 360 "$GATE/box/gate_probe.py" m0dwarm 30 ) &
W1=$!; W1S="$(proc_start "$W1")"
( gate_stage 02_stockwarm 360 "$RPB/box/realprobe.py" stockwarm 30 ) &
W2=$!; W2S="$(proc_start "$W2")"
while { same_proc "$W1" "$W1S" || same_proc "$W2" "$W2S"; } && (( $(rp_now) < STAGE_END - 240 )); do sleep 2; done
for p in "$W1:$W1S" "$W2:$W2S"; do signal_bound KILL "${p%%:*}" "${p##*:}"; done
gate_stage 03_measure 900 "$GATE/box/gate_probe.py" measure 25
stop_fetcher
echo "[gate] fetcher: $(tail -1 "$RESULTS/fetch/fetcher.log" 2>/dev/null | cut -c1-240)"

# ------------------------------------------------------------------------------------------ 5. cleanup, summary (host, stdlib)
cleanup
trap - EXIT INT TERM
((CLEANUP_VERIFIED)) && stop_watchdog
set +e
bounded 60 python3 -I "$GATE/box/gate_summary.py" --results "$RESULTS" 2>&1 | tee "$RESULTS/summary.log"
src=${PIPESTATUS[0]}
set -e
date -u
echo "[gate] results=$RESULTS summary_exit=$src cleanup_verified=$CLEANUP_VERIFIED elapsed $(( $(date +%s) - START )) s"
if ((CLEANUP_VERIFIED == 0)); then
  echo "[gate] CLEANUP NOT VERIFIED: $(cat "$RESULTS/cleanup_receipt.json" 2>/dev/null): check the VM's container and weight scratch NOW (exit 6)" >&2
  exit 6
fi
exit "$src"
