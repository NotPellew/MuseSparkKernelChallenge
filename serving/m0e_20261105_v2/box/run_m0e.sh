#!/usr/bin/env bash
# M0e v2 box smoke test on ONE H200 (PREREG_m0e.md). Normally started detached by box/detached.sh; directly:
#   bash serving/m0e_20261105_v2/box/run_m0e.sh [--fix-perms] [--image IMAGE] [--op-dir DIR] [--hard-end-epoch E] [--mode-check]
# No VM, price, git-repository or okc action. Derived from serving/m0_20261104_gate/box/run_gate.sh (round 3, run on the box
# 2026-11-04): same preflight, pinned rp_lib.sh (clip / bounded / cap_for, identity-bound signals, watchdog,
# rp_verify_cleanup) and pinned hfrange.py fetcher; HARD_END = launch + 16 min, stages end by STAGE_END = HARD_END - 120 s.
# Stages: 01_warm (beside the download; full production admission + real hook on a synthetic layer) -> 10_part_a (only after a
# clean warm-up) -> scorer part-a (frozen, hashed bounds bound to this patch and CUDA) -> 20_part_b (only if Part A separated;
# refuses an artifact whose hash differs) -> cleanup -> scorer final. A bounded NVML memory sampler runs throughout.
# --hard-end-epoch (from the operator session) lowers HARD_END so the launcher always ends before the session's poll limit.
# Numerics only: no A/A, balanced order, P4 clock gate or nsys pass (no timing claim; PREREG_m0e.md section 6).
# Exit: m0e_score.py final's code (0 PASS smoke, 1 FAIL, 3 INCOMPLETE, 4 fetch failed closed, 5 NOT SEPARABLE, 7 INVALID);
# 2 preflight refused; 143 signal; 6 cleanup NOT verified (check the VM for the container and /var/tmp/m0e_weights_* first).
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
M0E="serving/m0e_20261105_v2"
RPB="serving/m0_20261104_realprobe"
IMAGE=lmsysorg/sglang:dev-muse-spark-open
FIX=0
KEEP=0
MODE_CHECK=0
OP=""
HARD_END_ARG=0
while (($#)); do
  case "$1" in
    --image) IMAGE="$2"; shift 2 ;;
    --fix-perms) FIX=1; shift ;;
    --op-dir) OP="$2"; shift 2 ;;
    --hard-end-epoch) HARD_END_ARG="$2"; shift 2 ;;
    --mode-check) MODE_CHECK=1; shift ;;
    -h|--help) sed -n '2,10p' "$0"; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done
cd "$REPO"
[[ "$(md5sum "$RPB/box/rp_lib.sh" | awk '{print $1}')" == 229f9acb3c148d20e43a1de9ca89ea99 ]] || { echo "[m0e] rp_lib.sh pin mismatch" >&2; exit 2; }
# shellcheck source=../../m0_20261104_realprobe/box/rp_lib.sh
source "$RPB/box/rp_lib.sh"
START=$(date +%s)
HARD_END=$(( START + 960 ))
(( HARD_END_ARG > 0 && HARD_END_ARG < HARD_END )) && HARD_END=$HARD_END_ARG
STAGE_END=$(( HARD_END - 120 ))
WD_STATE="$(mktemp /tmp/m0e_wd_XXXXXX)"
watchdog $$ "$(proc_start $$)" "$WD_STATE" > /dev/null 2>&1 < /dev/null &
WD_PID=$!
WD_START="$(proc_start "$WD_PID")"
disown "$WD_PID" 2>/dev/null || true
stop_watchdog() { signal_bound TERM "$WD_PID" "$WD_START"; rm -f "$WD_STATE" "$WD_STATE.log" 2>/dev/null || true; }
trap stop_watchdog EXIT
date -u
echo "[m0e] repo=$REPO image=$IMAGE stage end $(date -u -d "@$STAGE_END" +%H:%M:%S) hard end $(date -u -d "@$HARD_END" +%H:%M:%S) UTC"

# ------------------------------------------------------------------------------------------ 0. pins, GPU
bounded 120 md5sum -c --quiet "$M0E/PINS_m0e.md5" || { echo "[m0e] PIN MISMATCH: an input differs from $M0E/PINS_m0e.md5" >&2; exit 2; }
echo "[m0e] pins OK ($(wc -l < "$M0E/PINS_m0e.md5") files; PREREG_m0e.md sealed)"
bounded 180 md5sum -c --quiet "$RPB/manifest/sglang_base_tree.md5" \
  || { echo "[m0e] serving/sglang/python differs from the pinned a55ab7d5 base" >&2; exit 2; }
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
bounded 30 "${DOCKER[@]}" image inspect "$IMAGE" >/dev/null || { echo "[m0e] image $IMAGE absent (never pulled here)" >&2; exit 2; }
FREE_GB=$(df -BG --output=avail /var/tmp | tail -1 | tr -dc 0-9)
((FREE_GB >= 25)) || { echo "[m0e] only ${FREE_GB} GB free on /var/tmp (the weight scratch needs 25)" >&2; exit 2; }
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
SCRATCH="$(mktemp -d /var/tmp/m0e_weights_XXXXXX)"     # real weights live ONLY here, outside the repo and the results
printf 'RESULTS=%s\nSCRATCH=%s\nKEEP=%s\nTREE=%s\n' "$RESULTS" "$SCRATCH" "$KEEP" "$TREE" >> "$WD_STATE"
[[ -n "$OP" ]] && printf '%s\n' "$RESULTS" > "$OP/results_path"
trap 'rm -rf "$TREE" "$SCRATCH" 2>/dev/null; stop_watchdog' EXIT
mkdir -p "$TREE/python" "$RESULTS/fetch"
bounded 120 cp -r serving/sglang/python/sglang "$TREE/python/"
( cd "$TREE" && bounded 60 git apply --whitespace=error-all "$REPO/$M0E/patch.diff" ) || { echo "[m0e] the M0e patch does not apply to the base" >&2; exit 2; }
( cd "$TREE" && bounded 60 md5sum -c --quiet "$REPO/$M0E/manifest/tree_m0e.md5" ) || { echo "[m0e] the patched tree differs from manifest/tree_m0e.md5" >&2; exit 2; }
cp "$M0E/manifest/tree_m0e.md5" "$RESULTS/tree_m0e.md5"
CNAME="m0e_$$_$(date +%s)"
echo "CNAME=$CNAME" >> "$WD_STATE"
stop_fetcher() {
  local pid="" st="" n
  read -r pid st < "$RESULTS/fetch/fetcher.pid" 2>/dev/null || true
  signal_bound TERM "$pid" "$st"
  n="$(clip 30)"
  for _ in $(seq 1 "$n"); do same_proc "$pid" "$st" || break; sleep 1; done
  signal_bound KILL "$pid" "$st"
  same_proc "$pid" "$st" || rm -f "$RESULTS/fetch/fetcher.pid" 2>/dev/null || true
}
CLEANUP_VERIFIED=0
cleanup() {  # idempotent, each step clipped to HARD_END: scratch first, container removed by name, then rp_verify_cleanup
  trap - EXIT
  stop_fetcher
  [[ -n "${NVML_PID:-}" ]] && signal_bound TERM "$NVML_PID" "$NVML_START"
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
on_signal() { echo "[m0e] signal: cleaning up (bounded)" >&2; cleanup; ((CLEANUP_VERIFIED)) && { stop_watchdog; exit 143; }; exit 6; }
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
cp "$M0E/PINS_m0e.md5" "$RESULTS/PINS_m0e.md5"
md5sum "$M0E/patch.diff" | awk '{print $1}' > "$RESULTS/patch_md5.txt"
echo "[m0e] results=$RESULTS"

# ------------------------------------------------------------------------------------------ 3. GPU lock, fetcher, container
exec 9>>"$REPO/h200/results/.gpu.lock"
flock -w 60 9 || { echo "[m0e] the GPU lock is held by another job: refusing to share the GPU" >&2; exit 2; }
( set +e; python3 -I "$RPB/box/hfrange.py" fetch --plan "$M0E/manifest/fetch_plan.json" --manifest "$RPB/manifest/PINNED_MANIFEST.json" \
    --scratch "$SCRATCH" --state-dir "$RESULTS/fetch" --cap-bytes 25000000000 --deadline-epoch $(( STAGE_END - 300 )) --workers 8 --rps 6 \
    > "$RESULTS/fetch/fetcher.log" 2>&1; echo $? > "$RESULTS/fetch/fetcher.exitcode" ) &
echo "[m0e] fetcher started"
# NVML memory sampler (report; the scorer requires it): 500 ms, bounded by HARD_END, identity-bound stop at cleanup.
timeout --signal=TERM "$(( HARD_END - $(date +%s) ))" nvidia-smi --query-gpu=timestamp,memory.used,memory.total,utilization.gpu \
  --format=csv,noheader -lms 500 > "$RESULTS/nvml_memory.csv" 2>&1 &
NVML_PID=$!; NVML_START="$(proc_start "$NVML_PID")"
bounded 120 "${DOCKER[@]}" run -d --pull=never --name "$CNAME" --gpus all --ipc=host \
  -v "$REPO:$REPO:ro" -v "$RESULTS:$RESULTS" -v "$TREE:$TREE:ro" -v "$SCRATCH:$SCRATCH:ro" -w "$REPO" \
  -e PYTHONPATH="$TREE/python" -e RP_SCRATCH="$SCRATCH" -e RP_FETCH_DIR="$RESULTS/fetch" \
  "$IMAGE" sleep infinity > "$RESULTS/container_id.txt"
EXEC=("${DOCKER[@]}" exec "$CNAME")
bounded 30 "${EXEC[@]}" bash -c "touch '$RESULTS/.container_probe' && rm '$RESULTS/.container_probe'" \
  || { echo "[m0e] the container cannot write the results dir" >&2; exit 2; }
bounded 30 "${EXEC[@]}" python3 -c "import sglang.srt.layers.moe.muse_spark_wgs.build as b, hashlib; \
print(hashlib.sha256(b.cuda_source().encode()).hexdigest())" > "$RESULTS/cuda_sha256.txt"
[[ "$(cat "$RESULTS/cuda_sha256.txt")" == 2db4a3d21f1749b30023520bc98abe5d71ad13d96af195c54c8279e9a94ec527 ]] \
  || { echo "[m0e] the container's assembled CUDA is not M0d's" >&2; exit 2; }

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
  if (( rc == 124 || rc == 137 )); then bounded 10 "${EXEC[@]}" pkill -9 -f msfm_build_child >/dev/null 2>&1 || true; fi
  echo "[m0e] stage $name: exit $rc, end $(date -u +%H:%M:%S)"
  return 0
}

# ------------------------------------------------------------------------------------------ 4. warm-up, Part A, Part B
m0e_stage 01_warm 420 warm 30
set +e
bounded 30 python3 -I "$M0E/box/m0e_score.py" warm --results "$RESULTS" > "$RESULTS/01_warm/score.log" 2>&1
wrc=$?
set -e
arc=3
if (( wrc == 0 )); then
  m0e_stage 10_part_a 240 part_a 25
  set +e
  bounded 60 python3 -I "$M0E/box/m0e_score.py" part-a --results "$RESULTS" > "$RESULTS/10_part_a/score.log" 2>&1
  arc=$?
  set -e
else
  echo "[m0e] warm-up not clean (scorer exit $wrc): Part A and Part B do not run"
  mkdir -p "$RESULTS/10_part_a"; echo "skipped: warm-up scorer exit $wrc" > "$RESULTS/10_part_a/skipped"
fi
echo "[m0e] part A scorer exit $arc: $(tail -1 "$RESULTS/10_part_a/score.log")"
if (( arc == 0 )); then
  m0e_stage 20_part_b 420 part_b 25 --bounds "$RESULTS/10_part_a/small_bounds.json" --bounds-sha256 "$(cat "$RESULTS/10_part_a/small_bounds.sha256")"
else
  mkdir -p "$RESULTS/20_part_b"; echo "skipped: part A scorer exit $arc (no separable, valid small-build bounds)" > "$RESULTS/20_part_b/skipped"
fi
stop_fetcher
echo "[m0e] fetcher: $(tail -1 "$RESULTS/fetch/fetcher.log" 2>/dev/null | cut -c1-240)"

# ------------------------------------------------------------------------------------------ 5. cleanup, verdict (host, stdlib)
cleanup
trap - EXIT INT TERM
((CLEANUP_VERIFIED)) && stop_watchdog
set +e
bounded 60 python3 -I "$M0E/box/m0e_score.py" final --results "$RESULTS" 2>&1 | tee "$RESULTS/summary.log"
src=${PIPESTATUS[0]}
set -e
date -u
echo "[m0e] results=$RESULTS summary_exit=$src cleanup_verified=$CLEANUP_VERIFIED elapsed $(( $(date +%s) - START )) s"
if ((CLEANUP_VERIFIED == 0)); then
  echo "[m0e] CLEANUP NOT VERIFIED: $(cat "$RESULTS/cleanup_receipt.json" 2>/dev/null): check the VM's container and weight scratch NOW (exit 6)" >&2
  exit 6
fi
exit "$src"
