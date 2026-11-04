#!/usr/bin/env bash
# M0d real-weight probe on ONE H200, ROUND 2 (README.md, PREREG_v2.md). Run ON the already-started H200 host, in the synced repo:
#   bash serving/m0_20261104_realprobe/box/run_realprobe.sh [--fix-perms] [--image IMAGE] [--keep-scratch] [--mode-check]
# No VM, price, release, git or okc action. Order (decision value): Q5 build -> Q1 -> Q3 -> Q2 -> Q4 -> the report-only
# non-root control, each stage in the SAME long-lived judge-default container (root, image defaults; no
# TORCH_EXTENSIONS_DIR / HOME / TRITON_CACHE_DIR / MAX_JOBS), so later stages reuse the Q5 build and the stock JIT as a
# judge rank would. Round 2 (Sol RP-S3, T3 decision 3): HARD_END (38 min after launch) is a REAL deadline: stages end by
# STAGE_END = HARD_END - 150 s, every Docker / cleanup / summary step is clipped to HARD_END, and an independent watchdog
# TERMs the launcher at STAGE_END and KILLs it (plus fetcher, container, scratch) at HARD_END - 15 s. The operator's
# own fuse stays the outer guard. Exit: rp_summary.py's code (0 complete, no blocker; 3 incomplete; 4 fetch failed
# closed; 5 invalid evidence; 1 BLOCKER); 2 preflight refused; 143 stopped by the watchdog / a signal.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
PROBE="serving/m0_20261104_realprobe"
IMAGE=lmsysorg/sglang:dev-muse-spark-open
FIX=0
KEEP=0
MODE_CHECK=0
while (($#)); do
  case "$1" in
    --image) IMAGE="$2"; shift 2 ;;
    --fix-perms) FIX=1; shift ;;
    --keep-scratch) KEEP=1; shift ;;
    --mode-check) MODE_CHECK=1; shift ;;
    -h|--help) sed -n '2,12p' "$0"; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done
cd "$REPO"
# shellcheck source=rp_lib.sh
source "$PROBE/box/rp_lib.sh"
START=$(date +%s)
HARD_END=$(( START + 2280 ))          # 38 min after launch: NOTHING of this launcher runs past it (README "Time budget")
STAGE_END=$(( HARD_END - 150 ))       # the cleanup reserve: chown, container removal, scratch deletion, summary
date -u
echo "[rp] repo=$REPO image=$IMAGE stage end $(date -u -d "@$STAGE_END" +%H:%M:%S) hard end $(date -u -d "@$HARD_END" +%H:%M:%S) UTC"

# ------------------------------------------------------------------------------------------ 0. pins, mode
bounded 120 md5sum -c --quiet "$PROBE/PINS_v2.md5" || { echo "[rp] PIN MISMATCH: an input differs from $PROBE/PINS_v2.md5" >&2; exit 2; }
echo "[rp] pins OK ($(wc -l < "$PROBE/PINS_v2.md5") files; PREREG_v2.md sealed)"
bounded 180 md5sum -c --quiet "$PROBE/manifest/sglang_base_tree.md5" \
  || { echo "[rp] serving/sglang/python differs from the pinned a55ab7d5 base (manifest/sglang_base_tree.md5)" >&2; exit 2; }
echo "[rp] SGLang base tree OK ($(wc -l < "$PROBE/manifest/sglang_base_tree.md5") files)"
command -v nvidia-smi >/dev/null || { echo "[rp] missing: nvidia-smi" >&2; exit 2; }
GPU="$(bounded 30 nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1)"
NGPU="$(bounded 30 nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)"
[[ "$GPU" == *H200* ]] || { echo "[rp] not an H200: $GPU" >&2; exit 2; }
echo "[rp] gpu: $GPU (visible: $NGPU)"
((MODE_CHECK)) && exit 0

# ------------------------------------------------------------------------------------------ 1. host preflight
for c in docker nvidia-smi flock timeout mktemp md5sum df python3 find pgrep; do command -v "$c" >/dev/null || { echo "[rp] missing: $c" >&2; exit 2; }; done
DOCKER=(docker)
bounded 30 docker info >/dev/null 2>&1 || DOCKER=(sudo -n docker)
bounded 30 "${DOCKER[@]}" info >/dev/null || { echo "[rp] docker not usable" >&2; exit 2; }
bounded 30 "${DOCKER[@]}" image inspect "$IMAGE" >/dev/null || { echo "[rp] image $IMAGE absent (never pulled here)" >&2; exit 2; }
for fs in "$REPO" /tmp; do
  FREE_GB=$(df -BG --output=avail "$fs" | tail -1 | tr -dc 0-9)
  ((FREE_GB >= 5)) || { echo "[rp] only ${FREE_GB} GB free on $fs (need 5)" >&2; exit 2; }
done
FREE_GB=$(df -BG --output=avail /var/tmp | tail -1 | tr -dc 0-9)
((FREE_GB >= 50)) || { echo "[rp] only ${FREE_GB} GB free on /var/tmp (the weight scratch needs 50)" >&2; exit 2; }
[[ -f serving/sglang/python/sglang/srt/environ.py ]] || { echo "[rp] serving/sglang tree missing" >&2; exit 2; }
mkdir -p h200/results 2>/dev/null || true
probe="$(mktemp -d "$REPO/h200/results/.rp_probe_XXXXXX" 2>/dev/null)" || probe=""
if [[ -z "$probe" || ( -e h200/results/.gpu.lock && ! -w h200/results/.gpu.lock ) ]]; then
  if ((FIX)); then   # the 11-02 fix: exactly these two NON-recursive chowns
    bounded 20 sudo -n chown "$(id -u):$(id -g)" h200/results
    [[ -e h200/results/.gpu.lock ]] && bounded 20 sudo -n chown "$(id -u):$(id -g)" h200/results/.gpu.lock
    probe="$(mktemp -d "$REPO/h200/results/.rp_probe_XXXXXX")"
  else
    echo "[rp] h200/results or its .gpu.lock not writable by $(id -un); rerun with --fix-perms" >&2; exit 2
  fi
fi
rmdir "$probe"

# ------------------------------------------------------------------------------------------ 2. fresh results, tree, scratch
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
RESULTS="$(mktemp -d "$REPO/h200/results/realprobe_${STAMP}_XXXXXX")"
TREE="$(mktemp -d /tmp/rp_tree_XXXXXX)"
SCRATCH="$(mktemp -d /var/tmp/rp_weights_XXXXXX)"     # outside the repo and the results: real weights live ONLY here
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
  || { echo "[rp] the tree's overlay files differ from the frozen M0d files" >&2; exit 2; }
CNAME="rp_$$_$(date +%s)"
FETCH_PID=""
SW_PID=""
WD_PID=""
stop_fetcher() {  # SIGTERM to the fetcher process itself (its pid file), up to 30 s (clipped) to stop between blocks, then KILL
  local pid
  pid="$(cat "$RESULTS/fetch/fetcher.pid" 2>/dev/null || true)"
  [[ -n "$pid" ]] && kill -TERM "$pid" 2>/dev/null || true
  local n
  n="$(clip 30)"
  for _ in $(seq 1 "$n"); do [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null || break; sleep 1; done
  [[ -n "$pid" ]] && kill -KILL "$pid" 2>/dev/null || true
  FETCH_PID=""
}
cleanup() {  # idempotent; every step clipped to HARD_END (skipped when no time is left); the weight scratch goes FIRST
  trap - EXIT
  p4_stop 2>/dev/null || true
  stop_fetcher
  if ((KEEP == 0)) && [[ -n "$SCRATCH" && -d "$SCRATCH" ]]; then
    du -sb "$SCRATCH" 2>/dev/null | awk '{print "scratch_bytes_before_delete=" $1}' > "$RESULTS/scratch_removed.txt" || true
    local c3
    c3="$(clip 40)"; (( c3 > 0 )) && { timeout --signal=KILL "$c3" rm -rf "$SCRATCH" 2>/dev/null || timeout --signal=KILL "$(clip 10)" sudo -n rm -rf "$SCRATCH" 2>/dev/null || true; }
    [[ -e "$SCRATCH" ]] && echo "scratch_removed=NO ($SCRATCH)" >> "$RESULTS/scratch_removed.txt" || echo "scratch_removed=yes" >> "$RESULTS/scratch_removed.txt"
  fi
  if [[ "$(clip 1)" != 0 && -n "$(timeout --signal=KILL "$(clip 10)" "${DOCKER[@]}" ps -q --filter "name=^${CNAME}$" 2>/dev/null || true)" ]]; then
    local c
    c="$(clip 20)"; (( c > 0 )) && timeout --signal=KILL "$c" "${DOCKER[@]}" exec "$CNAME" chown -R "$(id -u):$(id -g)" "$RESULTS" 2>/dev/null || true
    c="$(clip 20)"; (( c > 0 )) && timeout --signal=KILL "$c" "${DOCKER[@]}" rm -f "$CNAME" >/dev/null 2>&1 || true
  fi
  if [[ -n "$(find "$RESULTS" -not -user "$(id -u)" -print -quit 2>/dev/null)" ]]; then
    local c2
    c2="$(clip 15)"; (( c2 > 0 )) && timeout --signal=KILL "$c2" sudo -n chown -R "$(id -u):$(id -g)" "$RESULTS" 2>/dev/null || true
  fi
  [[ -n "$TREE" ]] && timeout --signal=KILL "$(( $(clip 10) > 0 ? $(clip 10) : 1 ))" rm -rf "$TREE" 2>/dev/null || true
  touch "$RESULTS/.cleanup_done" 2>/dev/null || true
  return 0
}
# cleanup's time source (rp_lib.sh defines it; kept here too so the function is self-contained when extracted, as Sol's
# RP-S3 fixture does): min(nominal, HARD_END - now - 2), 0 when nothing is left
type clip >/dev/null 2>&1 || clip() { local n="$1" l; l=$(( ${2:-$HARD_END} - $(date +%s) - 2 )); if (( l < 1 )); then echo 0; elif (( l < n )); then echo "$l"; else echo "$n"; fi; }
trap cleanup EXIT INT TERM
on_signal() { echo "[rp] signal: cleaning up (bounded) and exiting 143" >&2; cleanup; exit 143; }
trap on_signal INT TERM
trap cleanup EXIT
chmod 0755 "$TREE"
watchdog $$ > /dev/null 2>&1 < /dev/null &
WD_PID=$!
disown "$WD_PID" 2>/dev/null || true
{
  echo "utc=$STAMP"; echo "host=$(hostname)"; echo "user=$(id -un)"; echo "uid=$(id -u)"; echo "gpu=$GPU"; echo "gpus_visible=$NGPU"
  echo "image=$(bounded 30 "${DOCKER[@]}" image inspect -f '{{.Id}}' "$IMAGE")"
  echo "image_repo_digests=$(bounded 30 "${DOCKER[@]}" image inspect -f '{{json .RepoDigests}}' "$IMAGE")"
  echo "scratch=$SCRATCH"; echo "tree=$TREE"; echo "start_epoch=$START"; echo "stage_end_epoch=$STAGE_END"; echo "hard_end_epoch=$HARD_END"
  echo "container=$CNAME"; echo "watchdog_pid=$WD_PID"
  echo "docker_run=--gpus all --ipc=host (no --user, no HOME / TORCH_EXTENSIONS_DIR / TRITON_CACHE_DIR / MAX_JOBS)"
} > "$RESULTS/batch_env.txt"
bounded 30 "${DOCKER[@]}" image inspect -f '{{json .Config}}' "$IMAGE" > "$RESULTS/image_config.json" || true
cp "$PROBE/PINS_v2.md5" "$RESULTS/PINS_v2.md5"
echo "[rp] results=$RESULTS scratch=$SCRATCH"

# ------------------------------------------------------------------------------------------ 3. GPU lock, fetcher, container
exec 9>>"$REPO/h200/results/.gpu.lock"
flock -w 120 9 || { echo "[rp] the GPU lock is held by another job for 120 s: refusing to share the GPU" >&2; exit 2; }
( set +e; python3 -I "$PROBE/box/hfrange.py" fetch --plan "$PROBE/manifest/fetch_plan.json" --manifest "$PROBE/manifest/PINNED_MANIFEST.json" \
    --scratch "$SCRATCH" --state-dir "$RESULTS/fetch" --cap-bytes 45000000000 --deadline-epoch $(( STAGE_END - 600 )) --workers 8 --rps 6 \
    > "$RESULTS/fetch/fetcher.log" 2>&1; echo $? > "$RESULTS/fetch/fetcher.exitcode" ) &
FETCH_PID=$!
echo "[rp] fetcher started (pid $FETCH_PID)"
bounded 120 "${DOCKER[@]}" run -d --pull=never --name "$CNAME" --gpus all --ipc=host \
  -v "$REPO:$REPO:ro" -v "$RESULTS:$RESULTS" -v "$TREE:$TREE:ro" -v "$SCRATCH:$SCRATCH:ro" -w "$REPO" \
  -e PYTHONPATH="$TREE/python" -e RP_SCRATCH="$SCRATCH" -e RP_FETCH_DIR="$RESULTS/fetch" \
  "$IMAGE" sleep infinity > "$RESULTS/container_id.txt"
EXEC=("${DOCKER[@]}" exec "$CNAME")
EXEC_NR=("${DOCKER[@]}" exec --user "$(id -u):$(id -g)" -e HOME=/nonexistent "$CNAME")   # the report-only non-root control
bounded 60 "${EXEC[@]}" bash -c 'id; echo HOME=$HOME; echo TORCH_EXTENSIONS_DIR=${TORCH_EXTENSIONS_DIR-unset}; echo MAX_JOBS=${MAX_JOBS-unset};
  echo TRITON_CACHE_DIR=${TRITON_CACHE_DIR-unset}; nproc; free -g | head -2; python3 -c "import torch; print(torch.__version__, torch.version.cuda)"' \
  > "$RESULTS/container_env.txt" 2>&1 || true
bounded 30 "${EXEC[@]}" bash -c "touch '$RESULTS/.container_probe' && rm '$RESULTS/.container_probe'" \
  || { echo "[rp] the container cannot write the results dir" >&2; exit 2; }

# ------------------------------------------------------------------------------------------ 4. stages (decision order)
# nominal caps (s): q5build 420 + q1 660 + q3 540 + q2 180 + q4 360 + q5nonroot 120 = 2,280 s; all clipped to STAGE_END
run_stage 01_q5build q5build 420 60
mkdir -p "$RESULTS/01b_stockwarm/run"
SWCAP="$(cap_for 600)"
if (( SWCAP > 0 )); then
  ( set +e; timeout --signal=KILL $(( SWCAP + 25 )) "${EXEC[@]}" timeout --signal=TERM --kill-after=15s "${SWCAP}s" python3 -u "$PROBE/box/realprobe.py" \
      stockwarm --out "$RESULTS/01b_stockwarm/run" > "$RESULTS/01b_stockwarm/stockwarm.log" 2>&1; echo $? > "$RESULTS/01b_stockwarm/exitcode" ) &
  SW_PID=$!
else
  echo "skipped: no time left" > "$RESULTS/01b_stockwarm.skipped"
fi
run_stage 02_q1 q1 660 60
run_stage 03_q3 q3 540 60
stop_fetcher      # Q2 uses whatever the fetcher delivered by now
echo "[rp] fetcher stopped: $(tail -1 "$RESULTS/fetch/fetcher.log" 2>/dev/null | cut -c1-240)"
run_stage 04_q2 q2 180 30
run_stage 05_q4 q4 360 40
if [[ -n "$SW_PID" ]]; then   # stock warm-up: bounded by its own caps; never waited for past STAGE_END
  while kill -0 "$SW_PID" 2>/dev/null && (( $(rp_now) < STAGE_END )); do sleep 2; done
  kill -0 "$SW_PID" 2>/dev/null && { kill -KILL "$SW_PID" 2>/dev/null || true; echo 137 > "$RESULTS/01b_stockwarm/exitcode"; }
fi
run_stage 06_q5nonroot q5nonroot 120 20
bounded 30 "${EXEC[@]}" bash -c 'test -f /tmp/realprobe_q5_marker && find / -xdev -newer /tmp/realprobe_q5_marker -type f -not -path "/proc/*" -not -path "/sys/*" | head -2000' \
  > "$RESULTS/container_writes_after_q5.txt" 2>&1 || true
bounded 20 "${EXEC[@]}" bash -c 'du -sb /root/.cache/* 2>/dev/null; ls -la /root/.cache/torch_extensions/*/ 2>/dev/null | head -50' > "$RESULTS/container_caches.txt" 2>&1 || true

# ------------------------------------------------------------------------------------------ 5. cleanup, summary (no torch, host)
cleanup
trap - EXIT INT TERM
kill "$WD_PID" 2>/dev/null || true
set +e
bounded 60 python3 -I "$PROBE/box/rp_summary.py" --results "$RESULTS" 2>&1 | tee "$RESULTS/summary.log"
src=${PIPESTATUS[0]}
set -e
date -u
echo "[rp] results=$RESULTS summary_exit=$src elapsed $(( $(date +%s) - START )) s (hard end $(( HARD_END - $(date +%s) )) s away)"
exit "$src"
