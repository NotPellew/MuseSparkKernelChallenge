#!/usr/bin/env bash
# M0d real-weight probe on ONE H200 (README.md, PREREG.md). Run ON the already-started H200 host, in the synced repo:
#   bash serving/m0_20261104_realprobe/box/run_realprobe.sh [--fix-perms] [--image IMAGE] [--keep-scratch] [--mode-check]
# No VM, price, release, git or okc action. Order (decision value): Q5 build -> Q1 -> Q3 -> Q2 -> Q4, each stage in the
# SAME long-lived judge-default container (root, image defaults; no TORCH_EXTENSIONS_DIR / HOME / TRITON_CACHE_DIR /
# MAX_JOBS), so later stages reuse the Q5 build and the stock JIT exactly as a judge rank would. Every stage has a hard cap
# inside the container and outside it; every stage saves its JSON after each item. The real weights are range-read by
# the host-side fetcher (box/hfrange.py, no token, every request oid-checked against the pinned OFFICIAL manifest) into a
# fresh scratch dir outside the repo and the results; the scratch is deleted at the end (--keep-scratch keeps it ON THE
# VM). Exit: rp_summary.py's code (0 no blocker, complete; 3 incomplete; 4 fetch failed closed; 1 BLOCKER); 2 preflight.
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
HARD_END=$(( START + 2280 ))          # 38 min after launch: every stage cap is clipped to this (README "Time budget")
date -u
echo "[rp] repo=$REPO image=$IMAGE hard end $(date -u -d "@$HARD_END" +%H:%M:%S) UTC"

# ------------------------------------------------------------------------------------------ 0. pins, mode
md5sum -c --quiet "$PROBE/PINS.md5" || { echo "[rp] PIN MISMATCH: an input differs from $PROBE/PINS.md5" >&2; exit 2; }
echo "[rp] pins OK ($(wc -l < "$PROBE/PINS.md5") files)"
md5sum -c --quiet "$PROBE/manifest/sglang_base_tree.md5" \
  || { echo "[rp] serving/sglang/python differs from the pinned a55ab7d5 base (manifest/sglang_base_tree.md5)" >&2; exit 2; }
echo "[rp] SGLang base tree OK ($(wc -l < "$PROBE/manifest/sglang_base_tree.md5") files)"
command -v nvidia-smi >/dev/null || { echo "[rp] missing: nvidia-smi" >&2; exit 2; }
GPU="$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1)"
NGPU="$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)"
[[ "$GPU" == *H200* ]] || { echo "[rp] not an H200: $GPU" >&2; exit 2; }
echo "[rp] gpu: $GPU (visible: $NGPU)"
((MODE_CHECK)) && exit 0

# ------------------------------------------------------------------------------------------ 1. host preflight
for c in docker nvidia-smi flock timeout mktemp md5sum df python3 find; do command -v "$c" >/dev/null || { echo "[rp] missing: $c" >&2; exit 2; }; done
DOCKER=(docker)
docker info >/dev/null 2>&1 || DOCKER=(sudo -n docker)
"${DOCKER[@]}" info >/dev/null || { echo "[rp] docker not usable" >&2; exit 2; }
"${DOCKER[@]}" image inspect "$IMAGE" >/dev/null || { echo "[rp] image $IMAGE absent (never pulled here)" >&2; exit 2; }
for fs in "$REPO" /tmp; do
  FREE_GB=$(df -BG --output=avail "$fs" | tail -1 | tr -dc 0-9)
  ((FREE_GB >= 5)) || { echo "[rp] only ${FREE_GB} GB free on $fs (need 5)" >&2; exit 2; }
done
FREE_GB=$(df -BG --output=avail /var/tmp | tail -1 | tr -dc 0-9)
((FREE_GB >= 45)) || { echo "[rp] only ${FREE_GB} GB free on /var/tmp (the weight scratch needs 45)" >&2; exit 2; }
[[ -f serving/sglang/python/sglang/srt/environ.py ]] || { echo "[rp] serving/sglang tree missing" >&2; exit 2; }
mkdir -p h200/results 2>/dev/null || true
probe="$(mktemp -d "$REPO/h200/results/.rp_probe_XXXXXX" 2>/dev/null)" || probe=""
if [[ -z "$probe" || ( -e h200/results/.gpu.lock && ! -w h200/results/.gpu.lock ) ]]; then
  if ((FIX)); then   # the 11-02 fix: exactly these two NON-recursive chowns
    sudo -n chown "$(id -u):$(id -g)" h200/results
    [[ -e h200/results/.gpu.lock ]] && sudo -n chown "$(id -u):$(id -g)" h200/results/.gpu.lock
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
cp -r serving/sglang/python/sglang "$TREE/python/"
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
stop_fetcher() {  # SIGTERM to the fetcher process itself (its pid file), up to 60 s for it to stop between blocks, then KILL
  local pid
  pid="$(cat "$RESULTS/fetch/fetcher.pid" 2>/dev/null || true)"
  [[ -n "$pid" ]] && kill -TERM "$pid" 2>/dev/null || true
  for _ in $(seq 1 60); do [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null || break; sleep 1; done
  [[ -n "$pid" ]] && kill -KILL "$pid" 2>/dev/null || true
  [[ -n "$FETCH_PID" ]] && wait "$FETCH_PID" 2>/dev/null || true
  FETCH_PID=""
}
cleanup() {
  p4_stop 2>/dev/null || true
  stop_fetcher
  if [[ -n "$("${DOCKER[@]}" ps -q --filter "name=^${CNAME}$" 2>/dev/null)" ]]; then
    "${DOCKER[@]}" exec "$CNAME" chown -R "$(id -u):$(id -g)" "$RESULTS" 2>/dev/null || true
    "${DOCKER[@]}" rm -f "$CNAME" >/dev/null 2>&1 || true
  fi
  [[ -n "$(find "$RESULTS" -not -user "$(id -u)" -print -quit 2>/dev/null)" ]] && sudo -n chown -R "$(id -u):$(id -g)" "$RESULTS" 2>/dev/null || true
  if ((KEEP == 0)) && [[ -n "$SCRATCH" && -d "$SCRATCH" ]]; then
    du -sb "$SCRATCH" 2>/dev/null | awk '{print "scratch_bytes_before_delete=" $1}' > "$RESULTS/scratch_removed.txt" || true
    rm -rf "$SCRATCH" 2>/dev/null || sudo -n rm -rf "$SCRATCH" 2>/dev/null || true
    [[ -e "$SCRATCH" ]] && echo "scratch_removed=NO ($SCRATCH)" >> "$RESULTS/scratch_removed.txt" || echo "scratch_removed=yes" >> "$RESULTS/scratch_removed.txt"
  fi
  rm -rf "$TREE" 2>/dev/null || sudo -n rm -rf "$TREE" 2>/dev/null || true
}
trap cleanup EXIT INT TERM
{
  echo "utc=$STAMP"; echo "host=$(hostname)"; echo "user=$(id -un)"; echo "gpu=$GPU"; echo "gpus_visible=$NGPU"
  echo "image=$("${DOCKER[@]}" image inspect -f '{{.Id}}' "$IMAGE")"
  echo "image_repo_digests=$("${DOCKER[@]}" image inspect -f '{{json .RepoDigests}}' "$IMAGE")"
  echo "scratch=$SCRATCH"; echo "tree=$TREE"; echo "hard_end_epoch=$HARD_END"; echo "container=$CNAME"
  echo "docker_run=--gpus all --ipc=host (no --user, no HOME / TORCH_EXTENSIONS_DIR / TRITON_CACHE_DIR / MAX_JOBS)"
} > "$RESULTS/batch_env.txt"
"${DOCKER[@]}" image inspect -f '{{json .Config}}' "$IMAGE" > "$RESULTS/image_config.json" || true
cp "$PROBE/PINS.md5" "$RESULTS/PINS.md5"
echo "[rp] results=$RESULTS scratch=$SCRATCH"

# ------------------------------------------------------------------------------------------ 3. GPU lock, fetcher, container
exec 9>>"$REPO/h200/results/.gpu.lock"
flock -w 120 9 || { echo "[rp] the GPU lock is held by another job for 120 s: refusing to share the GPU" >&2; exit 2; }
( set +e; python3 -I "$PROBE/box/hfrange.py" fetch --plan "$PROBE/manifest/fetch_plan.json" --manifest "$PROBE/manifest/PINNED_MANIFEST.json" \
    --scratch "$SCRATCH" --state-dir "$RESULTS/fetch" --cap-bytes 35000000000 --deadline-epoch $(( HARD_END - 420 )) --workers 8 --rps 6 \
    > "$RESULTS/fetch/fetcher.log" 2>&1; echo $? > "$RESULTS/fetch/fetcher.exitcode" ) &
FETCH_PID=$!
echo "[rp] fetcher started (pid $FETCH_PID)"
"${DOCKER[@]}" run -d --pull=never --name "$CNAME" --gpus all --ipc=host \
  -v "$REPO:$REPO:ro" -v "$RESULTS:$RESULTS" -v "$TREE:$TREE:ro" -v "$SCRATCH:$SCRATCH:ro" -w "$REPO" \
  -e PYTHONPATH="$TREE/python" -e RP_SCRATCH="$SCRATCH" -e RP_FETCH_DIR="$RESULTS/fetch" \
  "$IMAGE" sleep infinity > "$RESULTS/container_id.txt"
EXEC=("${DOCKER[@]}" exec "$CNAME")
"${EXEC[@]}" bash -c 'id; echo HOME=$HOME; echo TORCH_EXTENSIONS_DIR=${TORCH_EXTENSIONS_DIR-unset}; echo MAX_JOBS=${MAX_JOBS-unset};
  echo TRITON_CACHE_DIR=${TRITON_CACHE_DIR-unset}; nproc; python3 -c "import torch; print(torch.__version__, torch.version.cuda)"' \
  > "$RESULTS/container_env.txt" 2>&1 || true
"${EXEC[@]}" bash -c "touch '$RESULTS/.container_probe' && rm '$RESULTS/.container_probe'" \
  || { echo "[rp] the container cannot write the results dir" >&2; exit 2; }
# ------------------------------------------------------------------------------------------ 4. stages (decision order)
# nominal caps (s): q5build 420 + q1 660 + q3 540 + q2 180 + q4 360 = 2,160 s = 36 min, each clipped to the hard end
run_stage 01_q5build q5build 420 60
mkdir -p "$RESULTS/01b_stockwarm/run"
( set +e; timeout --signal=KILL 660 "${EXEC[@]}" timeout --signal=TERM --kill-after=20s 600s python3 -u "$PROBE/box/realprobe.py" stockwarm \
    --out "$RESULTS/01b_stockwarm/run" > "$RESULTS/01b_stockwarm/stockwarm.log" 2>&1; echo $? > "$RESULTS/01b_stockwarm/exitcode" ) &
SW_PID=$!
run_stage 02_q1 q1 660 60
run_stage 03_q3 q3 540 60
stop_fetcher      # Q2 uses whatever the fetcher delivered by now
echo "[rp] fetcher stopped: $(tail -1 "$RESULTS/fetch/fetcher.log" 2>/dev/null | cut -c1-240)"
run_stage 04_q2 q2 180 30
run_stage 05_q4 q4 360 40
wait "$SW_PID" 2>/dev/null || true
"${EXEC[@]}" bash -c 'test -f /tmp/realprobe_q5_marker && find / -xdev -newer /tmp/realprobe_q5_marker -type f -not -path "/proc/*" -not -path "/sys/*" | head -2000' \
  > "$RESULTS/container_writes_after_q5.txt" 2>&1 || true
"${EXEC[@]}" bash -c 'du -sb /root/.cache/* 2>/dev/null; ls -la /root/.cache/torch_extensions/*/ 2>/dev/null | head -50' > "$RESULTS/container_caches.txt" 2>&1 || true

# ------------------------------------------------------------------------------------------ 5. summary (no torch, host)
cleanup
trap - EXIT INT TERM
set +e
python3 -I "$PROBE/box/rp_summary.py" --results "$RESULTS" 2>&1 | tee "$RESULTS/summary.log"
src=${PIPESTATUS[0]}
set -e
date -u
echo "[rp] results=$RESULTS summary_exit=$src elapsed $(( $(date +%s) - START )) s"
exit "$src"
