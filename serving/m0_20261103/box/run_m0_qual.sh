#!/usr/bin/env bash
# M0d H200 qualification batch (serving Rank A, round 13: candidate M0d = M0c + the fixed-order stream-K merge; M0, M0b and
# M0c, the frozen fallback, are control arms only). Plain scripts (final-push rule): no
# sealed packets, and no VM, price, release or git actions. Run ON the already-started H200 host, in the synced repo:
#   bash serving/m0_20261103/box/run_m0_qual.sh [--fix-perms] [--stages 1,2,3,4,5,6] [--image IMAGE] [--as-root]
#        [--real-ckpt DIR]   (report-only real-weight scan, stage 7, outside the chain and the qualification)
# Local dry run on this PC (5070 Ti, WGS kernel stubbed, reduced sizes): serving/m0_20261103/box/local_preflight.sh.
# Stages, in decision order (each in its own container = fresh process, a hard cap inside the container, its own dir):
#   1 build (cold JIT, 8 racing ranks)   2 numerics (stock A/A first, then M0d vs stock + oracle)   3 soak (2,000 queued
#   vs synced + mixed; round 13: bit-exact)   4 timing (graph replays, 4 Arm A combinations, A/A, the M0c control) + 4b nsys
#   (separate pass)   5 controls   6 startup (60 layers; round 13: bit-exact chains at T1 / T8 / T32 / T256)
# Chain (round 8, README "Round 8"): the CORRECTNESS stages build -> numerics -> soak -> controls / startup are strict:
# a stage that is not OK (PASS) skips every later stage (<dir>.skipped). The PERFORMANCE stages timing and nsys run after
# soak when the correctness chain is OK so far, but their outcome (timing REPORT only when its per-round NVML clock rule is
# VALID at every serving bucket; nsys REPORT with its report) skips nothing: controls and startup do not depend on them.
# The summary always runs and checks every requested stage. Exit 0 only if every requested stage is OK; the 100 ms P4
# clock logs are recorded and reported, not gated (round 6).
# Round 9 (README "Round 9"): timing / nsys validate the mandatory stock capture and pool the T = 1..7 rows before any timed
# or profiled replay; timing REPORTs only with finite positive stock / M0c durations and a M0c/stock ratio at every serving
# T; nsys is OK only when `m0_box.py nsyscheck` (after `nsys stats`) finds both mandatory arms' kernels in their ranges.
# Round 10 (README "Round 10"): the mode follows the detected hardware: --local / M0_BOX_LOCAL=1 is refused on box hardware
# (H100 / H200 / GH200, compute capability 9.0) before anything is created (--mode-check prints the decision); nsys must
# hold exactly the planned ranges (every serving T x every arm); the summary re-derives the small-T records.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
BOX="serving/m0_20261103/box"
IMAGE=lmsysorg/sglang:dev-muse-spark-open
STAGES="1,2,3,4,5,6"
FIX=0
AS_ROOT=0
INJECT=""
REAL_CKPT=""
MODE_CHECK=0
LOCAL="${M0_BOX_LOCAL:-0}"
while (($#)); do
  case "$1" in
    --stages) STAGES="$2"; shift 2 ;;
    --image) IMAGE="$2"; shift 2 ;;
    --fix-perms) FIX=1; shift ;;
    --as-root) AS_ROOT=1; shift ;;
    --local) LOCAL=1; shift ;;
    --inject-fail) INJECT="$2"; shift 2 ;;   # local preflight only: these stages (comma list; or nsyscheck) report FAIL
    --real-ckpt) REAL_CKPT="$2"; shift 2 ;;  # a local Muse Spark NVFP4 checkpoint dir (model.safetensors.index.json)
    --mode-check) MODE_CHECK=1; shift ;;     # round 10: print the hardware-derived mode (or the refusal) and stop
    -h|--help) sed -n '2,22p' "$0"; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done
cd "$REPO"
date -u
echo "[m0qual] repo=$REPO local=$LOCAL stages=$STAGES image=$IMAGE inject_fail=${INJECT:-none}"
if [[ -n "$INJECT" && "$LOCAL" != 1 ]]; then echo "[m0qual] --inject-fail is a local-preflight option only" >&2; exit 2; fi
if [[ -n "$REAL_CKPT" ]]; then
  [[ -f "$REAL_CKPT/model.safetensors.index.json" ]] || { echo "[m0qual] --real-ckpt $REAL_CKPT has no model.safetensors.index.json" >&2; exit 2; }
  REAL_CKPT="$(cd "$REAL_CKPT" && pwd)"
fi

# ---------------------------------------------------------------------------------------------- 0. pins (before anything runs)
md5sum -c --quiet "$BOX/PINS.md5" || { echo "[m0qual] PIN MISMATCH: an input differs from $BOX/PINS.md5" >&2; exit 2; }
echo "[m0qual] pins OK ($(wc -l < "$BOX/PINS.md5") files)"

# ---------------------------------------------------------------------------------------------- 0b. mode (round 10)
# Sol B-R9-1: the mode follows the detected hardware, never the flag alone. Local plumbing mode (--local / M0_BOX_LOCAL=1;
# stub kernel, reduced sizes, relaxed gates) is refused on box hardware (any visible GPU named H100 / H200 / GH200, or of
# compute capability 9.0) and without a visible GPU, before anything is created; box mode needs an H200. Every stage
# process and the summary check the same again (m0_box.py mode_gate / env_check / mode_problems).
[[ "$LOCAL" == 0 || "$LOCAL" == 1 ]] || { echo "[m0qual] local mode must be 0 or 1, got '$LOCAL'" >&2; exit 2; }
command -v nvidia-smi >/dev/null || { echo "[m0qual] missing: nvidia-smi" >&2; exit 2; }
GPU="$(nvidia-smi --query-gpu=name,mig.mode.current,memory.total --format=csv,noheader | head -1)"
GPU_ALL="$(nvidia-smi --query-gpu=name --format=csv,noheader | paste -sd';' -)"
GPU_CC="$( (nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null || true) | paste -sd';' -)"
BOX_HW=0
if [[ "$GPU_ALL" == *H100* || "$GPU_ALL" == *H200* || ";$GPU_CC;" == *";9.0;"* ]]; then BOX_HW=1; fi
echo "[m0qual] gpu: $GPU (visible: ${GPU_ALL:-none}; compute capability ${GPU_CC:-unrecorded}; box hardware $BOX_HW)"
if [[ "$LOCAL" == 1 && ( "$BOX_HW" == 1 || -z "$GPU_ALL" ) ]]; then
  echo "[m0qual] REFUSED: local plumbing mode (--local / M0_BOX_LOCAL=1) needs a verified non-box GPU; this host shows" \
       "${GPU_ALL:-no GPU} (compute capability ${GPU_CC:-unrecorded}). The box runs without it." >&2
  exit 2
fi
if [[ "$LOCAL" != 1 && "$GPU" != *H200* ]]; then echo "[m0qual] not an H200 (use local_preflight.sh off-box)" >&2; exit 2; fi
MODE=box
if [[ "$LOCAL" == 1 ]]; then MODE="local plumbing"; fi
echo "[m0qual] mode: $MODE"
if ((MODE_CHECK)); then exit 0; fi

# ---------------------------------------------------------------------------------------------- 1. host preflight
for c in docker nvidia-smi flock timeout mktemp md5sum df python3; do command -v "$c" >/dev/null || { echo "[m0qual] missing: $c" >&2; exit 2; }; done
DOCKER=(docker)
docker info >/dev/null 2>&1 || DOCKER=(sudo -n docker)
"${DOCKER[@]}" info >/dev/null || { echo "[m0qual] docker not usable" >&2; exit 2; }
"${DOCKER[@]}" image inspect "$IMAGE" >/dev/null || { echo "[m0qual] image $IMAGE absent (never pulled here)" >&2; exit 2; }
# needs well under 2 GB: results (logs, JSON, an nsys report, raw timing CSV), the 84 MB tree and the build caches (/tmp)
for fs in "$REPO" /tmp; do
  FREE_GB=$(df -BG --output=avail "$fs" | tail -1 | tr -dc 0-9)
  ((FREE_GB >= 5)) || { echo "[m0qual] only ${FREE_GB} GB free on $fs (need 5)" >&2; exit 2; }
done
[[ -f serving/sglang/python/sglang/srt/environ.py ]] || { echo "[m0qual] serving/sglang tree missing" >&2; exit 2; }
mkdir -p h200/results 2>/dev/null || true
# 11-02 failure: h200/results (and its .gpu.lock) were root-owned, so mktemp failed. The approved fix was exactly these two
# NON-recursive chowns (box_swaps_20261102T154819Z/REPORT_shape11_retry.md); --fix-perms applies them, nothing else.
probe="$(mktemp -d "$REPO/h200/results/.m0qual_probe_XXXXXX" 2>/dev/null)" || probe=""
if [[ -z "$probe" || ( -e h200/results/.gpu.lock && ! -w h200/results/.gpu.lock ) ]]; then
  if ((FIX)); then
    sudo -n chown "$(id -u):$(id -g)" h200/results
    [[ -e h200/results/.gpu.lock ]] && sudo -n chown "$(id -u):$(id -g)" h200/results/.gpu.lock
    probe="$(mktemp -d "$REPO/h200/results/.m0qual_probe_XXXXXX")"
  else
    echo "[m0qual] h200/results or its .gpu.lock not writable by $(id -un). Rerun with --fix-perms (the 11-02 fix:" >&2
    echo "         sudo -n chown $(id -un):$(id -gn) h200/results h200/results/.gpu.lock; nothing recursive)." >&2
    exit 2
  fi
fi
rmdir "$probe"
echo "[m0qual] h200/results writable"

# ---------------------------------------------------------------------------------------------- 2. fresh results, tree, caches
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
RESULTS="$(mktemp -d "$REPO/h200/results/m0qual_${STAMP}_XXXXXX")"   # atomic: never shared, never reused
TREE="$(mktemp -d /tmp/m0qual_tree_XXXXXX)"
CACHE="$(mktemp -d /tmp/m0qual_cache_XXXXXX)"                       # fresh: stage 1 times COLD builds
mkdir -p "$TREE/python" "$CACHE/home" "$CACHE/torch_ext" "$CACHE/triton"
cp -r serving/sglang/python/sglang "$TREE/python/"
for f in python/sglang/srt/environ.py python/sglang/srt/layers/muse_spark_fp4_moe.py \
         python/sglang/srt/layers/quantization/muse_spark_nvfp4_moe.py python/sglang/srt/layers/moe/muse_spark_fast_moe.py; do
  cp "serving/m0_20261103/out_m0d/overlay/$f" "$TREE/$f"   # tree = base a55ab7d + patch_m0d (M0 / M0b / M0c modules: by path)
done
LOGGER=""
cleanup() {
  [[ -n "$LOGGER" ]] && kill "$LOGGER" 2>/dev/null || true
  "${DOCKER[@]}" ps -aq --filter "name=m0qual_$$_" | xargs -r "${DOCKER[@]}" rm -f >/dev/null 2>&1 || true
  rm -rf "$TREE" "$CACHE" 2>/dev/null || sudo -n rm -rf "$TREE" "$CACHE" 2>/dev/null || true
}
trap cleanup EXIT INT TERM
{
  echo "utc=$STAMP"
  echo "host=$(hostname)"
  echo "user=$(id -un)"
  echo "local=$LOCAL"
  echo "inject_fail=$INJECT"
  echo "real_ckpt=$REAL_CKPT"
  echo "gpu=$GPU"
  echo "gpu_all=$GPU_ALL"
  echo "gpu_cc=$GPU_CC"
  echo "mode=$MODE"
  echo "image=$("${DOCKER[@]}" image inspect -f '{{.Id}}' "$IMAGE")"
  echo "stages=$STAGES"
} > "$RESULTS/batch_env.txt"
cp "$BOX/PINS.md5" "$RESULTS/PINS.md5"
echo "[m0qual] results=$RESULTS"

REASON=clocks_event_reasons.active
nvidia-smi --query-gpu=$REASON --format=csv,noheader >/dev/null 2>&1 || REASON=clocks_throttle_reasons.active
p4_start() {  # P4: 100 ms log; validity is judged by dev/research/timing_table/tools/p4_validity.py in the summary
  nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,$REASON,utilization.gpu,power.draw --format=csv,noheader -lms 100 \
    > "$1" 2>&1 & LOGGER=$!
}
p4_stop() { [[ -n "$LOGGER" ]] && kill "$LOGGER" 2>/dev/null || true; wait "$LOGGER" 2>/dev/null || true; LOGGER=""; }

MEM=()
JOBS=2
# Containers run as the host user, so nothing root-owned lands in h200/results (the 11-02 failure mode); every path a
# container writes (results, HOME, Triton / torch-extension caches) is a host-user directory. --as-root is the fallback.
USERARG=(--user "$(id -u):$(id -g)")
((AS_ROOT)) && USERARG=()
if [[ "$LOCAL" == 1 ]]; then MEM=(--memory=12g --memory-swap=12g); JOBS=1; fi
REALMNT=()
[[ -n "$REAL_CKPT" ]] && REALMNT=(-v "$REAL_CKPT:$REAL_CKPT:ro" -e M0_REAL_CKPT="$REAL_CKPT")
run_container() {  # NAME CAP_S -- command...
  local name="$1" cap="$2"; shift 3
  local launch=("${DOCKER[@]}" run --rm --pull=never --name "m0qual_$$_$name" --gpus all --ipc=host --ulimit memlock=-1 "${MEM[@]}" "${USERARG[@]}"
    -v "$REPO:$REPO" -v "$TREE:$TREE:ro" -v "$CACHE:$CACHE" "${REALMNT[@]}" -w "$REPO"
    -e PYTHONPATH="$TREE/python" -e HOME="$CACHE/home" -e TORCH_EXTENSIONS_DIR="$CACHE/torch_ext"
    -e TRITON_CACHE_DIR="$CACHE/triton" -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONUNBUFFERED=1 -e MAX_JOBS="$JOBS"
    -e M0_BOX_LOCAL="$LOCAL" -e M0_BOX_FORCE_FAIL="$INJECT" "$IMAGE" timeout --signal=TERM --kill-after=30s "${cap}s" "$@")
  printf '%q ' "${launch[@]}" > "$RESULTS/$name.command"; printf '\n' >> "$RESULTS/$name.command"
  bash h200/gpu.sh "${launch[@]}"
}

# container write probe (the 11-02 lesson: prove the container can create and remove a file in the results dir)
# plus a tiny C++ + CUDA load_inline build as this user (the build path the stub never exercises off-box)
cat > "$RESULTS/probe_build.py" <<'PY'
import torch
from torch.utils.cpp_extension import load_inline
major, minor = torch.cuda.get_device_capability()
arch = f"{major}{minor}" + ("a" if major == 9 else "")
src = "__global__ void k(int* p) { p[0] = 7; }\nvoid run(torch::Tensor t) { k<<<1, 1>>>((int*)t.data_ptr()); }\n"
m = load_inline(name="m0qual_probe_build", cpp_sources="void run(torch::Tensor t);", cuda_sources="#include <torch/extension.h>\n" + src,
                functions=["run"], extra_cuda_cflags=["-O1", f"-gencode=arch=compute_{arch},code=sm_{arch}"], verbose=False)
t = torch.zeros(1, dtype=torch.int32, device="cuda")
m.run(t)
torch.cuda.synchronize()
assert int(t.item()) == 7
print("load_inline OK", torch.cuda.get_device_name())
PY
run_container probe 600 -- bash -c "touch '$RESULTS/.container_probe' && rm '$RESULTS/.container_probe' && python3 '$RESULTS/probe_build.py'" \
  > "$RESULTS/probe.log" 2>&1 || { echo "[m0qual] container probe failed (see $RESULTS/probe.log)" >&2; exit 2; }
echo "[m0qual] container probe OK: $(tail -1 "$RESULTS/probe.log")"

# ---------------------------------------------------------------------------------------------- 3. stages
if [[ "$LOCAL" == 1 ]]; then
  A_BUILD=(--ranks 2 --build-workers 2); A_NUM=(--quick); A_SOAK=(--quick --sizes 8,32 --replays 200 --inputs 4 --ring 16)
  A_TIME=(--sizes 8,32 --rounds 30 --rounds-other 10 --prefill-rounds 0); A_NSYS=(--sizes 8 --nsys-reps 3); A_CTRL=()
  A_START=(--layers 2 --chain-replays 3)
else
  A_BUILD=(); A_NUM=(); A_SOAK=(); A_TIME=(); A_NSYS=(); A_CTRL=(); A_START=()
fi
STATUS=0
GATE=""   # the first CORRECTNESS stage that was not OK; every later stage is skipped (timing / nsys never set it)
verdict_of() {  # STAGE_JSON -> its verdict, or MISSING
  python3 - "$1" <<'PY' 2>/dev/null || echo MISSING
import json, sys
try:
    print(json.load(open(sys.argv[1])).get("verdict", "MISSING"))
except Exception:
    print("MISSING")
PY
}
nsys_ok() {  # NSYS_CHECK_JSON -> OK, or why not (round 9: written by `m0_box.py nsyscheck` in nsys_stage)
  python3 - "$1" <<'PY' 2>/dev/null || echo "NOT OK (unreadable nsys_check.json)"
import json, sys
try:
    d = json.load(open(sys.argv[1]))
except Exception:
    print("NOT OK (no readable nsys_check.json)")
else:
    p = d.get("problems") or []
    print("OK" if d.get("ok") is True and not p else "NOT OK (" + "; ".join(str(x) for x in p[:3])[:240] + ")")
PY
}
skip() {  # DIR NAME
  echo "skipped: stage $GATE was not OK (strict chain)" > "$RESULTS/$1.skipped"
  echo "[m0qual] stage $2: SKIPPED (stage $GATE was not OK)"
}
judge() {  # DIR NAME RC: OK or not for the chain (timing: its verdict carries the round-6 per-round clock rule)
  local dir="$1" name="$2" rc="$3" v ok=0
  v="$(verdict_of "$RESULTS/$dir/run/stage_$name.json")"
  local want=PASS  # timing and nsys report; every other qualification stage must PASS
  [[ "$name" == timing || "$name" == nsys ]] && want=REPORT
  if [[ "$rc" == 0 && "$v" == "$want" ]]; then ok=1; fi
  if ((ok)) && [[ "$name" == nsys ]]; then  # round 9: a non-empty report holding the M0c and stock kernels (nsyscheck)
    local c; c="$(nsys_ok "$RESULTS/$dir/nsys_check.json")"
    [[ "$c" == OK ]] || { ok=0; v="$v, content $c"; }
  fi
  if [[ "$LOCAL" != 1 ]]; then  # round 6: the 100 ms P4 log is evaluated and kept for every stage, never gated here
    python3 dev/research/timing_table/tools/p4_validity.py "$RESULTS/$dir/clk_$name.csv" > "$RESULTS/$dir/p4.txt" 2>&1 || true
  fi
  echo "$v" > "$RESULTS/$dir/verdict"
  if ((ok)); then
    echo "[m0qual] stage $name: OK ($v)"
  else
    STATUS=1
    if [[ "$name" == timing || "$name" == nsys ]]; then  # round 8: performance stages fail the batch but skip nothing
      echo "[m0qual] stage $name: NOT OK ($v, exit $rc): the qualification fails; controls / startup still run"
    else
      echo "[m0qual] stage $name: NOT OK ($v, exit $rc): every later stage is skipped"
      GATE="$name"
    fi
  fi
}
stage() {  # IDX NAME CAP_S ARGS...
  local idx="$1" name="$2" cap="$3"; shift 3
  local d="0${idx}_$name"
  local dir="$RESULTS/$d"
  if [[ -n "$GATE" ]]; then skip "$d" "$name"; return 0; fi
  mkdir "$dir"
  echo "[m0qual] stage $idx $name: cap ${cap}s, start $(date -u +%H:%M:%S)"
  p4_start "$dir/clk_$name.csv"
  set +e
  run_container "$name" "$cap" -- python3 "$BOX/m0_box.py" "$name" --out "$dir/run" "$@" 2>&1 | tee "$dir/$name.log"
  local rc=${PIPESTATUS[0]}
  set -e
  p4_stop
  echo "$rc" > "$dir/exitcode"
  echo "[m0qual] stage $idx $name: exit $rc, end $(date -u +%H:%M:%S)"
  judge "$d" "$name" "$rc"
}
nsys_stage() {  # separate per-kernel pass on all arms, its own process, apart from the clean timing (Yannic's standing rule)
  local d="04b_nsys" cap=720
  local dir="$RESULTS/$d"
  if [[ -n "$GATE" ]]; then skip "$d" nsys; return 0; fi
  mkdir "$dir"
  echo "[m0qual] stage 4b nsys: cap ${cap}s, start $(date -u +%H:%M:%S)"
  p4_start "$dir/clk_nsys.csv"
  set +e
  run_container nsys "$cap" -- bash -c "nsys profile -o '$dir/m0qual' --capture-range=cudaProfilerApi --capture-range-end=stop \
      --cuda-graph-trace=node -t cuda,nvtx -s none --cpuctxsw=none python3 '$BOX/m0_box.py' nsys --out '$dir/run' ${A_NSYS[*]} \
    && { nsys stats --report cuda_gpu_kern_sum --report nvtx_gpu_proj_sum --report nvtx_kern_sum --format csv --output '$dir/stats' '$dir/m0qual.nsys-rep' \
         || echo 'nsys stats failed: the .nsys-rep is kept for offline stats'; }" \
    2>&1 | tee "$dir/nsys.log"
  local rc=${PIPESTATUS[0]}
  set -e
  p4_stop
  echo "$rc" > "$dir/exitcode"
  echo "[m0qual] stage 4b nsys: exit $rc, end $(date -u +%H:%M:%S)"
  set +e  # round 9: the report's content (both mandatory arms' kernels in their ranges); judge() reads nsys_check.json
  run_container nsyscheck 300 -- python3 "$BOX/m0_box.py" nsyscheck --results "$dir" 2>&1 | tee "$dir/nsys_check.log"
  set -e
  judge "$d" nsys "$rc"
}
want() { [[ ",$STAGES," == *",$1,"* ]]; }
# caps (s): 1200 + 2100 + 1800 + 1200 + 720 + 720 + 900 = 8,640 s = 144 min; CLAIMED wall in README.md
if want 1; then stage 1 build 1200 "${A_BUILD[@]}"; fi
if want 2; then stage 2 numerics 2100 "${A_NUM[@]}"; fi
if want 3; then stage 3 soak 1800 "${A_SOAK[@]}"; fi
if want 4; then stage 4 timing 1200 "${A_TIME[@]}"; nsys_stage; fi
if want 5; then stage 5 controls 720 "${A_CTRL[@]}"; fi
if want 6; then stage 6 startup 900 "${A_START[@]}"; fi
if [[ -n "$REAL_CKPT" ]]; then  # report only: outside the chain, never changes STATUS or the qualification
  mkdir "$RESULTS/07_realscan"
  echo "[m0qual] stage 7 realscan (report only): start $(date -u +%H:%M:%S)"
  set +e
  run_container realscan 900 -- python3 "$BOX/m0_box.py" realscan --out "$RESULTS/07_realscan/run" 2>&1 | tee "$RESULTS/07_realscan/realscan.log"
  echo "${PIPESTATUS[0]}" > "$RESULTS/07_realscan/exitcode"
  set -e
fi

# ---------------------------------------------------------------------------------------------- 4. summary (no GPU work)
set +e
run_container summary 300 -- python3 "$BOX/m0_box.py" summary --results "$RESULTS" 2>&1 | tee "$RESULTS/summary.log"
src=${PIPESTATUS[0]}
set -e
((src == 0)) || STATUS=1
date -u
echo "[m0qual] results=$RESULTS status=$STATUS summary_exit=$src $(grep -o 'QUALIFICATION [A-Z]*' "$RESULTS/summary.log" | tail -1)"
exit "$STATUS"
