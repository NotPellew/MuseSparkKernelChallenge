#!/usr/bin/env bash
# M0e companion job on ONE H200 (Yannic's decision G, 2026-11-09): v16's launcher with ONLY its stage step replaced.
# ONE step, comp_run (box/flow.sh): the companion SM90 GPU test file (141 cases; serving/m0e_reshape_20261109_v4_companion/
# GPU_RUN.md) under pytest with a JUnit record, then GPU_RUN.md's seconds-long CPU check, both in ONE container started by
# v16's stage 3 mechanism (docker run -d ... sleep infinity, docker exec; the CUDA pin and the build-directory check) on the
# patched tree that v16's section 2 builds (the exact a55ab7d5 reconstruction, git apply of 8c74d628, tree_m0e.md5), with
# the companion's 8 test files and a55ab7d5's test/pytest.ini copied in by md5 (manifest/companion_tests.md5). Normally
# started detached by box/detached.sh; directly:
#   bash serving/m0e_companion_20261109_v2/box/run_m0e.sh [--fix-perms] [--image IMAGE] [--op-dir DIR] [--hard-end-epoch E] [--mode-check]
# No VM, price, git-repository or okc action. No stage 2b, no weights, no fetcher, no on-box scorer or summary: the PC's
# tools/desk_companion.py parses the fetched JUnit and log. The preflight, the pinned rp_lib.sh, the tree build and the
# cleanup are v16's bytes. HARD_END = launch + COMP_CAP (lowered by --hard-end-epoch); the step gets min(its start +
# COMP_CAP, HARD_END), as v16's stage 3 got min(its start + 960, HARD_END); stages end 120 s before HARD_END. No timing
# claim; the numerics-only exemption carries over (PREREG_m0e.md section 0, decision G).
# Exit: 0 the GPU test ran to an exit code (40_companion/gpu/exitcode; the desk parser judges it); 21 it did not run
# (40_companion/not_run, or 40_companion/gpu/skipped); 2 preflight refused; 143 signal; 6 cleanup NOT verified (check the
# VM for the container and /var/tmp/m0e_weights_* first).
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
M0E="serving/m0e_companion_20261109_v2"
RPB="serving/m0_20261104_realprobe"
IMAGE=lmsysorg/sglang:dev-muse-spark-open
FIX=0
KEEP=0
MODE_CHECK=0
OP=""
HARD_END_ARG=0
# Companion step caps (s). Bases: GPU_RUN.md's CLAIMED cold runtime of the GPU file, about 5-7 min (three cold extension
# builds about 3.3 min at about 65 s each, MEASURED on an H200 for the source's predecessor; synthetic layers, FP64
# references, graph replays); "takes seconds" for the CPU check (MEASURED 7.98 s for 72 passed + 141 skipped under the
# companion's local stand-ins). v16's run on the box (h200/results/m0e_20261109T130658Z, MEASURED): launch to the patched
# tree 1 s; its stage 3 container start, CUDA pin and build-directory check 9 s. COMP_GPU is 1.9x the 7-min top of the
# estimate. Caps are CLAIMED.
COMP_GPU=780 COMP_CPU=120
COMP_CAP=1050    # the step's window, as v16's 960 for stage 3 (stop_plan.py COMP_CAP; tests/test_stop_plan.py checks both)
COMP_GPU_TEST="test/registered/kernels/ops/moe/test_muse_spark_wgs.py"
COMP_CPU_TESTS="test/registered/unit/layers/moe/muse_spark_wgs test/registered/unit/layers/quantization/test_muse_spark_nvfp4_moe_fast_moe.py"
while (($#)); do
  case "$1" in
    --image) IMAGE="$2"; shift 2 ;;
    --fix-perms) FIX=1; shift ;;
    --op-dir) OP="$2"; shift 2 ;;
    --hard-end-epoch) HARD_END_ARG="$2"; shift 2 ;;
    --mode-check) MODE_CHECK=1; shift ;;
    -h|--help) sed -n '2,16p' "$0"; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done
cd "$REPO"
[[ "$(md5sum "$RPB/box/rp_lib.sh" | awk '{print $1}')" == 229f9acb3c148d20e43a1de9ca89ea99 ]] || { echo "[m0e] rp_lib.sh pin mismatch" >&2; exit 2; }
# shellcheck source=../../m0_20261104_realprobe/box/rp_lib.sh
source "$RPB/box/rp_lib.sh"
# shellcheck source=flow.sh
source "$M0E/box/flow.sh"
START=$(date +%s)
HARD_END=$(( START + COMP_CAP ))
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
echo "[m0e] repo=$REPO image=$IMAGE companion cap ${COMP_CAP}s, stage end $(date -u -d "@$STAGE_END" +%H:%M:%S) hard end $(date -u -d "@$HARD_END" +%H:%M:%S) UTC"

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
mkdir -p "$TREE/python" "$RESULTS/fetch" "$RESULTS/02b_tiny" "$S2B"
bounded 120 cp -r serving/sglang/python/sglang "$TREE/python/"
# v3 fix (inherited v2 launcher bug): serving/sglang's working tree, which the session syncs, still carries the M0d overlay
# (environ.py, muse_spark_fp4_moe.py, quantization/muse_spark_nvfp4_moe.py modified; moe/muse_spark_fast_moe.py added; git
# status 2026-11-06) and sglang_base_tree.md5 deliberately omits those files. Restore the pinned a55ab7d5 originals, drop
# M0d's module, and require the exact a55ab7d5 file list before the patch is applied.
# The box's copy also keeps files of earlier syncs (rsync never deletes) and lacks a55ab7d5's one symlink (never synced):
# remove every file a55ab7d5 does not have, recreate its symlinks, then the list must be exact.
while read -r _ f; do cp "$M0E/manifest/base_a55ab7d5/$f" "$TREE/$f"; done < "$M0E/manifest/base_a55ab7d5.md5"
find "$TREE/python/sglang" -name __pycache__ -prune -o \( -type f -o -type l \) -print | sed "s#^$TREE/##" | LC_ALL=C sort > "$RESULTS/tree_files_copied.txt"
LC_ALL=C comm -23 "$RESULTS/tree_files_copied.txt" "$M0E/manifest/a55ab7d5_files.txt" > "$RESULTS/tree_files_removed.txt"
while read -r f; do rm -f "$TREE/$f"; done < "$RESULTS/tree_files_removed.txt"
while IFS=$'\t' read -r f target; do [[ -L "$TREE/$f" && "$(readlink "$TREE/$f")" == "$target" ]] || { rm -rf "$TREE/$f"; ln -s "$target" "$TREE/$f"; }; done < "$M0E/manifest/a55ab7d5_symlinks.tsv"
find "$TREE/python/sglang" -name __pycache__ -prune -o \( -type f -o -type l \) -print | sed "s#^$TREE/##" | LC_ALL=C sort > "$RESULTS/tree_files_before_patch.txt"
cmp -s "$RESULTS/tree_files_before_patch.txt" "$M0E/manifest/a55ab7d5_files.txt" \
  || { echo "[m0e] the base tree's file list is not a55ab7d5's (manifest/a55ab7d5_files.txt)" >&2; exit 2; }
( cd "$TREE" && bounded 60 md5sum -c --quiet "$REPO/$M0E/manifest/base_a55ab7d5.md5" ) || { echo "[m0e] base originals differ" >&2; exit 2; }
( cd "$TREE" && bounded 60 git apply --whitespace=error-all "$REPO/$M0E/patch.diff" ) || { echo "[m0e] the M0e patch does not apply to the base" >&2; exit 2; }
( cd "$TREE" && bounded 60 md5sum -c --quiet "$REPO/$M0E/manifest/tree_m0e.md5" ) || { echo "[m0e] the patched tree differs from manifest/tree_m0e.md5" >&2; exit 2; }
cp "$M0E/manifest/tree_m0e.md5" "$RESULTS/tree_m0e.md5"
# The companion's 8 test files and a55ab7d5's test/pytest.ini (manifest/companion_tests.md5), copied into the patched tree at
# their SGLang paths before the container mounts it read-only; none may exist there already; then their md5s.
while read -r _ f; do
  [[ ! -e "$TREE/$f" ]] || { echo "[m0e] $f already exists in the tree" >&2; exit 2; }
  mkdir -p "$(dirname "$TREE/$f")"; cp "$M0E/companion/$f" "$TREE/$f"
done < "$M0E/manifest/companion_tests.md5"
( cd "$TREE" && bounded 60 md5sum -c --quiet "$REPO/$M0E/manifest/companion_tests.md5" ) \
  || { echo "[m0e] the companion test files in the tree differ from manifest/companion_tests.md5" >&2; exit 2; }
cp "$M0E/manifest/companion_tests.md5" "$RESULTS/companion_tests.md5"
C2B="m0e2b_$$_$(date +%s)"      # stage 2b's container; the stage 3 container gets its own name later
CNAME="$C2B"
echo "CNAME=$CNAME" >> "$WD_STATE"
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
{
  echo "utc=$STAMP"; echo "host=$(hostname)"; echo "user=$(id -un)"; echo "gpu=$GPU"
  echo "image=$(bounded 30 "${DOCKER[@]}" image inspect -f '{{.Id}}' "$IMAGE")"
  echo "scratch=$SCRATCH"; echo "tree=$TREE"; echo "start_epoch=$START"; echo "stage_end_epoch=$STAGE_END"; echo "hard_end_epoch=$HARD_END"
  echo "comp_cap_s=$COMP_CAP"; echo "container_2b=$C2B"; echo "watchdog_pid=$WD_PID"; echo "watchdog_start=$WD_START"
} > "$RESULTS/batch_env.txt"
cp "$M0E/PINS_m0e.md5" "$RESULTS/PINS_m0e.md5"
md5sum "$M0E/patch.diff" | awk '{print $1}' > "$RESULTS/patch_md5.txt"
echo "[m0e] results=$RESULTS"
exec 9>>"$REPO/h200/results/.gpu.lock"
flock -w 60 9 || { echo "[m0e] the GPU lock is held by another job: refusing to share the GPU" >&2; exit 2; }

# ------------------------------------------------------------------------------------------ 4. the companion step (replaces v16's stages 2b and 3)
comp_run() {  # v16's stage 3 function with its work replaced: the same container start, write probe, CUDA pin and build check
  local T3S H3
  T3S=$(date +%s)
  H3=$(( T3S + COMP_CAP ))
  (( H3 < HARD_END )) && HARD_END=$H3
  STAGE_END=$(( HARD_END - 120 ))
  mkdir -p "$RESULTS/40_companion"
  echo "comp_start_epoch=$T3S" >> "$RESULTS/batch_env.txt"; echo "comp_hard_end_epoch=$HARD_END" >> "$RESULTS/batch_env.txt"
  echo "[m0e] companion: start $(date -u +%H:%M:%S), stage end $(date -u -d "@$STAGE_END" +%H:%M:%S), hard end $(date -u -d "@$HARD_END" +%H:%M:%S)"
  CNAME="m0e_$$_$(date +%s)"
  echo "CNAME=$CNAME" >> "$WD_STATE"
  echo "container=$CNAME" >> "$RESULTS/batch_env.txt"
  bounded 120 "${DOCKER[@]}" run -d --pull=never --name "$CNAME" --gpus all --ipc=host \
    -v "$REPO:$REPO:ro" -v "$RESULTS:$RESULTS" -v "$TREE:$TREE:ro" -v "$SCRATCH:$SCRATCH:ro" -w "$TREE" \
    -e PYTHONPATH="$TREE/python" -e RP_SCRATCH="$SCRATCH" -e RP_FETCH_DIR="$RESULTS/fetch" \
    "$IMAGE" sleep infinity > "$RESULTS/container_id.txt"
  EXEC=("${DOCKER[@]}" exec "$CNAME")
  bounded 30 "${EXEC[@]}" bash -c "touch '$RESULTS/.container_probe' && rm '$RESULTS/.container_probe'" \
    || { echo "[m0e] the container cannot write the results dir" >&2; exit 2; }
  bounded 30 "${EXEC[@]}" python3 -c "import sglang.srt.layers.moe.muse_spark_wgs.build as b, hashlib; \
print(hashlib.sha256(b.cuda_source().encode()).hexdigest())" > "$RESULTS/cuda_sha256.txt"
  [[ "$(cat "$RESULTS/cuda_sha256.txt")" == b3a158cece92cfef99bc788c259fa288966034465a9573259c8c95c32bff1ab9 ]] \
    || { echo "[m0e] the container's assembled CUDA is not the one-build patch's (b3a158ce)" >&2; exit 2; }
  # A fresh container carries no M0e build cache: the GPU file's three builds are cold, as in a fresh CI runner (GPU_RUN.md).
  # (M0e's load_inline uses torch's default build root: $TORCH_EXTENSIONS_DIR or ~/.cache/torch_extensions[/<py>_<cu>].)
  bounded 30 "${EXEC[@]}" python3 -c "import glob, os; from torch.utils.cpp_extension import get_default_build_root as r; \
root = r(); hits = glob.glob(os.path.join(root, 'sgl_muse_wgs_moe_*')) + glob.glob(os.path.join(root, '*', 'sgl_muse_wgs_moe_*')); \
print('ROOT', root); [print('HIT', h) for h in hits]; print('CHECKED')" > "$RESULTS/40_companion/m0e_build_dirs_before.txt" 2>&1 || true
  if ! grep -qx CHECKED "$RESULTS/40_companion/m0e_build_dirs_before.txt" || grep -q '^HIT ' "$RESULTS/40_companion/m0e_build_dirs_before.txt"; then
    echo "not run: the fresh container has an M0e build directory, or the check did not complete" > "$RESULTS/40_companion/not_run"
    return 0
  fi
  # GPU_RUN.md's two commands, from the checkout root (the container's working directory is the tree): the GPU file first,
  # then the CPU check in what is left (cap_for: none when under 60 s remain)
  comp_stage gpu "$COMP_GPU" env CUDA_VISIBLE_DEVICES=0 python3 -m pytest -v -p no:cacheprovider \
    --junitxml="$RESULTS/40_companion/gpu/gpu_companion.xml" "$COMP_GPU_TEST"
  # shellcheck disable=SC2086  # COMP_CPU_TESTS is two paths, split on purpose
  comp_stage cpu "$COMP_CPU" env CUDA_VISIBLE_DEVICES= python3 -m pytest -v -p no:cacheprovider \
    --junitxml="$RESULTS/40_companion/cpu/cpu_companion.xml" $COMP_CPU_TESTS
}

comp_stage() {  # NAME NOMINAL_CAP_S CMD...: one pytest run in the container (TERM cap inside, KILL outside), v16's m0e_stage
  local name="$1" nominal="$2" d="$RESULTS/40_companion/$1" cap rc
  shift 2
  mkdir -p "$d"
  cap="$(cap_for "$nominal")"
  if (( cap == 0 )); then echo "skipped: no time left before the stage end" > "$d/skipped"; return 0; fi
  echo "$cap" > "$d/cap"
  echo "[m0e] companion $name: cap ${cap}s, start $(date -u +%H:%M:%S)"
  set +e
  timeout --signal=KILL $(( cap + 25 )) "${EXEC[@]}" timeout --signal=TERM --kill-after=15s "${cap}s" \
    "$@" > "$d/$name.log" 2>&1
  rc=$?
  set -e
  echo "$rc" > "$d/exitcode"
  if (( rc == 124 || rc == 137 )); then bounded 10 "${EXEC[@]}" pkill -9 -f wgs_build_child >/dev/null 2>&1 || true; fi
  echo "[m0e] companion $name: exit $rc, end $(date -u +%H:%M:%S)"
  return 0
}

# ------------------------------------------------------------------------------------------ 5. cleanup, verdicts (host, stdlib)
final_cleanup() {
  cleanup
  trap - EXIT INT TERM
  ((CLEANUP_VERIFIED)) && stop_watchdog
  return 0
}

final_verdicts() {  # no on-box scorer or summary: the exit says only whether the GPU test ran (tools/desk_companion.py judges)
  local vrc=21
  [[ -f "$RESULTS/40_companion/gpu/exitcode" ]] && vrc=0
  date -u
  echo "[m0e] results=$RESULTS job_exit=$vrc cleanup_verified=$CLEANUP_VERIFIED elapsed $(( $(date +%s) - START )) s"
  if ((CLEANUP_VERIFIED == 0)); then
    echo "[m0e] CLEANUP NOT VERIFIED: $(cat "$RESULTS/cleanup_receipt.json" 2>/dev/null): check the VM's containers and weight scratch NOW (exit 6)" >&2
    exit 6
  fi
  exit "$vrc"
}

flow_main
