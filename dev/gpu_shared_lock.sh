#!/usr/bin/env bash
# Cross-session GPU lock, agreed 2026-10-27 with the Thalvi sessions (main 29e4536b..., Glimmer 2d1265e9...) that share
# this RTX 5070 Ti. Wait while /var/tmp/thalvi-gpu.lock is held by another session, take it atomically (noclobber) with
# thread / purpose / start, run the command, release it. Our own stale lock (dead pid) is removed; other sessions' locks
# never are. Called by dev/gpurun for every GPU job (inside our own flock, so our jobs queue behind each other).
# usage: dev/gpu_shared_lock.sh <cmd...>     env: OKC_SHARED_LOCK (path, for tests), OKC_SHARED_LOCK_MAX (s, default 3 h),
#   OKC_GPU_MAX_S (hard cap on the job, default 2700 s), OKC_GPU_STALL_S (hung-job watchdog, default 600 s, 0 = off)
# EDIT ONLY BY WRITING A NEW FILE AND mv-ING IT OVER THIS ONE: bash reads a running script incrementally, so an in-place
# edit makes the instance that holds the lock parse garbage when its job ends (seen 2026-10-27: wrong exit code).
set -uo pipefail
L=${OKC_SHARED_LOCK:-/var/tmp/thalvi-gpu.lock}
ME="acb87d51-f3e8-4f63-8392-01ca5884cb7e (MuseSparkKernelChallenge / OKC orchestrator + agents)"
MAXW=${OKC_SHARED_LOCK_MAX:-10800}
purpose="OKC agent GPU job (correctness tests / sanitizers, usually < 6 GB, minutes): $(printf '%s ' "$@" | cut -c1-140)"
waited=0 said=0
while true; do
  if (set -o noclobber; printf 'thread: %s\npurpose: %s\nstart: %s\npid: %s\n' "$ME" "$purpose" \
        "$(date --iso-8601=seconds)" "$$" >"$L") 2>/dev/null; then
    break
  fi
  if grep -q "^thread: acb87d51" "$L" 2>/dev/null; then   # ours: stale if its pid is gone
    p=$(sed -n 's/^pid: //p' "$L")
    if [[ -n "$p" ]] && ! kill -0 "$p" 2>/dev/null; then rm -f "$L"; continue; fi
  fi
  if [[ $said == 0 ]]; then
    echo "gpurun: waiting for the shared GPU lock ($L), held by: $(head -2 "$L" 2>/dev/null | tr '\n' ' ')" >&2
    said=1
  fi
  sleep 20; waited=$((waited + 20))
  if (( waited >= MAXW )); then
    echo "gpurun: shared GPU lock still held after ${MAXW}s, giving up: $(tr '\n' ' ' <"$L" 2>/dev/null)" >&2
    exit 75
  fi
done
release() { grep -q "^pid: $$\$" "$L" 2>/dev/null && rm -f "$L"; }
trap release EXIT
[[ $said == 1 ]] && echo "gpurun: got the shared GPU lock after ${waited}s" >&2
# Hold the lock no longer than needed (Yannic 2026-10-27). Every job gets a hard cap (OKC_GPU_MAX_S, default 2700 s; set
# it higher only for a job that really needs it). A watchdog also kills a job whose process tree used < 2 s of CPU in each
# minute while the GPU sat < 5% busy, for OKC_GPU_STALL_S (default 600 s; 0 disables): a hung probe or a job waiting on
# something else while holding the lock. A GPU-side spin hang keeps the GPU busy, so only the hard cap catches that.
MAXS=${OKC_GPU_MAX_S:-2700}; STALL=${OKC_GPU_STALL_S:-600}
t0=$SECONDS
timeout --kill-after=30 "$MAXS" "$@" &
child=$!
trap 'kill -TERM "$child" 2>/dev/null; release; exit 130' INT TERM
tree() { local p; for p in "$@"; do echo "$p"; tree $(pgrep -P "$p" 2>/dev/null); done; }
tree_ticks() {  # utime+stime+cutime+cstime of the live tree: reaped children are counted in their parent's c-times
  local p t=0
  for p in $(tree "$child"); do t=$((t + $(awk '{print $14+$15+$16+$17}' "/proc/$p/stat" 2>/dev/null || echo 0))); done
  echo "$t"
}
hung=0 rc=
if (( STALL > 0 )); then
  last=-1; still=0
  while :; do
    sleep 60 & s=$!
    wait -n -p who "$child" "$s"; r=$?   # wakes when the job ends (lock freed at once) and lets INT/TERM trap at once
    if [[ ${who:-} == "$child" ]]; then rc=$r; kill "$s" 2>/dev/null; break; fi
    cpu=$(tree_ticks)
    util=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -dc 0-9)
    if (( last >= 0 && cpu - last < 200 && ${util:-100} < 5 )); then still=$((still + 60)); else still=0; fi
    last=$cpu
    if (( still >= STALL )); then
      echo "gpurun: job looks hung (< 2 s CPU per minute and GPU < 5% for ${still}s), killing it to free the shared GPU lock: $(printf '%s ' "$@" | cut -c1-160)" >&2
      hung=1; kill -TERM "$child" 2>/dev/null
      for _ in 1 2 3; do sleep 5; kill -0 "$child" 2>/dev/null || break; done
      kill -KILL "$child" 2>/dev/null
      break
    fi
  done
fi
[[ -z $rc ]] && { wait "$child"; rc=$?; }
(( rc == 124 && hung == 0 && SECONDS - t0 >= MAXS )) && echo "gpurun: job hit the OKC_GPU_MAX_S=${MAXS}s cap and was killed (set OKC_GPU_MAX_S for longer jobs)" >&2
exit "$rc"
