#!/usr/bin/env bash
# REPORT-ONLY, own start, no timing/A/B. Numerics-only exemption must be confirmed by owner in operator paths.json.
# Called only by detached.sh with --op-dir DIR --hard-end-epoch S+1380. Never starts/stops a VM.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../../.." && pwd)"; cd "$REPO"
PK=serving/m0e_offline_20261108_v3
OP=''; END=0; FETCH_PID=''
while (($#)); do case "$1" in --op-dir) OP="$2"; shift 2;; --hard-end-epoch) END="$2"; shift 2;; --fix-perms) shift;; *) exit 2;; esac; done
[[ -d "$OP" && "$END" =~ ^[0-9]+$ && "$END" -gt "$(date +%s)" ]] || exit 2
date -u
md5sum -c --quiet "$PK/PINS.md5"
(cd "$PK" && md5sum -c --quiet MD5SUMS)
[[ $(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l) == 1 ]]
[[ $(nvidia-smi --query-gpu=name --format=csv,noheader) == *H200* ]]
[[ -z $(nvidia-smi --query-compute-apps=pid --format=csv,noheader) ]]
D=(docker); docker info >/dev/null 2>&1 || D=(sudo -n docker)
IMAGE=lmsysorg/sglang@sha256:8cfc5a72cb296771f5f8a4a4688cb6d05685610a830cbb616fa4ab0eb7bb2b0a
"${D[@]}" image inspect "$IMAGE" >/dev/null
exec 9>>h200/results/.gpu.lock; flock -n 9
RESULTS=$(mktemp -d "$REPO/h200/results/m0e_$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX")
printf '%s\n' "$RESULTS" > "$OP/results_path"
SCRATCH=$(mktemp -d /var/tmp/m0e_offline_XXXXXX)
CNAME=m0e_offline_$$_$(date +%s)
# A lease is armed before any failure-prone acquisition; cleanup always attempts release.
cleanup() {
  local rc=$?; trap - EXIT TERM INT
  if [[ -n "$FETCH_PID" ]]; then kill -TERM -- "-$FETCH_PID" 2>/dev/null || true; wait "$FETCH_PID" 2>/dev/null || true; fi
  timeout 20 "${D[@]}" rm -f "$CNAME" > "$RESULTS/container_remove.log" 2>&1 || true
  timeout 20 rm -rf "$SCRATCH" 2>/dev/null || timeout 10 sudo -n rm -rf "$SCRATCH" || true
  timeout 10 bash "$PK/box/idle_guard.sh" stop "$RESULTS" >/dev/null 2>&1 || true
  # keep lease fresh for fetch, independent expiry still restores after operator failure
  timeout 10 sudo -n chown -R "$(id -u):$(id -g)" "$RESULTS" >/dev/null 2>&1 || true
  absent=0
  if remaining=$(timeout 10 "${D[@]}" ps -a -q --filter "name=^${CNAME}\$") && [[ -z "$remaining" ]]; then absent=1; fi
  python3 - "$RESULTS" "$CNAME" "$SCRATCH" "$rc" "$absent" <<'PY'
import json,pathlib,sys
out,n,s,rc,absent=sys.argv[1:]
(pathlib.Path(out)/'cleanup_receipt.json').write_text(json.dumps(dict(container=n,container_absent=absent=='1',scratch=s,scratch_absent=not pathlib.Path(s).exists(),runner_exit=int(rc)))+'\n')
PY
  # Setup errors and signals still yield an explicit missing-check summary; preserve the original failure code.
  set +e
  python3 -B "$PK/summary.py" "$RESULTS" > "$RESULTS/final_summary.log" 2>&1
  summary_rc=$?
  ((rc==0)) && rc=$summary_rc
  tail -1 "$RESULTS/final_summary.log"
  exit "$rc"
}
setsid nohup python3 "$PK/box/watchdog.py" "$END" "$CNAME" "${D[@]}" > "$RESULTS/watchdog.log" 2>&1 < /dev/null &
WD=$!
trap cleanup EXIT
trap 'exit 143' TERM INT
IDLE_GUARD_GRACE=0 bash "$PK/box/idle_guard.sh" start "$RESULTS" "$((END+120))" > "$RESULTS/idle_guard.log" 2>&1
cap() { local n=$1; shift; local left=$((END-$(date +%s))); ((left>0)) || return 124; ((n>left)) && n=$left; timeout --signal=KILL "$n" "$@"; }
mkdir -p "$RESULTS/fetch" "$SCRATCH/weights"
cap 30 "${D[@]}" run -d --pull=never --network=none --name "$CNAME" --gpus 'device=0' --ipc=host --ulimit memlock=-1 \
 -v "$REPO:$REPO:ro" -v "$RESULTS:$RESULTS" -v "$SCRATCH:$SCRATCH" -w "$REPO" -e MAX_JOBS=1 "$IMAGE" sleep infinity > "$RESULTS/container_id.txt"
X=("${D[@]}" exec "$CNAME")
cap 120 "${X[@]}" python3 "$PK/tools/make_overlay.py" --patch "$REPO/$PK/patch.diff" --out "$SCRATCH/overlay" --record "$RESULTS/overlay.json" > "$RESULTS/overlay.log" 2>&1
X+=(env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$SCRATCH/overlay/python")
# Full device-text/flags/ABI proof is already CPU-verified. Check actual loaded source hash again in each GPU process.
# Fetch weights tokenlessly on host (container has no network); bounded and concurrent with high-priority synthetic work.
# No v5 scratch is assumed to survive its own cleanup. No weight values/files are copied to results.
setsid timeout --signal=KILL "$(( END-$(date +%s) > 0 ? END-$(date +%s) : 1 ))" python3 -I serving/m0_20261104_realprobe/box/hfrange.py fetch --plan "$PK/manifest/fetch_plan.json" \
 --manifest serving/m0_20261104_realprobe/manifest/PINNED_MANIFEST.json --scratch "$SCRATCH/weights" --state-dir "$RESULTS/fetch" \
 --cap-bytes 2500000000 --deadline-epoch "$((END-180))" --workers 4 --rps 6 > "$RESULTS/fetch.log" 2>&1 &
FETCH_PID=$!
# The fetch subprocess owns a separate process group; explicit wait before numerical real items.
set +e
cap 600 "${X[@]}" python3 -B "$PK/qualify_offline.py" warm --out "$RESULTS" > "$RESULTS/warm.log" 2>&1
WARM_RC=$?; echo "$WARM_RC" > "$RESULTS/warm.rc"
set -e
if ((WARM_RC==0)); then
 for spec in widths:360 handoffs:180 decode-ka:420 global-scale:240 mutants:180; do
  name=${spec%:*}; limit=${spec#*:}
  if [[ "$name" == global-scale ]]; then
   set +e; wait "$FETCH_PID"; frc=$?; set -e
   echo "$frc" > "$RESULTS/fetch.rc"
   ((frc==0)) || { echo 3 > "$RESULTS/global-scale.rc"; continue; }
  fi
  set +e
  cap "$limit" "${X[@]}" python3 -B "$PK/qualify_offline.py" "$name" --out "$RESULTS" --weights "$SCRATCH/weights" > "$RESULTS/$name.log" 2>&1
  rc=$?; set -e; echo "$rc" > "$RESULTS/$name.rc"
  # Killing docker exec does not stop its GPU process. On timeout stop/remove the container; no lower check can run.
  if ((rc==124 || rc==137)); then timeout 20 "${D[@]}" rm -f "$CNAME" > "$RESULTS/timeout_remove.log" 2>&1 || true; break; fi
 done
fi
# Stop a remaining fetcher by owned PID; no stale PID files or background fetch survives this launcher.
kill -TERM -- "-$FETCH_PID" 2>/dev/null || true
wait "$FETCH_PID" 2>/dev/null || true
FETCH_PID=''
# Cleanup writes its verified receipt before the independent host summary.
exit 0
