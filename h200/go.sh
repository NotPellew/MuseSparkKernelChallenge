#!/usr/bin/env bash
# THE one command for the H200 rental:   bash h200/go.sh 60      (or 120 = minutes of rental time left now)
#
# What it does: host probes + clock lock + judge-image pull (background) -> picks a mode -> container setup
# (versions, ncu) -> run_all.py with a deadline of (minutes - reserve) -> collect.sh tarball. It detaches itself
# (nohup + setsid, survives SSH drops) and then just tails the log: Ctrl-C stops WATCHING, not the run.
#
# options:
#   --fg                 run in the foreground (no detach)
#   --stamp S            results dir name (default: UTC time); same stamp = resume (finished experiments skipped)
#   --resume             resume the most recent stamp
#   --mode M             auto (default) | image (we are inside the judge image) | docker | bare
#   --reserve MIN        minutes kept at the end for collect + download (default 8; 12 for >= 90-minute rentals)
#   --image IMG          default lmsysorg/sglang:dev-muse-spark-open
#   --privileged         docker run --privileged instead of --cap-add SYS_ADMIN (if ncu stays blocked)
#   --force              run on a GPU that is not an H200 SXM (NVL, H100, MIG ...) or next to another go.sh
#   --stop-agents        setup.sh --stop-agents: stop the systemd units of processes with libdcgm loaded (DCGM /
#                        monitoring agents hold the profiling counters; rental_start.sh passes this by default)
#   --day D              next | saturday | sunday: run that plan's entries (run_all --plan-name D) in the order of
#                        h200/order_D.txt when that file exists (run_all --order). DEFAULT (2026-10-24): next (the
#                        session on the current board files); --day none = the old phase scheduler (plan 60 / 120)
#   --dry-run            print the plan for this budget and exit
#   -- ARGS              passed to run_all.py (e.g. -- --only bf16 --skip 'lab.*'); a later --plan-name / --order wins
# watch:  tail -f h200/results/<stamp>/progress.log      stop: bash h200/stop.sh [--now]
# One go.sh at a time (h200/results/.go.lock); a resume right after stop.sh waits up to 2 min for the old one to end.
set -uo pipefail
H200="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(dirname "$H200")"
ORIG=("$@")
MIN=60 FG=0 STAMP="" MODE="auto" RESERVE="" IMAGE="lmsysorg/sglang:dev-muse-spark-open" DRY=0 RESUME=0 FORCE=0 DAY=""
STOPAG=()
CAPS=(--cap-add SYS_ADMIN)
EXTRA=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    [0-9]*) MIN="$1"; shift ;;
    --fg) FG=1; shift ;;
    --stamp) STAMP="$2"; shift 2 ;;
    --resume) RESUME=1; shift ;;
    --mode) MODE="$2"; shift 2 ;;
    --reserve) RESERVE="$2"; shift 2 ;;
    --image) IMAGE="$2"; shift 2 ;;
    --dry-run) DRY=1; shift ;;
    --privileged) CAPS=(--privileged); shift ;;
    --force) FORCE=1; shift ;;
    --stop-agents) STOPAG=(--stop-agents); shift ;;
    --) shift; EXTRA=("$@"); break ;;
    --day) DAY="$2"; shift 2 ;;
    -h|--help) awk 'NR > 1 && !/^#/ {exit} NR > 1' "$0"; exit 0 ;;
    *) echo "go.sh: unknown arg $1 (see --help)"; exit 1 ;;
  esac
done
[[ -z "$RESERVE" ]] && { if (( MIN >= 90 )); then RESERVE=12; else RESERVE=8; fi; }
if [[ -z "$DAY" && -f "$H200/order_next.txt" ]]; then DAY=next; fi  # default plan since the 2026-10-24 refresh
[[ "$DAY" == none ]] && DAY=""
PLAN=60; (( MIN >= 90 )) && PLAN=120
RUNARGS=()
if [[ -n "$DAY" ]]; then
  PLAN="$DAY"
  export OKC_DAY="${OKC_DAY:-$DAY}"  # compress.py's extra day filter; forwarded into the container below
  [[ -f "$H200/order_${DAY}.txt" ]] && RUNARGS+=(--order "$H200/order_${DAY}.txt")
fi
RUNARGS+=(--plan-name "$PLAN")
if [[ $RESUME == 1 && -z "$STAMP" ]]; then
  STAMP="$(cd "$H200/results" 2>/dev/null && ls -1dt 20*/ 2>/dev/null | head -1 | tr -d /)"
fi
STAMP="${STAMP:-$(date -u +%Y%m%d_%H%M%S)}"
RES="$H200/results/$STAMP"
START="${OKC_START:-$(date +%s)}"
DEADLINE=$(( START + (MIN - RESERVE) * 60 ))
HPY="$(command -v python3 || true)"

if [[ $DRY == 1 ]]; then
  "${HPY:-python3}" "$H200/run_all.py" --dry-run --budget "$((MIN - RESERVE))m" "${RUNARGS[@]}" \
      --caps +h200,+sglang,+ncu,+nsys,+nvcc "${EXTRA[@]}"
  exit 0
fi

mkdir -p "$H200/results"
GOLOCK="$H200/results/.go.lock"
if [[ -z "${OKC_DETACHED:-}" ]]; then
  # --- foreground checks, before anything is started -------------------------------------------------------------
  # 1) the judge is an H200 SXM: refuse NVL / other GPUs / MIG unless --force (timings would not be comparable)
  GPU="$(nvidia-smi --query-gpu=name,mig.mode.current --format=csv,noheader 2>/dev/null | head -1)"
  if [[ -z "$GPU" ]]; then
    echo "go.sh: nvidia-smi shows no GPU here"; [[ $FORCE == 1 ]] || exit 1
  elif [[ "$GPU" != *H200* || "$GPU" == *NVL* || "$GPU" == *", Enabled"* ]]; then
    echo "go.sh: GPU is '$GPU', not a whole H200 SXM (the judge's GPU): timings would not be judge-comparable."
    echo "       Release it and rent an H200 SXM, or pass --force to profile anyway."
    [[ $FORCE == 1 ]] || exit 1
  fi
  # 2) one go.sh at a time (a second batch would share the GPU and corrupt both timings)
  if command -v flock >/dev/null 2>&1 && ! flock -n "$GOLOCK" true; then
    ACTIVE="$(cat "$H200/results/.go.info" 2>/dev/null)"
    if ls "$H200/results/${ACTIVE:-none}"/STOP* >/dev/null 2>&1; then
      echo "go.sh: the previous run ($ACTIVE) is stopping; waiting up to 2 min for it to finish ..."
      flock -w 120 "$GOLOCK" true || { echo "go.sh: it is still running: bash h200/stop.sh --now, then retry"; exit 1; }
    elif [[ $FORCE == 1 ]]; then
      echo "go.sh: WARNING another go.sh is active ($ACTIVE) and --force was given: two batches will share the GPU"
    else
      echo "go.sh: another go.sh is active (stamp $ACTIVE): watch it with  tail -f h200/results/$ACTIVE/progress.log"
      echo "       stop it with  bash h200/stop.sh [--now]  (then resume with  go.sh N --resume), or --force"
      exit 1
    fi
  fi
fi
mkdir -p "$RES"  # after the checks: a refused start leaves no empty results/<stamp>
if [[ $FG == 0 && -z "${OKC_DETACHED:-}" ]]; then
  OKC_DETACHED=1 OKC_START="$START" nohup setsid bash "$0" --stamp "$STAMP" "${ORIG[@]}" \
      >>"$RES/go.log" 2>&1 </dev/null &
  echo "go.sh: started in the background (pid $!), stamp $STAMP, deadline $(date -u -d "@$DEADLINE" +%H:%M:%S 2>/dev/null || echo "$DEADLINE") UTC"
  echo "go.sh: log $RES/go.log   progress: tail -f $RES/progress.log   stop: bash h200/stop.sh [--now]"
  echo "go.sh: tailing the log now -- Ctrl-C stops watching only, the run continues"
  sleep 1
  exec tail -n +1 -F "$RES/go.log"
fi

log() { echo "[go $(date -u +%H:%M:%S)Z] $*"; }
if command -v flock >/dev/null 2>&1; then
  exec 9>"$GOLOCK"
  flock -n 9 || [[ $FORCE == 1 ]] || { log "another go.sh holds $GOLOCK: exiting"; exit 1; }
fi
echo "$STAMP" >"$H200/results/.go.info"
log "stamp=$STAMP rental=${MIN}m reserve=${RESERVE}m plan=$PLAN run_all: ${RUNARGS[*]} ${EXTRA[*]} deadline=$(date -d "@$DEADLINE" -u +%H:%M:%S 2>/dev/null)Z mode=$MODE"
cd "$REPO" || exit 1
stop_requested() {  # STOP / STOP_NOW written after this go.sh started (older ones are stale; run_all renames them)
  local f
  for f in "$RES/STOP" "$RES/STOP_NOW"; do
    [[ -f "$f" && $(stat -c %Y "$f" 2>/dev/null || echo 0) -ge $START ]] && return 0
  done
  return 1
}

# 1) host side: probes, clock lock, background image pull (unless we already are inside the image)
INSIDE_IMAGE=0
if "${HPY:-false}" -c "import sglang" >/dev/null 2>&1; then INSIDE_IMAGE=1; fi
if [[ $INSIDE_IMAGE == 1 || "$MODE" == image ]]; then
  bash "$H200/setup.sh" --stamp "$STAMP" --host --no-pull "${STOPAG[@]}" 9>&-
else
  bash "$H200/setup.sh" --stamp "$STAMP" --host --image "$IMAGE" "${STOPAG[@]}" 9>&-
fi

docker_cmd() {
  if command -v docker >/dev/null 2>&1; then
    if docker info >/dev/null 2>&1; then echo "docker"; return; fi
    if sudo -n docker info >/dev/null 2>&1; then echo "sudo -n docker"; return; fi
  fi
}
DOCKER="$(docker_cmd)"
if [[ "$MODE" == auto ]]; then
  if [[ $INSIDE_IMAGE == 1 ]]; then MODE=image
  elif [[ -n "$DOCKER" ]]; then MODE=docker
  else MODE=bare; fi
fi
log "mode=$MODE"

run_bare() {
  log "bare mode: no judge image -> SGLang baselines cannot run (stand-in times from okc profiles)"
  local p
  if ! p="$(bash "$H200/bare_env.sh" 2>"$RES/bare_env.log" 9>&- | tail -1)" || [[ ! -x "$p" ]]; then
    log "bare_env.sh FAILED: no python with torch + CUDA (see $RES/bare_env.log). Nothing can run on the GPU."
    tail -15 "$RES/bare_env.log"
    return 1
  fi
  log "bare python: $p"
  PY="$p" bash "$H200/inside.sh" "$STAMP" "$DEADLINE" "${RUNARGS[@]}" "${EXTRA[@]}" 9>&-
}

case "$MODE" in
  image)
    PY="${HPY:-python3}" bash "$H200/inside.sh" "$STAMP" "$DEADLINE" "${RUNARGS[@]}" "${EXTRA[@]}" 9>&-
    ;;
  docker)
    # wait for the pull, but not forever: give up when < 20 min of budget would be left
    T_PULL=$(date +%s)
    while ! $DOCKER image inspect "$IMAGE" >/dev/null 2>&1; do
      if stop_requested; then log "STOP during the image pull: collecting and exiting"; MODE=stopped; break; fi
      if [[ -f "$RES/docker_pull.pid" ]] && ! kill -0 "$(cat "$RES/docker_pull.pid")" 2>/dev/null \
          && ! pgrep -f "^([^ ]*/)?docker pull " >/dev/null 2>&1; then
        log "docker pull ended without the image:"; tail -5 "$RES/docker_pull.log"; MODE=bare; break
      fi
      if (( DEADLINE - $(date +%s) < 1200 )); then log "image pull too slow: falling back to bare mode"; MODE=bare; break; fi
      log "waiting for docker pull ($(( ($(date +%s) - T_PULL) / 60 )) min so far, $(( (DEADLINE - $(date +%s)) / 60 )) min of budget left): $(tail -c 300 "$RES/docker_pull.log" 2>/dev/null | tr '\r\n' '  ' | tail -c 120)"
      sleep 20
    done
    if [[ "$MODE" == docker ]]; then
      MOUNTS=(-v "$REPO:$REPO")
      ENVS=(-e "OKC_START=$START" -e "PYTHONUNBUFFERED=1")
      # Compile caches on the host disk: they survive a stop + --resume and a stopped-and-restarted VM (Sunday starts
      # warm). Triton, torch extensions, and TMPDIR (the candidates' load_inline build dirs are
      # tempfile.gettempdir()/<name>_<source hash>: MoE / decode-MoE / bf16 lsk builds, 40-80 s each; torch inductor).
      # Nothing in the image is hidden: /root/.cache (FlashInfer / DeepGEMM JIT) is not mounted over; inside.sh
      # copies new files from it to /okc_cache/home_cache at the end and back in at the next start.
      # --cold-cache runs still use fresh sandbox caches. collect.sh / pull_loop.sh skip results/.cache.
      CACHE="$H200/results/.cache"
      mkdir -p "$CACHE/triton" "$CACHE/torch_ext" "$CACHE/tmp" "$CACHE/home_cache"
      MOUNTS+=(-v "$CACHE:/okc_cache")
      ENVS+=(-e "TRITON_CACHE_DIR=/okc_cache/triton" -e "TORCH_EXTENSIONS_DIR=/okc_cache/torch_ext"
             -e "TMPDIR=/okc_cache/tmp" -e "OKC_HOME_CACHE=/okc_cache/home_cache")
      # manifest switches that are environment variables (compress: OKC_DAY; prefill: OKC_PREFILL_F1)
      for v in OKC_DAY OKC_PREFILL_F1; do [[ -n "${!v:-}" ]] && ENVS+=(-e "$v=${!v}"); done
      # host Nsight installs: mounted read-only at the same path, preferred over installing inside the image
      for d in /opt/nvidia/nsight-compute /opt/nvidia/nsight-systems; do [[ -d "$d" ]] && MOUNTS+=(-v "$d:$d:ro"); done
      HNCU="$(ls -d /opt/nvidia/nsight-compute/*/ncu 2>/dev/null | sort -V | tail -1)"
      [[ -n "$HNCU" ]] && ENVS+=(-e "OKC_NCU=$HNCU")
      HNSYS="$(ls -d /opt/nvidia/nsight-systems/*/bin/nsys 2>/dev/null | sort -V | tail -1)"
      [[ -n "$HNSYS" ]] && ENVS+=(-e "OKC_NSYS=$HNSYS")
      NAME="okc_h200_${STAMP}"
      $DOCKER rm -f "$NAME" >/dev/null 2>&1 || true
      log "docker run $IMAGE (gpus all, SYS_ADMIN for ncu counters)"
      $DOCKER run --rm --name "$NAME" --gpus all "${CAPS[@]}" --ipc=host --ulimit memlock=-1 \
          "${MOUNTS[@]}" "${ENVS[@]}" -w "$REPO" "$IMAGE" \
          bash "$H200/inside.sh" "$STAMP" "$DEADLINE" "${RUNARGS[@]}" "${EXTRA[@]}" 9>&-
      rc=$?
      if [[ $rc -eq 125 || $rc -eq 126 || $rc -eq 127 ]]; then
        log "docker run failed (rc=$rc; nvidia-container-toolkit missing?): retrying with --runtime=nvidia"
        $DOCKER run --rm --name "$NAME" --runtime=nvidia -e NVIDIA_VISIBLE_DEVICES=all "${CAPS[@]}" \
            --ipc=host "${MOUNTS[@]}" "${ENVS[@]}" -w "$REPO" "$IMAGE" \
            bash "$H200/inside.sh" "$STAMP" "$DEADLINE" "${RUNARGS[@]}" "${EXTRA[@]}" 9>&- || MODE=bare
      fi
    fi
    [[ "$MODE" == bare ]] && run_bare
    ;;
  bare) run_bare ;;
  stopped) ;;
  *) log "unknown mode $MODE"; exit 1 ;;
esac

bash "$H200/collect.sh" --stamp "$STAMP" 9>&-
log "finished. Report locally: python3 h200/analyze.py h200/results/okc_h200_${STAMP}.tar.gz"
