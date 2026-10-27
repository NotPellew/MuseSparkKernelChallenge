#!/usr/bin/env bash
# h200/multi8/setup.sh - one command that makes an 8xH200 node ready to serve, idempotently.
#
#   1. host preflight: 8x H200 SXM (not NVL, no MIG), driver >= 580, docker, rsync, curl, >= M8_MIN_FREE_GB free
#      on the filesystem that will hold the weights (the local NVMe), RmProfilingAdminOnly
#   2. judge image: docker pull lmsysorg/sglang:dev-muse-spark-open (skipped when already present)
#   3. checkpoint + drafter: resumable, 8-way parallel download from HF to $M8_MODELS with a live ETA, then a full
#      per-file verification (sha256 of every LFS shard, git-blob sha1 for the small json/md) and a check that every
#      shard the safetensors index references is on disk
#   4. markers in $M8_STATE so run_stock.sh / run_patched.sh refuse to load an unverified tree
#
# The checkpoint is 533 GB in 141 files (127 shards) + 9.8 GB drafter: budget ~10 min at 1 GB/s, ~25 min at 400 MB/s,
# ~45 min at 200 MB/s, plus 3-5 min for the verification pass. A preemption costs only the unfinished shards: re-run
# the same command and it resumes the partial file and re-hashes only files that changed.
#
# usage:
#   bash h200/multi8/setup.sh                     # everything (pull + download + verify)
#   bash h200/multi8/setup.sh --dry-run           # print the plan and the exact commands, change nothing
#   bash h200/multi8/setup.sh --check             # preflight only (no pull, no download)
#   bash h200/multi8/setup.sh --pull-only         # image only
#   bash h200/multi8/setup.sh --download-only     # weights, no verification pass
#   bash h200/multi8/setup.sh --verify-only       # re-verify an existing tree (cheap after the first time)
#   bash h200/multi8/setup.sh --background        # weights+verify in a detached container, return at once
#   bash h200/multi8/setup.sh --status            # what is on disk / downloading right now
# env: HF_TOKEN or $M8_ROOT/hf_token (never hard-coded here), M8_ROOT, M8_IMAGE, M8_MIN_FREE_GB (default 620),
#      M8_HF_CKPT / M8_HF_DRAFT, M8_WORKERS (download streams, default 8), M8_SKIP_HOST_CHECKS=1 (no GPU on this box)
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=h200/multi8/lib.sh
source "$HERE/lib.sh"

MODE=all BACKGROUND=0 MINFREE="${M8_MIN_FREE_GB:-620}"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY=1; shift ;;
    --check) MODE=check; shift ;;
    --pull-only) MODE=pull; shift ;;
    --download-only) MODE=download; shift ;;
    --verify-only) MODE=verify; shift ;;
    --background) BACKGROUND=1; shift ;;
    --status) MODE=status; shift ;;
    --min-free) MINFREE="$2"; shift 2 ;;
    -h|--help) sed -n '1,27p' "$0"; exit 0 ;;
    *) m8_die "setup.sh: unknown argument $1 (see --help)" ;;
  esac
done
IN_CONTAINER="${M8_IN_CONTAINER:-0}"

free_gb() {  # $1 = path whose filesystem is measured (walks up to the first existing parent)
  local p="$1"; while [[ ! -e "$p" ]]; do p="$(dirname "$p")"; done
  df -BG --output=avail "$p" 2>/dev/null | tail -1 | tr -dc '0-9'
}

m8_status() {
  local size
  m8_docker_init
  if m8_dk image inspect "$M8_IMAGE" >/dev/null 2>&1; then
    size="$(m8_dk image inspect -f '{{.Size}}' "$M8_IMAGE" 2>/dev/null | awk '{printf "%.1f GB", $1/1e9}')"
  else size="(not present)"; fi
  echo "root:       $M8_ROOT"
  echo "image:      $M8_IMAGE ${size:-(not present)}"
  echo "checkpoint: $(du -sh "$M8_CKPT_DIR" 2>/dev/null | cut -f1 || echo absent) of ~533 GB   verified: $([[ -f "$M8_STATE/ckpt.verified" ]] && cat "$M8_STATE/ckpt.verified" || echo no)"
  echo "drafter:    $(du -sh "$M8_DRAFT_DIR" 2>/dev/null | cut -f1 || echo absent) of ~9.8 GB   verified: $([[ -f "$M8_STATE/draft.verified" ]] && cat "$M8_STATE/draft.verified" || echo no)"
  echo "free:       $(free_gb "$M8_ROOT") GB on $M8_ROOT"
  local dl; dl="$(m8_dk ps --filter name=okc_dl --format '{{.Names}} {{.Status}}' 2>/dev/null || true)"
  echo "downloader: ${dl:-not running}"
  [[ -n "$dl" ]] && m8_dk logs --tail 6 okc_dl 2>&1 | sed 's/^/  /'
  return 0
}

if [[ "$MODE" == status ]]; then m8_status; exit 0; fi

# --- 1. preflight -------------------------------------------------------------------------------------------------
if [[ "$IN_CONTAINER" != 1 && "${M8_SKIP_HOST_CHECKS:-0}" != 1 && "$DRY" != 1 ]]; then
  m8_log "preflight on $(hostname) ($(m8_token_state))"
  GPUS="$(nvidia-smi --query-gpu=name,driver_version,mig.mode.current --format=csv,noheader 2>/dev/null)"
  [[ -n "$GPUS" ]] || m8_die "nvidia-smi shows no GPU"
  echo "$GPUS" | sed 's/^/  gpu: /'
  NGPU="$(wc -l <<<"$GPUS" | tr -d ' ')"
  [[ "$NGPU" == 8 ]] || m8_log "WARN $NGPU GPU(s) visible, the judge's node has 8 (tp-size 8 needs 8)"
  grep -qi 'NVL\|, Enabled' <<<"$GPUS" && m8_die "H200 NVL or MIG is on: not judge-comparable (whole H200 SXM only)"
  DRV="$(awk -F', ' 'NR==1{print $2}' <<<"$GPUS" | cut -d. -f1)"
  [[ "${DRV:-0}" -ge 580 ]] || m8_die "driver ${DRV:-?} < 580 (the judge runs 580.159.03)"
  grep RmProfilingAdminOnly /proc/driver/nvidia/params 2>/dev/null | sed 's/^/  /'
  for t in docker rsync curl; do command -v "$t" >/dev/null 2>&1 || m8_die "missing $t on the node"; done
  FREE="$(free_gb "$M8_ROOT")"
  m8_log "free on $M8_ROOT: ${FREE} GB (need >= ${MINFREE} GB: 543 GB weights + image + results)"
  if [[ -n "$FREE" ]] && (( FREE < MINFREE )); then m8_die "only ${FREE} GB free (M8_MIN_FREE_GB=$MINFREE)"; fi
fi
(( DRY )) && m8_log "dry run: skipping host checks (GPU model/driver/docker/disk); commands are printed below"
[[ "$MODE" == check ]] && { m8_log "preflight only (--check): done"; exit 0; }

# --- 2. the judge image -------------------------------------------------------------------------------------------
if [[ "$MODE" != verify && "$IN_CONTAINER" != 1 ]]; then
  m8_docker_init
  if [[ -n "$(m8_dk image inspect -f '{{.Id}}' "$M8_IMAGE" 2>/dev/null)" ]]; then
    m8_log "image $M8_IMAGE already on the node ($(m8_dk image inspect -f '{{.Size}}' "$M8_IMAGE" 2>/dev/null | awk '{printf "%.1f GB", $1/1e9}'))"
  else
    m8_log "pulling $M8_IMAGE (~24 GB compressed, 2-5 min) ..."
    m8_run m8_dk pull "$M8_IMAGE" || m8_die "docker pull failed (Hub rate limit? sudo docker login)"
  fi
  [[ "$MODE" == pull ]] && { m8_log "pull only (--pull-only): done"; exit 0; }
fi

# --- 3. weights ---------------------------------------------------------------------------------------------------
mkdir -p "$M8_MODELS" "$M8_LOGS" "$M8_STATE" "$M8_RESULTS"
TOKEN_ARG=()
[[ -s "$M8_ROOT/hf_token" ]] && TOKEN_ARG=(--token-file "$M8_ROOT/hf_token")
WORKERS="${M8_WORKERS:-8}"

dl_args() {  # $1 repo, $2 dest -> the downloader's argv
  local -a a=(--repo "$1" --dest "$2" --workers "$WORKERS" --verify-workers 8 "${TOKEN_ARG[@]}")
  case "$MODE" in download) a+=(--skip-verify) ;; verify) a+=(--verify-only) ;; esac
  [[ "$DRY" == 1 ]] && a+=(--dry-run)
  printf '%s\n' "${a[@]}"
}

run_dl() {  # $1 repo, $2 dest, $3 marker name, $4 label
  local repo="$1" dest="$2" marker="$3" label="$4" rc
  local -a a=(); while IFS= read -r l; do a+=("$l"); done < <(dl_args "$repo" "$dest")
  m8_log "$label -> $dest"
  if [[ "$IN_CONTAINER" == 1 ]]; then
    python3 "$M8_REPO/h200/multi8/download.py" "${a[@]}"; rc=$?
  elif (( DRY )); then
    printf '+ %s run --rm -v %s:%s -v %s:%s -e HF_TOKEN=*** -w %s %s python3 %s %s\n' \
      "${M8_DOCKER[*]}" "$M8_ROOT" "$M8_ROOT" "$M8_REPO" "$M8_REPO" "$M8_REPO" "$M8_IMAGE" \
      "$M8_REPO/h200/multi8/download.py" "${a[*]}"
    rc=0
  else
    m8_docker_init
    m8_dk run --rm -v "$M8_ROOT:$M8_ROOT" -v "$M8_REPO:$M8_REPO" \
      -e HF_TOKEN="$(m8_token)" -e HUGGING_FACE_HUB_TOKEN="$(m8_token)" -e PYTHONUNBUFFERED=1 \
      -w "$M8_REPO" "$M8_IMAGE" python3 "$M8_REPO/h200/multi8/download.py" "${a[@]}"
    rc=$?
  fi
  if (( rc != 0 )); then m8_log "FAILED ($label, rc=$rc): fix and re-run, the download resumes"; return "$rc"; fi
  if [[ "$MODE" != download && "$DRY" != 1 ]]; then
    printf '%s %s revision=%s\n' "$repo" "$(date -u +%FT%TZ)" "${M8_CKPT_REV}" >"$M8_STATE/$marker"
  fi
  return 0
}

if [[ "$BACKGROUND" == 1 && "$IN_CONTAINER" != 1 ]]; then
  m8_docker_init
  if [[ -n "$(m8_dk ps -q --filter name=^okc_dl\$ 2>/dev/null)" ]]; then
    m8_log "a download container is already running (log: docker logs -f okc_dl); --status shows it"
    exit 0
  fi
  [[ -n "$(m8_dk inspect -f '{{.Name}}' okc_dl 2>/dev/null)" ]] && m8_dk rm -f okc_dl >/dev/null 2>&1
  m8_log "starting the download detached as okc_dl (log: docker logs -f okc_dl; setup.sh --status)"
  m8_run m8_dk run -d --name okc_dl -v "$M8_ROOT:$M8_ROOT" -v "$M8_REPO:$M8_REPO" \
    -e HF_TOKEN="$(m8_token)" -e HUGGING_FACE_HUB_TOKEN="$(m8_token)" -e PYTHONUNBUFFERED=1 \
    -e M8_IN_CONTAINER=1 -e "M8_ROOT=$M8_ROOT" -e "M8_REPO=$M8_REPO" \
    -w "$M8_REPO" "$M8_IMAGE" bash "$M8_REPO/h200/multi8/setup.sh" \
    $( [[ "$MODE" == verify ]] && echo --verify-only ) $( [[ "$MODE" == download ]] && echo --download-only ) >/dev/null \
    || m8_die "cannot start the download container"
  sleep 4
  (( DRY )) || m8_dk logs --tail 10 okc_dl 2>&1 | sed 's/^/  /'
  exit 0
fi

rc=0
run_dl "$M8_HF_CKPT" "$M8_CKPT_DIR" ckpt.verified "checkpoint (533 GB, 127 shards)" || rc=$?
(( rc == 0 )) && { run_dl "$M8_HF_DRAFT" "$M8_DRAFT_DIR" draft.verified "drafter (9.8 GB)" || rc=$?; }
if (( rc != 0 )); then
  m8_log "setup incomplete (rc=$rc). Re-run the same command; finished files are skipped."
  exit "$rc"
fi
m8_log "weights ready under $M8_MODELS"
m8_log "next: h200/multi8/run_stock.sh up && h200/multi8/bench.sh --mode stock"
