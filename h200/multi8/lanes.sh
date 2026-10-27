#!/usr/bin/env bash
# h200/multi8/lanes.sh - the 8-GPU face of h200/remote_dev.sh: bring the FIFO queue up as 8 independent lanes, spread a
# kernel sweep over them, and wait for the node to go quiet before the serving A/B takes all 8 GPUs.
#
# Every command here is a thin, documented wrapper around h200/remote_dev.sh (RUNBOOK §10/§10a); the queue itself, the
# per-GPU flocks and CUDA_VISIBLE_DEVICES are implemented there. N = 1 is still the old single-lock behaviour.
#
# usage:
#   bash h200/multi8/lanes.sh up [HOST] [--gpus N]        # default N=8; host default okc-h200
#   bash h200/multi8/lanes.sh status [HOST]               # lanes, queue, worker, clocks, DCGM
#   bash h200/multi8/lanes.sh queue [HOST] --gpu 3 --timeout 20m --label moe -- CMD...
#   bash h200/multi8/lanes.sh sweep [HOST] --files 'serving/cands/*.py' \
#        --template 'mkdir -p out && timeout 1200 python3 h200/judge_replica.py {} --problem moe --json out/$(basename {}).json'
#   bash h200/multi8/lanes.sh wait-all [HOST] [--timeout 3600] [--interval 30]
#   bash h200/multi8/lanes.sh jobs [HOST] [--all]
#   bash h200/multi8/lanes.sh down [HOST]                 # stops worker + okc_dev, restores clocks/DCGM
#
# `sweep` queues one job per file, `--gpu any` by default, so the worker fills all N lanes and starts the next file as
# soon as a lane frees. `{}` in --template is replaced by the file path (repo-relative); `$(basename {})` is replaced
# textually before the shell sees it, and the whole job runs under `bash -lc` inside the container.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
RD="$REPO/h200/remote_dev.sh"
DRY="${M8_DRY:-0}"
[[ "${1:-}" == "--dry-run" ]] && { DRY=1; shift; }
ACTION="${1:-status}"; [[ $# -gt 0 ]] && shift
ARGV=("$@")

host_of() {  # first non-option argument, if any: okc-h200, user@host, an IP
  local a
  for a in "$@"; do [[ "$a" != -* ]] && { printf '%s' "$a"; return 0; }; done
  printf 'okc-h200'
}
rd() { if (( DRY )); then bash "$RD" --dry-run "$@"; else bash "$RD" "$@"; fi; }

case "$ACTION" in
  up)
    HOST="" GPUS=8
    FLAGS=(); skip=0
    for ((i = 0; i < ${#ARGV[@]}; i++)); do
      if (( skip )); then skip=0; continue; fi
      case "${ARGV[i]}" in
        --gpus) GPUS="${ARGV[i + 1]}"; skip=1 ;;
        --gpus=*) GPUS="${ARGV[i]#*=}" ;;
        --host) HOST="${ARGV[i + 1]}"; skip=1 ;;
        -*) FLAGS+=("${ARGV[i]}") ;;
        *) HOST="${ARGV[i]}" ;;
      esac
    done
    rd up "${HOST:-okc-h200}" --gpus "$GPUS" "${FLAGS[@]}" ;;
  status|jobs|down)
    rd "$ACTION" "$@" ;;
  queue|run)
    rd "$ACTION" "$@" ;;
  sweep)
    HOST="okc-h200" FILES="" TEMPLATE="" GPU="any" TIMEOUT="30m" PREFIX="sweep" MAX=0
    POS=()
    while [[ $# -gt 0 ]]; do
      case "$1" in
        --files) FILES="$2"; shift 2 ;;
        --template) TEMPLATE="$2"; shift 2 ;;
        --gpu) GPU="$2"; shift 2 ;;
        --timeout) TIMEOUT="$2"; shift 2 ;;
        --label-prefix) PREFIX="$2"; shift 2 ;;
        --max) MAX="$2"; shift 2 ;;
        --) shift; POS=("$@"); break ;;
        -*) echo "lanes.sh sweep: unknown option $1" >&2; exit 2 ;;
        *) HOST="$1"; shift ;;
      esac
    done
    [[ -n "$FILES" && -n "$TEMPLATE" ]] || { echo "lanes.sh sweep --files GLOB --template CMD [--gpu any] [HOST]" >&2; exit 2; }
    # shellcheck disable=SC2207
    mapfile -t LIST < <(cd "$REPO" && shopt -s globstar nullglob && compgen -G "$FILES" | sort)
    (( ${#LIST[@]} )) || { echo "lanes.sh sweep: no file matches $FILES" >&2; exit 1; }
    (( MAX > 0 )) && LIST=("${LIST[@]:0:MAX}")
    echo "lanes.sh: queueing ${#LIST[@]} job(s) on $HOST (gpu $GPU, timeout $TIMEOUT)" >&2
    for f in "${LIST[@]}"; do
      base="$(basename "$f")"; base="${base%.*}"
      cmd="${TEMPLATE//\{\}/$f}"
      cmd="${cmd//\$(basename $f)/$base}"
      rd queue "$HOST" --gpu "$GPU" --timeout "$TIMEOUT" --label "$PREFIX-$base" -- bash -lc "$cmd" \
        || echo "lanes.sh: queue failed for $f" >&2
    done ;;
  wait-all)
    HOST="okc-h200" TIMEOUT=3600 INTERVAL=30
    while [[ $# -gt 0 ]]; do
      case "$1" in
        --timeout) TIMEOUT="$2"; shift 2 ;;
        --interval) INTERVAL="$2"; shift 2 ;;
        -*) echo "lanes.sh wait-all: unknown option $1" >&2; exit 2 ;;
        *) HOST="$1"; shift ;;
      esac
    done
    T0=$(date +%s)
    while :; do
      out="$(rd status "$HOST" 2>&1)"
      line="$(sed -n 's/^queue: *//p' <<<"$out" | tail -1)"
      q="$(sed -n 's/^\([0-9]*\) queued.*/\1/p' <<<"$line")"; r="$(sed -n 's/^[0-9]* queued, *\([0-9]*\) running.*/\1/p' <<<"$line")"
      if [[ -z "$q" ]]; then echo "lanes.sh wait-all: cannot read the queue line from status; last output:" >&2; tail -20 <<<"$out" >&2; exit 2; fi
      echo "[lanes $(date -u +%H:%M:%S)] $q queued, $r running"
      (( q == 0 && r == 0 )) && { echo "lanes.sh: all lanes idle after $(( $(date +%s) - T0 ))s" >&2; exit 0; }
      (( $(date +%s) - T0 >= TIMEOUT )) && { echo "lanes.sh: still busy after ${TIMEOUT}s (jobs keep running)" >&2; exit 124; }
      sleep "$INTERVAL"
    done ;;
  -h|--help|help)
    sed -n '1,28p' "$0" ;;
  *)
    echo "lanes.sh: unknown command '$ACTION' (up|status|queue|run|jobs|sweep|wait-all|down)" >&2; exit 2 ;;
esac
