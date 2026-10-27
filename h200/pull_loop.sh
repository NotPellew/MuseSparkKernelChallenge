#!/usr/bin/env bash
# Run on YOUR machine during the rental: mirror the rental's results every N seconds, so nothing is lost if the
# machine disappears.   usage: bash h200/pull_loop.sh user@host [-p PORT] [-i KEY] [-r REMOTE_REPO] [-e SECONDS]
#   default REMOTE_REPO: MuseSparkKernelChallenge (relative to the remote home)   default every 60 s. Ctrl-C to stop.
set -uo pipefail
H200="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TARGET="${1:?usage: pull_loop.sh user@host [-p PORT] [-i KEY] [-r REMOTE_REPO] [-e SECONDS]}"; shift
PORT=22 REMOTE="MuseSparkKernelChallenge" EVERY=60 KEY=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    -p) PORT="$2"; shift 2 ;;
    -i) KEY="$2"; shift 2 ;;
    -r) REMOTE="$2"; shift 2 ;;
    -e) EVERY="$2"; shift 2 ;;
    *) echo "unknown arg $1"; exit 1 ;;
  esac
done
[[ -z "$KEY" && -f "$HOME/.ssh/okc_h200" ]] && KEY="$HOME/.ssh/okc_h200"
SSHE="ssh -p $PORT -o ConnectTimeout=15"
[[ -n "$KEY" ]] && SSHE+=" -i $KEY -o IdentitiesOnly=yes"
DEST="$H200/results/rental_mirror"
mkdir -p "$DEST"
while true; do
  rsync -az --timeout=30 --exclude='*.cache' --exclude='*.sqlite' --exclude='*.tmp' -e "$SSHE" \
    "$TARGET:$REMOTE/h200/results/" "$DEST/" \
    && echo "[pull $(date +%H:%M:%S)] synced -> $DEST ($(du -sh "$DEST" | cut -f1)); $(tail -1 "$(ls -1dt "$DEST"/20*/ 2>/dev/null | head -1)progress.log" 2>/dev/null)" \
    || echo "[pull $(date +%H:%M:%S)] rsync failed (machine gone or network down)"
  sleep "$EVERY"
done
