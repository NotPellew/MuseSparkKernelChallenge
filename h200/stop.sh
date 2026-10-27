#!/usr/bin/env bash
# Stop the running batch safely.
#   bash h200/stop.sh          finish the current experiment, then stop (results + tarball are written)
#   bash h200/stop.sh --now    kill the current experiment now (recorded "interrupted", re-run on resume), then stop
# A later `go.sh N --resume` ignores these STOP files (they are older than the new start) and continues.
set -uo pipefail
H200="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STAMP="$(cat "$H200/results/.go.info" 2>/dev/null)"  # the active / last go.sh run
[[ -n "$STAMP" && -d "$H200/results/$STAMP" ]] || STAMP="$(cd "$H200/results" && ls -1dt 20*/ 2>/dev/null | head -1 | tr -d /)"
[[ -n "$STAMP" ]] || { echo "no run found"; exit 1; }
if [[ "${1:-}" == "--now" ]]; then
  touch "$H200/results/$STAMP/STOP_NOW"
  echo "STOP_NOW set for $STAMP: the current experiment is being killed; collect.sh runs afterwards"
else
  touch "$H200/results/$STAMP/STOP"
  echo "STOP set for $STAMP: stops after the current experiment ($(cat "$H200/results/$STAMP/STATUS.json" 2>/dev/null))"
fi
echo "watch it end: tail -f $H200/results/$STAMP/progress.log    then download: bash h200/collect.sh --stamp $STAMP"
