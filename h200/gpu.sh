#!/usr/bin/env bash
# Ad-hoc GPU work on the rental while the batch runs (or not): waits until the batch's current experiment is done,
# then holds the GPU lock (h200/results/.gpu.lock) for the command's lifetime, so the batch's next experiment waits
# for you (up to 5 min, then it runs anyway). Without this, ad-hoc runs and the batch time each other's kernels.
#   bash h200/gpu.sh python3 h200/judge_replica.py submission.py --problem bf16 --no-tests --shapes 0
#   bash h200/gpu.sh docker exec okc_h200_<stamp> python3 h200/judge_replica.py ...     (docker mode: from the host)
set -uo pipefail
H200="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[[ $# -gt 0 ]] || { sed -n '2,6p' "$0"; exit 1; }
mkdir -p "$H200/results"
LOCK="$H200/results/.gpu.lock"
if ! command -v flock >/dev/null 2>&1; then echo "gpu.sh: flock missing (util-linux): running unlocked" >&2; exec "$@"; fi
if ! flock -n "$LOCK" true 2>/dev/null; then
  echo "gpu.sh: the batch is running an experiment; waiting for it to finish ($(cat "$H200/results/.child.json" 2>/dev/null | head -c 160))" >&2
fi
exec flock "$LOCK" "$@"
