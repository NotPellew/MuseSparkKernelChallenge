#!/usr/bin/env bash
# Host-side plain-script launcher. No VM, setup, packet, quota or release actions.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
IMAGE=lmsysorg/sglang:dev-muse-spark-open
CONTAINER=""
LIMIT=3600
PAIRS=()
EXTRA=()
while (($#)); do
  case "$1" in
    --pair) [[ $# -ge 3 ]] || { echo '--pair CANDIDATE PROBLEM' >&2; exit 2; }; PAIRS+=("$2" "$3"); shift 3 ;;
    --container) CONTAINER="$2"; shift 2 ;;
    --image) IMAGE="$2"; shift 2 ;;
    --timeout) LIMIT="$2"; shift 2 ;;
    --) shift; EXTRA=("$@"); break ;;
    -h|--help) echo 'run_box.sh [--container NAME] [--timeout SECONDS] --pair CANDIDATE PROBLEM [--pair ...] [-- soak options]'; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done
((${#PAIRS[@]})) || { echo 'at least one --pair CANDIDATE PROBLEM is required' >&2; exit 2; }
[[ "$LIMIT" =~ ^[1-9][0-9]*$ ]] || { echo 'timeout must be positive seconds' >&2; exit 2; }
# --out is owned by this wrapper; accepting another value could reuse a directory.
for arg in "${EXTRA[@]}"; do
  [[ "$arg" != --out && "$arg" != --out=* ]] || { echo '--out is set by run_box.sh' >&2; exit 2; }
done
cd "$REPO"
for ((i=0; i<${#PAIRS[@]}; i+=2)); do
  [[ -f "${PAIRS[i]}" ]] || { echo "missing candidate: ${PAIRS[i]}" >&2; exit 2; }
done
DOCKER=(docker)
if ! docker info >/dev/null 2>&1; then DOCKER=(sudo -n docker); fi
"${DOCKER[@]}" info >/dev/null
if [[ -n "$CONTAINER" ]]; then
  [[ "$("${DOCKER[@]}" inspect -f '{{.State.Running}}' "$CONTAINER")" == true ]] || exit 2
else
  "${DOCKER[@]}" image inspect "$IMAGE" >/dev/null  # never pull/install
fi
date -u
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p h200/results
# Atomic mktemp, even two invocations in the same second never share results.
RESULTS="$(mktemp -d "$REPO/h200/results/soak2000_${STAMP}_XXXXXX")"
echo "results=$RESULTS"
STATUS=0
for ((i=0; i<${#PAIRS[@]}; i+=2)); do
  candidate="${PAIRS[i]}"; problem="${PAIRS[i+1]}"
  name="$(printf '%02d' "$((i/2))")"
  command=(timeout --signal=TERM --kill-after=30s "${LIMIT}s" env PYTHONDONTWRITEBYTECODE=1
           PYTHONUNBUFFERED=1 MAX_JOBS=1 python3 h200/soak2000/soak.py "$candidate"
           --problem "$problem" --out "$RESULTS/$name" "${EXTRA[@]}")
  if [[ -n "$CONTAINER" ]]; then
    launch=("${DOCKER[@]}" exec -w "$REPO" "$CONTAINER" "${command[@]}")
  else
    launch=("${DOCKER[@]}" run --rm --pull=never --gpus all --ipc=host --ulimit memlock=-1
            -v "$REPO:$REPO" -w "$REPO" "$IMAGE" "${command[@]}")
  fi
  printf '%q ' "${launch[@]}" >"$RESULTS/$name.command"; printf '\n' >>"$RESULTS/$name.command"
  # Log all stdout/stderr BEFORE any parsing. pipefail preserves crashes/timeouts.
  set +e
  bash h200/gpu.sh "${launch[@]}" 2>&1 | tee "$RESULTS/$name.log"
  statuses=("${PIPESTATUS[@]}")
  rc=${statuses[0]}
  if ((statuses[1])); then rc=${statuses[1]}; fi
  set -e
  printf '%s\n' "$rc" >"$RESULTS/$name.exitcode"
  if ((rc)); then STATUS=1; break; fi  # no retries; stop the list on failure
done
exit "$STATUS"
