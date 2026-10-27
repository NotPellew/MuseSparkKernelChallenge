#!/usr/bin/env bash
# h200/multi8/run_stock.sh - the STOCK SGLang server, exactly as the judge launches it (serving/RULES.md).
#
#   SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1 SGLANG_TIMEOUT_KEEP_ALIVE=1800 python -m sglang.launch_server \
#     --model-path meta-models/Muse-Spark-Open-816B-A42B-NVFP4 \
#     --speculative-draft-model-path RadixArk/Muse-Spark-Open-DFlash2 --tp-size 8 --ep-size 8 \
#     --quantization modelopt_fp4 --moe-runner-backend marlin --mem-fraction-static 0.85 \
#     --speculative-algorithm DFLASH --speculative-num-draft-tokens 8 --enable-hierarchical-cache \
#     --chunked-prefill-size 16384 --context-length 131072 --enable-cache-report \
#     --incremental-streaming-output --random-seed 1234 --max-running-requests 32 \
#     --cuda-graph-max-bs-decode 32
#
# "Stock" is structural, not a promise: this mode runs the image's own SGLang in its own container
# (okc_srv_stock), which nothing ever installs anything into. run_patched.sh installs the checkout in a second
# container (okc_srv_patch). So an A/B can never contaminate itself, and a restart after a preemption is just
# re-running the same command.
#
# The only difference from the judge's command line is the two --model-path / --speculative-draft-model-path values:
# they point at the verified local copy of the same bytes (M8_USE_HUB_IDS=1 passes the Hub ids verbatim instead).
#
# usage:
#   bash h200/multi8/run_stock.sh              # start (reuse the container, wait until the server answers)
#   bash h200/multi8/run_stock.sh --status     # is it up, how long, how much RSS, is it healthy
#   bash h200/multi8/run_stock.sh --logs       # tail the server log
#   bash h200/multi8/run_stock.sh --stop       # graceful stop (SIGTERM, 120 s, then SIGKILL)
#   bash h200/multi8/run_stock.sh --restart    # stop + start
#   bash h200/multi8/run_stock.sh --dry-run    # print the docker command and the exact argv, start nothing
#   --port N        host port mapped into the container (default 30000; bench.sh reads it back from launch-stock.json)
#   --timeout S     how long to wait for "ready" (default 2400 s; the judge's whole run is 90 min)
#   --run-dir DIR   reuse a run dir (bench.sh passes one) instead of creating results/<stamp>_stock
# env: M8_FORCE=1 to start even if something already uses the GPUs, M8_START_TIMEOUT, M8_EXTRA_ENV (instrumentation)
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=h200/multi8/lib.sh
source "$HERE/lib.sh"

PORT="${M8_PORT_STOCK}" RD="" TIMEOUT="${M8_START_TIMEOUT:-2400}" ACTION=start
while [[ $# -gt 0 ]]; do
  case "$1" in
    --status) ACTION=status; shift ;;
    --logs) ACTION=logs; shift ;;
    --stop) ACTION=stop; shift ;;
    --restart) ACTION=restart; shift ;;
    --dry-run) DRY=1; shift ;;
    --port) PORT="$2"; shift 2 ;;
    --timeout) TIMEOUT="$2"; shift 2 ;;
    --run-dir) RD="$2"; shift 2 ;;
    -h|--help) sed -n '1,32p' "$0"; exit 0 ;;
    *) m8_die "run_stock.sh: unknown argument $1 (see --help; the flags are the judge's and cannot be changed here)" ;;
  esac
done
M8_PORT_STOCK="$PORT"
CONTAINER="$(m8_container stock)"

case "$ACTION" in
  status) m8_server_state stock; exit 0 ;;
  logs)  m8_docker_init; m8_dk exec "$CONTAINER" bash -c "tail -n 80 \$(ls -t $M8_RESULTS/*_stock/server-stock.log 2>/dev/null | head -1)" 2>/dev/null \
           || tail -80 "$(ls -t "$M8_RESULTS"/*_stock/server-stock.log 2>/dev/null | head -1)" 2>/dev/null \
           || m8_die "no server log yet (nothing started?)" ;;
  stop)  m8_docker_init; m8_server_stop "$CONTAINER" 120; exit 0 ;;
  restart) m8_docker_init; m8_server_stop "$CONTAINER" 120 ;;
esac
[[ "$ACTION" == restart ]] || [[ "$ACTION" == start ]] || exit 0

if [[ -n "$(m8_docker_init 2>/dev/null; m8_server_pid "$CONTAINER" 2>/dev/null)" && "$ACTION" == start ]]; then
  m8_log "a stock server is already running in $CONTAINER; reusing it (--restart to replace it)"
  m8_server_state stock
  exit 0
fi
[[ -n "$RD" ]] || RD="$(m8_run_dir stock)"
M8_START_TIMEOUT="$TIMEOUT" m8_bring_up stock "$RD" || exit 1
m8_server_state stock
m8_log "bench it: bash h200/multi8/bench.sh --mode stock --concurrency 1,4,16,32"
