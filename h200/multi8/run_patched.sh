#!/usr/bin/env bash
# h200/multi8/run_patched.sh - the same server, with our SGLang patch installed in place of the image's checkout.
#
# Same judge flags as run_stock.sh, same container recipe, one difference: `pip install -e serving/sglang/python
# --no-deps` inside its own container (okc_srv_patch), or `git apply serving/patch.diff` with M8_PATCH_MODE=diff.
# Both are idempotent: the editable install is checked (and skipped) when it is already in place, so a preemption
# costs only the container's load time.
#
# What was actually installed is recorded in results/<stamp>_patch/launch-patch.json: the checkout's commit, the
# patch file's sha256, and the number of dirty files - so a bench result can never be attributed to the wrong code.
#
# usage:
#   bash h200/multi8/run_patched.sh            # install (if needed) + start + wait for ready
#   bash h200/multi8/run_patched.sh --status | --logs | --stop | --restart | --dry-run
#   --port N        host port (default 30001, so stock and patched are distinguishable in logs)
#   --timeout S     how long to wait for "ready" (default 2400 s)
#   --run-dir DIR   reuse a run dir
#   --reinstall     force the editable install even when the checkout is already the active sglang
# env: M8_PATCH_MODE=editable|diff (default editable), M8_FORCE=1, M8_START_TIMEOUT, M8_EXTRA_ENV
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=h200/multi8/lib.sh
source "$HERE/lib.sh"

PORT="${M8_PORT_PATCH}" RD="" TIMEOUT="${M8_START_TIMEOUT:-2400}" ACTION=start REINSTALL=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --status) ACTION=status; shift ;;
    --logs) ACTION=logs; shift ;;
    --stop) ACTION=stop; shift ;;
    --restart) ACTION=restart; shift ;;
    --dry-run) DRY=1; shift ;;
    --reinstall) REINSTALL=1; shift ;;
    --port) PORT="$2"; shift 2 ;;
    --timeout) TIMEOUT="$2"; shift 2 ;;
    --run-dir) RD="$2"; shift 2 ;;
    -h|--help) sed -n '1,25p' "$0"; exit 0 ;;
    *) m8_die "run_patched.sh: unknown argument $1 (see --help; the flags are the judge's and cannot be changed here)" ;;
  esac
done
M8_PORT_PATCH="$PORT"
CONTAINER="$(m8_container patch)"

case "$ACTION" in
  status) m8_server_state patch; exit 0 ;;
  logs)  m8_docker_init; m8_dk exec "$CONTAINER" bash -c "tail -n 80 \$(ls -t $M8_RESULTS/*_patch/server-patch.log 2>/dev/null | head -1)" 2>/dev/null \
           || tail -80 "$(ls -t "$M8_RESULTS"/*_patch/server-patch.log 2>/dev/null | head -1)" 2>/dev/null \
           || m8_die "no server log yet (nothing started?)" ;;
  stop)  m8_docker_init; m8_server_stop "$CONTAINER" 120; exit 0 ;;
  restart) m8_docker_init; m8_server_stop "$CONTAINER" 120 ;;
esac
[[ "$ACTION" == start || "$ACTION" == restart ]] || exit 0

m8_docker_init
if [[ -n "$(m8_server_pid "$CONTAINER" 2>/dev/null)" && "$ACTION" == start ]]; then
  m8_log "a patched server is already running in $CONTAINER; reusing it (--restart to replace it)"
  m8_server_state patch
  exit 0
fi
if [[ ! -d "$M8_REPO/serving/sglang/python/sglang" ]]; then
  m8_die "no checkout at $M8_REPO/serving/sglang (the repo did not sync, or serving/sglang is missing)"
fi
[[ -n "$RD" ]] || RD="$(m8_run_dir patch)"
# the checkout must be at the pinned commit, or the patch rules do not apply
PIN="$(git -C "$M8_REPO/serving/sglang" rev-parse --short HEAD 2>/dev/null || echo '?')"
m8_log "patched checkout at $PIN ($(m8_patch_fingerprint))"
if [[ "$PIN" != 'a55ab7d' && "${M8_ALLOW_OTHER_PIN:-0}" != 1 ]]; then
  m8_die "serving/sglang is at $PIN, the rules pin a55ab7d5 (M8_ALLOW_OTHER_PIN=1 to override)"
fi
if [[ "$REINSTALL" == 1 ]]; then
  m8_log "forcing the editable reinstall"
  export M8_FORCE_REINSTALL=1
fi
M8_START_TIMEOUT="$TIMEOUT" m8_bring_up patch "$RD" || exit 1
# prove the patch is what loaded: the running process's sglang must import from the checkout, not site-packages
if (( DRY )); then
  m8_log "dry run: skipping the import-path check"
else
  WHERE="$(m8_dk exec -w "$M8_REPO" "$CONTAINER" python3 -c 'import sglang,os;print(os.path.dirname(os.path.abspath(sglang.__file__)))' 2>/dev/null | tail -1)"
  printf '%s\n' "$WHERE" >"$RD/sglang_import_path.txt"
  if [[ "$WHERE" != "$M8_REPO/serving/sglang/python/sglang" ]]; then
    m8_log "WARN the container imports sglang from '$WHERE', not the checkout: this run is NOT the patched build"
  else
    m8_log "confirmed: sglang is imported from the checkout ($WHERE)"
  fi
fi
m8_server_state patch
m8_log "bench it: bash h200/multi8/bench.sh --mode patch"
