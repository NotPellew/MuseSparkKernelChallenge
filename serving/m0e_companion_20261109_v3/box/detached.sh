#!/usr/bin/env bash
# Start the M0e launcher DETACHED from the SSH session (the recovery session's proven shape): every descriptor detached,
# an exit-code file written by this wrapper, evidence written incrementally by the launcher. On the box, in the synced repo:
#   OP="$(mktemp -d "$HOME/m0e_ops_XXXXXX")"
#   setsid nohup bash serving/m0e_companion_20261109_v3/box/detached.sh "$OP" --fix-perms > "$OP/detached.log" 2>&1 < /dev/null &
# then poll (each poll its own short SSH call; nothing depends on one connection):
#   cat "$OP/results_path" "$OP/launcher.exitcode" 2>/dev/null; tail -3 "$OP/detached.log"
# launcher.exitcode appears only when the launcher has ended (its value is run_m0e.sh's exit code).
set -uo pipefail
op="$1"; shift
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$REPO" || exit 90
mkdir "$op/launch_once" || exit 91          # one launch per op dir
date -u '+%Y-%m-%dT%H:%M:%SZ' > "$op/launcher.started"
bash serving/m0e_companion_20261109_v3/box/run_m0e.sh --op-dir "$op" "$@"
rc=$?
printf '%s\n' "$rc" > "$op/launcher.exitcode.tmp"
mv "$op/launcher.exitcode.tmp" "$op/launcher.exitcode"
date -u '+%Y-%m-%dT%H:%M:%SZ' > "$op/launcher.finished"
exit "$rc"
