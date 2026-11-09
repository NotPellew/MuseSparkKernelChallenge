#!/usr/bin/env bash
# Start the report-only launcher DETACHED from the SSH session (the main job's proven shape, plus the offline add-on's outer
# timeout): every descriptor detached, an exit-code file written by this wrapper, evidence written incrementally by the
# launcher. On the box, in the synced repo (the operator session does this; box/operator/session.py):
#   OP="$(mktemp -d "$HOME/m0e_ro_ops_XXXXXX")"
#   setsid nohup bash serving/m0e_reportonly_20261109_v3/box/detached.sh "$OP" --fix-perms --hard-end-epoch E > "$OP/detached.log" 2>&1 < /dev/null &
# then poll (each poll its own short SSH call):
#   cat "$OP/results_path" "$OP/launcher.exitcode" 2>/dev/null; tail -3 "$OP/detached.log"
# launcher.exitcode appears only when the launcher has ended (its value is run_ro.sh's exit code). The launcher is TERMed
# 20 s after its hard end at the latest and KILLed 10 s later (it ends by itself before: box/ro_lib.sh).
set -uo pipefail
op="$1"; shift
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$REPO" || exit 90
mkdir "$op/launch_once" || exit 91          # one launch per op dir
date -u '+%Y-%m-%dT%H:%M:%SZ' > "$op/launcher.started"
end=0
args=("$@")
for ((i = 0; i < ${#args[@]}; i++)); do [[ "${args[i]}" == --hard-end-epoch ]] && end="${args[i+1]:-0}"; done
[[ "$end" =~ ^[0-9]+$ ]] || end=0
left=$(( end + 20 - $(date +%s) ))
if (( left < 1 )); then rc=124; else
  timeout --signal=TERM --kill-after=10 "$left" bash serving/m0e_reportonly_20261109_v3/box/run_ro.sh --op-dir "$op" "$@"
  rc=$?
fi
printf '%s\n' "$rc" > "$op/launcher.exitcode.tmp"
mv "$op/launcher.exitcode.tmp" "$op/launcher.exitcode"
date -u '+%Y-%m-%dT%H:%M:%SZ' > "$op/launcher.finished"
exit "$rc"
