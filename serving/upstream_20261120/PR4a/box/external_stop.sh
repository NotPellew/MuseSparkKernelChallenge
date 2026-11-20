#!/usr/bin/env bash
# Local systemd-user service. Independent of the release process, batch watcher and SSH.
set -uo pipefail
repo=$1
ops=$2
cd "$repo" || exit 1
exec >>"$ops/external_stop.log" 2>&1
date -u
cp -p "$ops/hold_original" h200/HOLD_START
rm -f h200/WANT_BOX
for attempt in 1 2; do
    timeout --kill-after=5s 55s bash h200/vmctl.sh stop
    timeout --kill-after=5s 20s bash h200/vmctl.sh status > "$ops/fuse_state_$attempt.txt" 2>&1
    if grep -q '^state STOPPED ' "$ops/fuse_state_$attempt.txt"; then
        date -u > "$ops/fuse_STOPPED"
        exit 0
    fi
done
date -u > "$ops/STOP_NOT_CONFIRMED"
echo 'STOP_NOT_CONFIRMED: stop this VM from the Nebius console'
exit 1
