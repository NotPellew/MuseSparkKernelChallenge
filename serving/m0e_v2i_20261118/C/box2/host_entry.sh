#!/usr/bin/env bash
# Invoked on the H200 VM HOST by T3 immediately after release_batch returns.
set -Eeuo pipefail
box=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$box/../../../.." && pwd)
cd "$repo"
seal=${1:?release seal required}
release=${2:?epoch recorded by T3 immediately before release}
deadline=${3:?absolute epoch deadline no later than release + 3300 seconds}
gate=h200/results/m0ec2_20261118_gate
for ((i=0;i<90;i++)); do [[ -f "$gate/ready" ]] && break; sleep 2; done
[[ -f "$gate/ready" && $(cat "$gate/ready") == "$seal" ]] || { echo 'MOEC VERDICT INVALID queue guard absent'; exit 3; }
(set -C; echo "$seal" > "$gate/started") || { echo 'MOEC VERDICT INVALID repeated host entry'; exit 3; }
rc=0
bash "$box/run.sh" "$seal" "$release" "$deadline" || rc=$?
printf '%s\n' "$rc" > "$gate/done.tmp"
mv "$gate/done.tmp" "$gate/done"
exit "$rc"

