#!/usr/bin/env bash
# Invoked on the H200 VM HOST by T3 immediately after release_batch returns.
set -Eeuo pipefail
box=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$box/../../../.." && pwd)
cd "$repo"
seal=${1:?release seal required}
deadline=${2:?absolute epoch deadline (start attempt + 90 minutes)}
gate=h200/results/m0eb2_20261118_gate
for ((i=0;i<90;i++)); do [[ -f "$gate/ready" ]] && break; sleep 2; done
[[ -f "$gate/ready" && $(cat "$gate/ready") == "$seal" ]] || { echo 'MOEB VERDICT INVALID queue guard absent'; exit 3; }
(set -C; echo "$seal" > "$gate/started") || { echo 'MOEB VERDICT INVALID repeated host entry'; exit 3; }
rc=0
bash "$box/run.sh" "$seal" "$deadline" || rc=$?
printf '%s\n' "$rc" > "$gate/done.tmp"
mv "$gate/done.tmp" "$gate/done"
exit "$rc"

