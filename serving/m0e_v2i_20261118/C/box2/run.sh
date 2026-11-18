#!/usr/bin/env bash
# T3 invokes this on the fresh H200 VM HOST with its external stop fuse armed.
set -Eeuo pipefail
box=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$box/../../../.." && pwd)
seal=${1:?expected MD5 of SEALED.md5 from the independent release handoff}
cd "$repo"
printf '%s  %s\n' "$seal" "$box/SEALED.md5" | md5sum -c
cat "$box/SEALED.md5"
md5sum -c --quiet "$box/SEALED.md5"
if [[ ${2:-} == --check ]]; then
    python3 -B "$box/local_checks.py" --seal-only
    exit
fi
release=${2:-}
end=${3:-}
now=$(date +%s)
# T3 records release before starting the VM. Startup and the queue wait
# have already consumed part of that same budget when this process starts.
if [[ $# != 3 || ! $release =~ ^[1-9][0-9]{9}$ || ! $end =~ ^[1-9][0-9]{9}$ ]] ||
   (( release > now || end > release + 3300 || end <= now + 420 )); then
    echo 'MOEC VERDICT INVALID release/deadline window'
    exit 3
fi
# Fuse fires at end-300. Allow 45s for TERM/KILL and at least 75s
# for handoff before the fuse. The Docker lifetime is separately bounded.
left=$((end - now - 420))
(( left <= 2520 )) || left=2520
out="$repo/h200/results/m0ec2_20261118_measure"
mkdir "$out" || { echo 'MOEC VERDICT INVALID result directory exists'; exit 3; }
printf 'release=%s deadline=%s fuse=%s body_start=%s body_timeout=%s\n' \
    "$release" "$end" "$((end - 300))" "$now" "$left" > "$out/window.txt"
rc=0
timeout --signal=TERM --kill-after=45s "${left}s" bash "$box/host.sh" "$repo" "$out" "$left" > "$out/host.log" 2>&1 || rc=$?
if [[ $rc == 0 ]] && [[ -f "$out/decision.json" ]]; then
    python3 -B -c 'import json,sys; r=json.load(open(sys.argv[1])); v=r["verdict"]; assert v in ("ADVANCE","KEEP_B"); print("MOEC VERDICT",v)' "$out/decision.json" && exit 0
fi
echo "MOEC VERDICT INVALID host exit $rc; see host.log and decision.json"
exit 3

