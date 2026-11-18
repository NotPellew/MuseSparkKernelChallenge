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
end=${2:?T3 deadline as UTC epoch seconds, at most 90 minutes from VM start}
[[ "$end" =~ ^[0-9]+$ && $end -gt $(date +%s) && $end -le $(( $(date +%s) + 5400 )) ]]
out="$repo/h200/results/m0eb2_20261118_measure"
mkdir "$out" || { echo 'MOEB VERDICT INVALID result directory exists'; exit 3; }
# Maximum body time 70 min. T3's absolute stop time reserves 5 min for
# removal, partial-result transfer and stop. The outer TERM bound kills the
# host process group. The inner Docker sleep has a separate lifetime bound.
left=$((end - $(date +%s) - 300))
(( left > 0 )) || { echo 'MOEB VERDICT INVALID deadline'; exit 3; }
(( left <= 4200 )) || left=4200
rc=0
timeout --signal=TERM --kill-after=45s "${left}s" bash "$box/host.sh" "$repo" "$out" "$left" > "$out/host.log" 2>&1 || rc=$?
if [[ $rc == 0 ]] && [[ -f "$out/decision.json" ]]; then
    python3 -B -c 'import json,sys; r=json.load(open(sys.argv[1])); v=r["verdict"]; assert v in ("ADVANCE","KEEP_A"); print("MOEB VERDICT",v)' "$out/decision.json" && exit 0
fi
echo "MOEB VERDICT INVALID host exit $rc; see host.log and decision.json"
exit 3

