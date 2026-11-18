#!/usr/bin/env bash
# The queue worker runs INSIDE okc_dev. Hold its exclusive lane while the
# operator runs our separately pinned judge-image container on the VM host.
set -Eeuo pipefail
box=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$box/../../../.." && pwd)
cd "$repo"
seal=${1:?release seal required}
printf '%s  %s\n' "$seal" "$box/SEALED.md5" | md5sum -c
cat "$box/SEALED.md5"
md5sum -c --quiet "$box/SEALED.md5"
gate=h200/results/m0eb2_20261118_gate
mkdir "$gate" || { echo "MOEB VERDICT INVALID stale queue handoff"; exit 3; }
# okc_dev may run as root while the host account runs the request.
if (( EUID == 0 )); then chown --reference="$repo" "$gate"; fi
chmod 0755 "$gate"
printf '%s\n' "$seal" > "$gate/ready"
for ((i=0;i<90;i++)); do [[ -f "$gate/started" ]] && break; sleep 2; done
[[ -f "$gate/started" && $(cat "$gate/started") == "$seal" ]] || { echo "MOEB VERDICT INVALID no host launch"; exit 3; }
for ((i=0;i<2180;i++)); do
    if [[ -f "$gate/done" ]]; then
        rc=$(cat "$gate/done")
        if [[ $rc == 0 ]]; then
            python3 -B -c 'import json,sys; v=json.load(open(sys.argv[1]))["verdict"]; assert v in ("ADVANCE","KEEP_A"); print("MOEB VERDICT",v)' \
                h200/results/m0eb2_20261118_measure/decision.json && exit 0
        fi
        echo "MOEB VERDICT INVALID host exit $rc"
        exit 3
    fi
    sleep 2
done
echo "MOEB VERDICT INVALID host timeout"
exit 3

