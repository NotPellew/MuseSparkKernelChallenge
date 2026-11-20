#!/usr/bin/env bash
# Runs in okc_dev and holds the exclusive GPU lane for the host container.
set -Eeuo pipefail
box=$(cd -- "$(dirname -- "$0")" && pwd -P)
repo=$(cd "$box/../../../.." && pwd -P)
source "$box/config.sh"
source "$box/seal_check.sh"
seal=${1:?expected release seal}
invalid() { echo "PR4A VERDICT INVALID $*"; exit 3; }
verify_seal "$seal" || invalid 'seal mismatch'
cat "$box/SEALED.md5"
gate="$repo/$gate_rel"
mkdir "$gate" || invalid 'gate already exists'
if (( EUID == 0 )); then chown --reference="$repo" "$gate"; fi
chmod 0755 "$gate"
printf '%s %s\n' "$seal" "$(date +%s)" > "$gate/ready.tmp"
mv -T "$gate/ready.tmp" "$gate/ready"
join_by=$(( $(date +%s) + 180 ))
while [[ ! -f "$gate/started" ]]; do
    (( $(date +%s) < join_by )) || invalid 'host did not join within 180 seconds'
    sleep 1
done
read -r joined deadline < "$gate/started"
[[ $joined == "$seal" && $deadline =~ ^[0-9]{10}$ ]] || invalid 'bad host handoff'
guard_end=$((deadline - cap + work_end + 180))
while [[ ! -f "$gate/done" ]]; do
    (( $(date +%s) < guard_end )) || invalid 'host did not publish a result'
    sleep 2
done
read -r result < "$gate/done"
if [[ $result == 0 && -s "$repo/$evidence_rel/packet/finished-utc.txt" &&
      -s "$repo/$evidence_rel/packet/timing.json" && -s "$repo/$evidence_rel/packet/profile_phase_us.json" ]]; then
    echo 'PR4A VERDICT VALID'
    exit 0
fi
invalid "host exit $result; see host.log and checkpointed packet"
