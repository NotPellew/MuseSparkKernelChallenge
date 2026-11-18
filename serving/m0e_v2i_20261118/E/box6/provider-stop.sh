#!/usr/bin/env bash
# Installed on a separate Nebius CPU controller. No command here starts a VM.
set -u -o pipefail
id=${1:?instance ID}
deadline=${2:?deadline}
cli=${3:-/usr/local/bin/nebius}
[[ $id =~ ^[a-zA-Z0-9_-]+$ && $deadline =~ ^[0-9]+$ && -x $cli ]] || exit 2
while :; do
  state=$(timeout 12 "$cli" compute instance get --id "$id" --format json |
    python3 -c 'import json,sys; print(json.load(sys.stdin)["status"]["state"].upper())') || state=UNKNOWN
  printf '%s %s %s\n' "$(date -u +%FT%TZ)" "$id" "$state"
  [[ $state != STOPPED ]] || exit 0
  if [[ $state != STOPPING ]]; then
    timeout 12 "$cli" compute instance stop --id "$id" --async >/dev/null || :
  fi
  if (( $(date -u +%s) >= deadline )); then echo "DEADLINE EXCEEDED; escalate to operator" >&2; fi
  sleep 3
done
