#!/usr/bin/env bash
# PC operator. This creates only fresh disks, a capped pricing policy, and a stopped VM.
set -euo pipefail
set +x
umask 077
dir=${CONTROL_DIR:?fresh absolute PC evidence directory}
box=$(realpath "$(dirname "$0")")
if [[ ${1:-} == --cleanup ]]; then
  exec python3 -B "$box/control_provider.py" abandon "$dir"
fi
[[ $# == 0 && $dir == /* && ! -e $dir ]]
: "${PROJECT:?}" "${TENANT:?}" "${SUBNET:?}" "${PROVISION_PROFILE:?}" "${CONTROL_PROFILE:?}"
if ! python3 -B "$box/control_provider.py" provision "$dir"; then
  if [[ -s $dir/owned.json ]]; then python3 -B "$box/control_provider.py" abandon "$dir"; fi
  exit 1
fi

