#!/usr/bin/env bash
# Rehearse before each release on the actual PC user manager. Only the provider transport is replaced.
set -euo pipefail
umask 077
box=$(realpath "$(dirname "$0")")
folder=${1:?fresh rehearsal directory inside the run evidence or dev-job scratch}
[[ $folder == /* && ! -e $folder ]]
python3 -B "$box/provider_test.py" init "$folder"
bash "$box/arm-fuse.sh" "$folder"
cp "$folder/release.pending" "$folder/release.json"
for ((i=0;i<65;i++)); do
  [[ -f $folder/cleanup.json ]] && break
  sleep 1
done
python3 -B "$box/provider_test.py" check "$folder"

