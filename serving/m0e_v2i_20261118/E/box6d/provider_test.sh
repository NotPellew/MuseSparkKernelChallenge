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
unit=$(cat "$folder/fuse.intent")
systemctl --user daemon-reload
for suffix in service timer; do
    name="$unit.$suffix"
    file="$HOME/.config/systemd/user/$name"
    test -f "$file"
    [[ $(systemctl --user show "$name" -p FragmentPath --value) == "$file" ]]
    [[ $(systemctl --user is-enabled "$name") == enabled ]]
done
[[ $(systemctl --user is-active "$unit.timer") == active ]]
echo "PASS persistent timer and service remained enabled at their on-disk paths after daemon-reload"
for ((i=0;i<65;i++)); do
  [[ -f $folder/cleanup.json ]] && break
  sleep 1
done
python3 -B "$box/provider_test.py" check "$folder"

