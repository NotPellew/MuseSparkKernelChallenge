#!/usr/bin/env bash
# Exact guest entry. The PC controller owns provider operations.
set -Eeuo pipefail
box=$(realpath "$(dirname "$0")")
root=$(realpath "$box/../../../..")
cd "$root"
seal=${1:?reviewed manifest MD5}
verdict=INVALID
finish() {
  rc=$?
  trap - EXIT
  if ((rc)); then echo 'M0E6B VERDICT INVALID'; exit 3; fi
  echo "M0E6B VERDICT $verdict"
}
trap finish EXIT
[[ $seal =~ ^[a-f0-9]{32}$ ]]
printf '%s  %s\n' "$seal" "$box/SEALED.md5" | md5sum -c
cat "$box/SEALED.md5"
md5sum -c --quiet "$box/SEALED.md5"
if [[ $# == 2 && $2 == --check ]]; then verdict=SEAL_OK; exit 0; fi
[[ $# == 4 && $2 == /mnt/muse6/models && $3 == /mnt/muse6/release.json && $4 == /mnt/muse6/results/m0ee6b_20261118_measure ]]
[[ $EUID == 0 ]]
mountpoint -q /mnt/muse6
models=$2
out=$4
mkdir -p -- "$(dirname "$out")"
mkdir -- "$out"
cp -- "$3" "$out/release.json"
seconds=$(python3 -B "$box/window.py" "$out/release.json")
python3 -B -c 'import json,sys; assert json.load(open(sys.argv[1]))["packet_md5"]==sys.argv[2]' "$3" "$seal"
# GNU timeout puts this whole body (including boot downloads) in a private process group.
timeout --signal=TERM --kill-after=20 "${seconds}s" bash -euo pipefail -c '
  box=$1; models=$2; out=$3
  python3 -Bu "$box/cold.py" "$models" "$out"
  bash "$box/host.sh" "$models" "$out"
' bash "$box" "$models" "$out"
limit=$(python3 -B -c 'import json,sys; print(json.load(open(sys.argv[1]))["body_end_epoch"])' "$out/release.json")
(( $(date -u +%s) <= limit ))
date -u +%s > "$out/BODY_COMPLETE"
sync -f "$out"
verdict=CAPTURES_DURABLE

