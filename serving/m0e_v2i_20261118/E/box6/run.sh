#!/usr/bin/env bash
# Native host entry. No VM or provider commands.
set -Eeuo pipefail
box=$(realpath "$(dirname "$0")")
root=$(realpath "$box/../../../..")
cd "$root"
verdict=INVALID
finish() {
  rc=$?
  trap - EXIT
  if ((rc != 0)); then echo 'M0E6 VERDICT INVALID'; exit 3; fi
  echo "M0E6 VERDICT $verdict"
}
trap finish EXIT
seal=${1:?supply independently reviewed manifest MD5}
printf '%s  %s\n' "$seal" "$box/SEALED.md5" | md5sum -c
cat "$box/SEALED.md5"
md5sum -c --quiet "$box/SEALED.md5"
if [[ ${2:-} == --check && $# == 2 ]]; then verdict=SEAL_OK; exit 0; fi
[[ $# == 4 && $2 == /* && $3 == /* && $4 == /* ]]
models=$(realpath -e "$2")
receipt=$(realpath -e "$3")
out=$4
mkdir -- "$out"
cp -- "$receipt" "$out/release.json"
seconds=$(python3 -B "$box/window.py" "$out/release.json")
timeout --signal=TERM --kill-after=50 "${seconds}s" bash "$box/host.sh" "$models" "$out"
limit=$(python3 -B -c 'import json,sys; print(json.load(open(sys.argv[1]))["body_end_epoch"])' "$out/release.json")
(( $(date -u +%s) <= limit ))
verdict=CAPTURES_DURABLE
