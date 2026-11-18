#!/usr/bin/env bash
set -euo pipefail
umask 077
box=$(realpath "$(dirname "$0")")
dir=$(realpath -e "$1")
if [[ ${2:-} == --probe ]]; then
  exec python3 -B "$box/control_provider.py" probe-stop "$dir"
fi
exec python3 -B "$box/control_provider.py" close "$dir" >> "$dir/cleanup.log" 2>&1

