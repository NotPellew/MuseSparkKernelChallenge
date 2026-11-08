#!/usr/bin/env bash
set -euo pipefail
printf '%s\n' 'e69a21ad9ac4519b34ae7fb2e2db642a  serving/m0e_offline_20261108_v4/PREREG.md' | md5sum -c -
printf '%s\n' 'a6b497902cee8062f1431341f52a5955  serving/m0e_offline_20261108_v4/PINS.md5' | md5sum -c -
printf '%s\n' 'b44ad8b51be0e452bdf158aa0328b0ea  serving/m0e_offline_20261108_v4/MD5SUMS' | md5sum -c -
md5sum -c --quiet serving/m0e_offline_20261108_v4/PINS.md5
(cd serving/m0e_offline_20261108_v4 && md5sum -c --quiet MD5SUMS)
here="${BASH_SOURCE[0]:-}"
if [[ -n "$here" && -f "$here" ]]; then
  for f in session.py stop_plan.py remote_preflight.sh host_memory.sh fuse_fetch.sh bounded.py emergency_stop.py; do cmp -s "$(dirname "$here")/$f" "serving/m0e_offline_20261108_v4/box/operator/$f"; done
fi
echo ALL_PINS_VERIFIED
