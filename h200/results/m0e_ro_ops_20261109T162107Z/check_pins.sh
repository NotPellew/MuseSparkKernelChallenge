#!/usr/bin/env bash
# Written into the fresh ops dir as check_pins.sh by tools/prepare_ops.py, which replaces the three __..._MD5__ values with
# SEAL.json's (serving/m0e_reportonly_20261109_v2/REPORT.md, "Seals"). Prints ALL_PINS_VERIFIED or fails. Run locally from the
# ops dir and remotely as `bash -s` in the synced repo.
set -euo pipefail
printf '%s\n' \
 '401af2520c7129780b2a056288ce3838  serving/m0e_reportonly_20261109_v2/PREREG.md' \
 'bc4c5c0de6110fb51b709dcb4572b6d6  serving/m0e_reportonly_20261109_v2/PINS.md5' \
 '2176ec55c2526e1a06ee36eeb0afb1d1  serving/m0e_reportonly_20261109_v2/MD5SUMS' | md5sum -c -
md5sum -c --quiet serving/m0e_reportonly_20261109_v2/PINS.md5
(cd serving/m0e_reportonly_20261109_v2 && md5sum -c --quiet MD5SUMS)
md5sum -c --quiet serving/m0_20261104_realprobe/manifest/sglang_base_tree.md5
here="${BASH_SOURCE[0]:-}"
if [[ -n "$here" && -f "$here" ]]; then  # local run from the ops dir (not the remote `bash -s`): copies equal the sealed files
  for f in session.py stop_plan.py remote_preflight.sh host_memory.sh; do
    cmp -s "$(dirname "$here")/$f" "serving/m0e_reportonly_20261109_v2/box/operator/$f" || { echo "ops copy differs from the sealed $f" >&2; exit 1; }
  done
fi
echo ALL_PINS_VERIFIED
