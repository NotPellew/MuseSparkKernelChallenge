#!/usr/bin/env bash
# Copy into the fresh ops dir as check_pins.sh and replace the three __..._MD5__ values with the ones in
# serving/m0e_20261110_v17/REPORT.md ("Seals"). Prints ALL_PINS_VERIFIED or fails.
set -euo pipefail
printf '%s\n' \
 '__PREREG_MD5__  serving/m0e_20261110_v17/PREREG_m0e.md' \
 '__PINS_MD5__  serving/m0e_20261110_v17/PINS_m0e.md5' \
 '__MD5SUMS_MD5__  serving/m0e_20261110_v17/MD5SUMS_m0e' | md5sum -c -
md5sum -c --quiet serving/m0e_20261110_v17/PINS_m0e.md5
(cd serving/m0e_20261110_v17 && md5sum -c --quiet MD5SUMS_m0e)
# v17: no serving/sglang check: that tree is no longer an input (the launcher md5-checks the base tree it builds from the
# pinned image against manifest/base_297e54fd.md5, which PINS_m0e.md5 pins)
here="${BASH_SOURCE[0]:-}"
if [[ -n "$here" && -f "$here" ]]; then  # local run from the ops dir (not the remote `bash -s`): copies equal the sealed files
  for f in session.py stop_plan.py remote_preflight.sh host_memory.sh; do
    cmp -s "$(dirname "$here")/$f" "serving/m0e_20261110_v17/box/operator/$f" || { echo "ops copy differs from the sealed $f" >&2; exit 1; }
  done
fi
echo ALL_PINS_VERIFIED
