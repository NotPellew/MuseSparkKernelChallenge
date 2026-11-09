#!/usr/bin/env bash
# Copy into the fresh ops dir as check_pins.sh and replace the three __..._MD5__ values with the ones in
# serving/m0e_companion_20261109_v2/REPORT.md ("Seals"). Prints ALL_PINS_VERIFIED or fails.
set -euo pipefail
printf '%s\n' \
 '39185c55ff026e66d3693a87a33c6df0  serving/m0e_companion_20261109_v2/PREREG_m0e.md' \
 '69dd6b06d306fe96ee3e2105d69d29ce  serving/m0e_companion_20261109_v2/PINS_m0e.md5' \
 '03a978f2a19f1d7f9fa156b696e808bc  serving/m0e_companion_20261109_v2/MD5SUMS_m0e' | md5sum -c -
md5sum -c --quiet serving/m0e_companion_20261109_v2/PINS_m0e.md5
(cd serving/m0e_companion_20261109_v2 && md5sum -c --quiet MD5SUMS_m0e)
md5sum -c --quiet serving/m0_20261104_realprobe/manifest/sglang_base_tree.md5
here="${BASH_SOURCE[0]:-}"
if [[ -n "$here" && -f "$here" ]]; then  # local run from the ops dir (not the remote `bash -s`): copies equal the sealed files
  for f in session.py stop_plan.py remote_preflight.sh host_memory.sh; do
    cmp -s "$(dirname "$here")/$f" "serving/m0e_companion_20261109_v2/box/operator/$f" || { echo "ops copy differs from the sealed $f" >&2; exit 1; }
  done
fi
echo ALL_PINS_VERIFIED
