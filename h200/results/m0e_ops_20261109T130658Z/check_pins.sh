#!/usr/bin/env bash
# Copy into the fresh ops dir as check_pins.sh and replace the three __..._MD5__ values with the ones in
# serving/m0e_20261109_v16/REPORT.md ("Seals"). Prints ALL_PINS_VERIFIED or fails.
set -euo pipefail
printf '%s\n' \
 'd7eb8e2320302a198e324ac53503b805  serving/m0e_20261109_v16/PREREG_m0e.md' \
 '21a7e352b67796e80e12f47b5fbc2aad  serving/m0e_20261109_v16/PINS_m0e.md5' \
 'd5d155e1bfc41c862d1add51d4cc367e  serving/m0e_20261109_v16/MD5SUMS_m0e' | md5sum -c -
md5sum -c --quiet serving/m0e_20261109_v16/PINS_m0e.md5
(cd serving/m0e_20261109_v16 && md5sum -c --quiet MD5SUMS_m0e)
md5sum -c --quiet serving/m0_20261104_realprobe/manifest/sglang_base_tree.md5
here="${BASH_SOURCE[0]:-}"
if [[ -n "$here" && -f "$here" ]]; then  # local run from the ops dir (not the remote `bash -s`): copies equal the sealed files
  for f in session.py stop_plan.py remote_preflight.sh host_memory.sh; do
    cmp -s "$(dirname "$here")/$f" "serving/m0e_20261109_v16/box/operator/$f" || { echo "ops copy differs from the sealed $f" >&2; exit 1; }
  done
fi
echo ALL_PINS_VERIFIED
