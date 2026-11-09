#!/usr/bin/env bash
# Copy into the fresh ops dir as check_pins.sh and replace the three __..._MD5__ values with the ones in
# serving/m0e_companion_20261109_v3/REPORT.md ("Seals"). Prints ALL_PINS_VERIFIED or fails.
set -euo pipefail
printf '%s\n' \
 'ac235dd14710844383d81838d39e90d9  serving/m0e_companion_20261109_v3/PREREG_m0e.md' \
 '14a97e0a087949e5b36ee1d9c702bd85  serving/m0e_companion_20261109_v3/PINS_m0e.md5' \
 'f148ca596c2869dcc064a118924c1063  serving/m0e_companion_20261109_v3/MD5SUMS_m0e' | md5sum -c -
md5sum -c --quiet serving/m0e_companion_20261109_v3/PINS_m0e.md5
(cd serving/m0e_companion_20261109_v3 && md5sum -c --quiet MD5SUMS_m0e)
md5sum -c --quiet serving/m0_20261104_realprobe/manifest/sglang_base_tree.md5
here="${BASH_SOURCE[0]:-}"
if [[ -n "$here" && -f "$here" ]]; then  # local run from the ops dir (not the remote `bash -s`): copies equal the sealed files
  for f in session.py stop_plan.py remote_preflight.sh host_memory.sh; do
    cmp -s "$(dirname "$here")/$f" "serving/m0e_companion_20261109_v3/box/operator/$f" || { echo "ops copy differs from the sealed $f" >&2; exit 1; }
  done
fi
echo ALL_PINS_VERIFIED
