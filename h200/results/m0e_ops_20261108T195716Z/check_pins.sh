#!/usr/bin/env bash
# Copy into the fresh ops dir as check_pins.sh and replace the three __..._MD5__ values with the ones in
# serving/m0e_20261105_v12/REPORT.md ("Seals"). Prints ALL_PINS_VERIFIED or fails.
set -euo pipefail
printf '%s\n' \
 '6593a4c930902270be498d62f5db587e  serving/m0e_20261105_v12/PREREG_m0e.md' \
 '8d9fafc0fcd9dc6523965f0c2f2b548e  serving/m0e_20261105_v12/PINS_m0e.md5' \
 'b16fcc981e4df958404c17f068a15ab8  serving/m0e_20261105_v12/MD5SUMS_m0e' | md5sum -c -
md5sum -c --quiet serving/m0e_20261105_v12/PINS_m0e.md5
(cd serving/m0e_20261105_v12 && md5sum -c --quiet MD5SUMS_m0e)
md5sum -c --quiet serving/m0_20261104_realprobe/manifest/sglang_base_tree.md5
here="${BASH_SOURCE[0]:-}"
if [[ -n "$here" && -f "$here" ]]; then  # local run from the ops dir (not the remote `bash -s`): copies equal the sealed files
  for f in session.py stop_plan.py remote_preflight.sh host_memory.sh; do
    cmp -s "$(dirname "$here")/$f" "serving/m0e_20261105_v12/box/operator/$f" || { echo "ops copy differs from the sealed $f" >&2; exit 1; }
  done
fi
echo ALL_PINS_VERIFIED
