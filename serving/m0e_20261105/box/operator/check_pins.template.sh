#!/usr/bin/env bash
# Copy into the fresh ops dir as check_pins.sh and replace the three __..._MD5__ values with the ones in
# serving/m0e_20261105/REPORT.md ("Seals"). Prints ALL_PINS_VERIFIED or fails.
set -euo pipefail
printf '%s\n' \
 '__PREREG_MD5__  serving/m0e_20261105/PREREG_m0e.md' \
 '__PINS_MD5__  serving/m0e_20261105/PINS_m0e.md5' \
 '__MD5SUMS_MD5__  serving/m0e_20261105/MD5SUMS_m0e' | md5sum -c -
md5sum -c --quiet serving/m0e_20261105/PINS_m0e.md5
(cd serving/m0e_20261105 && md5sum -c --quiet MD5SUMS_m0e)
md5sum -c --quiet serving/m0_20261104_realprobe/manifest/sglang_base_tree.md5
echo ALL_PINS_VERIFIED
