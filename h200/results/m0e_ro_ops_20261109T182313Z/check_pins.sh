#!/usr/bin/env bash
# Written into the fresh ops dir as check_pins.sh by tools/prepare_ops.py, which replaces the three __..._MD5__ values with
# SEAL.json's (serving/m0e_reportonly_20261109_v3/REPORT.md, "Seals"). Prints ALL_PINS_VERIFIED or fails. Run locally from the
# ops dir and remotely as `bash -s` in the synced repo.
set -euo pipefail
printf '%s\n' \
 '46a963f1b03da07eaebad0c97658be9b  serving/m0e_reportonly_20261109_v3/PREREG.md' \
 '1cd071e2fa8c3c06d71dbe4702449df3  serving/m0e_reportonly_20261109_v3/PINS.md5' \
 '6db2223039751f75962356dc7fc803bf  serving/m0e_reportonly_20261109_v3/MD5SUMS' | md5sum -c -
md5sum -c --quiet serving/m0e_reportonly_20261109_v3/PINS.md5
(cd serving/m0e_reportonly_20261109_v3 && md5sum -c --quiet MD5SUMS)
md5sum -c --quiet serving/m0_20261104_realprobe/manifest/sglang_base_tree.md5
here="${BASH_SOURCE[0]:-}"
if [[ -n "$here" && -f "$here" ]]; then  # local run from the ops dir (not the remote `bash -s`): copies equal the sealed files
  for f in session.py stop_plan.py remote_preflight.sh host_memory.sh; do
    cmp -s "$(dirname "$here")/$f" "serving/m0e_reportonly_20261109_v3/box/operator/$f" || { echo "ops copy differs from the sealed $f" >&2; exit 1; }
  done
fi
echo ALL_PINS_VERIFIED
