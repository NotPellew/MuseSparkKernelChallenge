#!/usr/bin/env bash
# A private copy of exactly the repo paths ev1's offline proofs read (tools/run_tests_ev1.sh runs from it, so this packet's
# files are never written by a test run). The copy's root stands for the repo: every suite resolves paths from there.
#   bash serving/m0e_20261112_ev3/tools/make_mirror.sh <new empty dir>
set -euo pipefail
DST="$1"
REPO="$(cd "$(dirname "$0")/../../.." && pwd)"
[[ ! -e "$DST" || -z "$(ls -A "$DST")" ]] || { echo "want a new or empty dir" >&2; exit 2; }
mkdir -p "$DST"
cd "$REPO"
paths=(
  serving/m0e_20261112_ev3                               # the packet (its tests/out is not copied, below)
  serving/m0e_20261112_ev2                               # ev3's base: P11 (ev3 = ev2 but the listed files), the ev2 fail-first
  serving/m0e_20261112_ev1                               # the ev1 fail-first (Sol's ev1 record cases)
  serving/m0e_20261111_v23                               # P2 (its seals), P3/P4 (the derived files' v23 sources)
  serving/m0e_v2c_20261111/patch.diff serving/m0e_v2c_20261111/MD5SUMS   # P1
  serving/m0e_reshape_20261109_v4_companion/test         # P5 (the companion's sources)
  serving/m0e_companion_20261109_v3/tools serving/m0e_companion_20261109_v3/manifest   # the old parser (fail-first FF1-FF3)
  serving/m0_20261104_realprobe/box serving/m0_20261104_realprobe/manifest           # rp_lib, hfrange, the realprobe manifest
  serving/m0_20261104_gate/box/gate_lib.py serving/m0_20261104_gate/manifest/fetch_plan.json   # v23's PINS; make_plan_ev1
  serving/tools/tiny_muse_297e54fd serving/tools/tiny_muse/client.py                  # v23's PINS (P2)
  serving/m0e_20261105_v6/box/idle_guard.sh serving/m0e_20261105_v7/box/idle_guard.py serving/m0e_20261105_v8/box/idle_guard.py
  serving/m0e_20261105_v9/box/idle_guard.py serving/m0e_20261105_v10/box/idle_guard.py serving/m0e_20261105_v11/box/idle_guard.py
  h200/h100_cloud_init.yaml h200/results/rintv4_p7_i4obsv4_20261101T174647Z_control/api_final_close.stdout   # idle checks
  dev/gpurun dev/gpu_shared_lock.sh
)
for p in "${paths[@]}"; do
  [[ -e "$p" ]] || { echo "missing: $p" >&2; exit 3; }
  mkdir -p "$DST/$(dirname "$p")"
  rsync -a --exclude __pycache__ --exclude /m0e_20261112_ev3/tests/out --exclude /m0e_20261112_ev1/tests/out --exclude /m0e_20261112_ev2/tests/out "$p" "$DST/$(dirname "$p")/"   # no test outputs, no caches
done
chmod -R u+rwX "$DST"
echo "MIRROR_OK $(find "$DST" -type f | wc -l) files"
