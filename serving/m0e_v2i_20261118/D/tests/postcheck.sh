#!/bin/bash
set -euo pipefail
d=$(realpath "$(dirname "$0")/..")
export V2I_STAGE_DIR=${V2I_STAGE_DIR:-d_release}
e="$d/evidence"
dev-job slots
free -g
test "$(awk '/MemAvailable/{print $2}' /proc/meminfo)" -ge 10485760
bash "$d/tests/upstream.sh" --topology > "$e/upstream-topology.log" 2>&1
python3 -B "$d/analysis/summary.py"
OKC_MEM=8G dev/gpurun python3 -B "$d/analysis/bandwidth.py" > "$e/device-bandwidth.json"
python3 -B "$d/tests/build.py" --check
python3 -I -B "$d/tests/pins.py"
(cd "$DEV_JOB_SCRATCH/$V2I_STAGE_DIR/tree_v2g" && md5sum -c "$d/evidence/tree.md5")
python3 -B "$d/tests/live_rules.py" > "$e/rules-release.txt"
python3 -B "$d/analysis/archive.py"
echo D_POSTCHECK_PASS
