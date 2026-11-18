#!/usr/bin/env bash
# Run from the repository root within the CPU-pinned dev-job and managed.sh.
set -euo pipefail
d=serving/m0e_v2i_20261118/C/box2
c=${d%/*}
log="$d/checks"
export MAX_JOBS=1 PYTHONDONTWRITEBYTECODE=1
dev-job slots
free -g
test "$(awk '/MemAvailable/{print $2}' /proc/meminfo)" -ge 10485760
seal=${1:?sealed manifest digest}
for script in "$d"/*.sh; do bash -n "$script"; done
bash "$d/run.sh" "$seal" --check > "$log/seal.log"
python3 -B "$d/release_check.py" > "$log/release.log"
python3 -B "$d/window_checks.py" > "$log/window.log"
python3 -B "$d/local_checks.py" > "$log/scorer.log"
sed 's@20261118/C/box/setup.py@20261118/C/box2/setup.py@' "$c/build/check_box_tree.sh" > "$DEV_JOB_SCRATCH/tree-c2.sh"
bash "$DEV_JOB_SCRATCH/tree-c2.sh" > "$log/tree.log"
python3 -B - "$c/tests/parent_trace_replay.py" <<'PY' > "$log/trace.log"
from pathlib import Path
import sys
p=Path(sys.argv[1]).resolve()
source=p.read_text()
assert source.count('PACKET / "box"') == 1
exec(compile(source.replace('PACKET / "box"', 'PACKET / "box2"'), str(p), "exec"), {"__file__":str(p)})
PY
OKC_MEM=8G dev/gpurun "$PWD/.venv-judge/bin/python" -B "$d/stub_gpu.py" > "$log/gpu.log"
echo RETRY_LOCAL_CHECKS_PASS
