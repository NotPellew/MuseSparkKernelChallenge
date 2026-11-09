#!/usr/bin/env bash
# The ADAPTED copies of the v12 CPU tests (this packet's tests/, box/, tools/) on the reshaped tree.
#   run_adapted_tests.sh <reshaped tree (make_tree.sh of patch.diff)> <log dir>
set -uo pipefail
TREE="$1"; LOG="$2"; mkdir -p "$LOG"
REPO="$(cd "$(dirname "$0")/../../.." && pwd)"; P="$REPO/serving/m0e_reshape_20261109"
cd "$REPO"
export CUDA_VISIBLE_DEVICES=
rm -f "$P"/tests/out/fixtures_cpu.json "$P"/tests/out/dryrun_probe_cpu.json
date -u > "$LOG/started_utc.txt"
env OKC_NOLOCK=1 OKC_MEM=10G dev/gpurun .venv/bin/python -I -B "$P/tests/fixtures_cpu.py" --tree "$TREE" > "$LOG/fixtures_cpu.log" 2>&1; echo "fixtures rc=$?" >> "$LOG/rc.txt"
cp "$P/tests/out/fixtures_cpu.json" "$LOG/" 2>/dev/null
env OKC_NOLOCK=1 OKC_MEM=12G dev/gpurun .venv/bin/python -I -B "$P/tests/dryrun_probe_cpu.py" --tree "$TREE" > "$LOG/dryrun_probe_cpu.log" 2>&1; echo "dryrun rc=$?" >> "$LOG/rc.txt"
cp "$P/tests/out/dryrun_probe_cpu.json" "$LOG/" 2>/dev/null
python3 -I -B "$P/tests/schema_vs_dryrun.py" > "$LOG/schema_vs_dryrun.log" 2>&1; echo "schema rc=$?" >> "$LOG/rc.txt"
.venv/bin/python -I -B "$P/tests/test_finalizer.py" > "$LOG/test_finalizer.log" 2>&1; echo "finalizer rc=$?" >> "$LOG/rc.txt"
date -u > "$LOG/finished_utc.txt"
