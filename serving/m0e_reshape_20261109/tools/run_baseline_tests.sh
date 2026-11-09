#!/usr/bin/env bash
# Baseline: the UNMODIFIED v12 CPU tests (fixtures, dry run, schema, finalizer) on the pre-reshape tree, run from a
# private copy of the v12 packet inside a scratch repo view (the tests write into their own tests/out/).
#   run_baseline_tests.sh <repo view> <pre-reshape tree> <log dir>
set -uo pipefail
RV="$1"; TREE="$2"; LOG="$3"; mkdir -p "$LOG"
REAL="$(cd "$(dirname "$0")/../../.." && pwd)"
P="$RV/serving/m0e_20261105_v12"
rm -f "$P"/tests/out/fixtures_cpu.json "$P"/tests/out/dryrun_probe_cpu.json
cd "$RV"
export CUDA_VISIBLE_DEVICES=
date -u > "$LOG/started_utc.txt"
env OKC_NOLOCK=1 OKC_MEM=10G "$REAL/dev/gpurun" "$REAL/.venv/bin/python" -I -B "$P/tests/fixtures_cpu.py" --tree "$TREE" > "$LOG/fixtures_cpu.log" 2>&1; echo "fixtures rc=$?" >> "$LOG/rc.txt"
cp "$P/tests/out/fixtures_cpu.json" "$LOG/" 2>/dev/null
env OKC_NOLOCK=1 OKC_MEM=12G "$REAL/dev/gpurun" "$REAL/.venv/bin/python" -I -B "$P/tests/dryrun_probe_cpu.py" --tree "$TREE" > "$LOG/dryrun_probe_cpu.log" 2>&1; echo "dryrun rc=$?" >> "$LOG/rc.txt"
cp "$P/tests/out/dryrun_probe_cpu.json" "$LOG/" 2>/dev/null
python3 -I -B "$P/tests/schema_vs_dryrun.py" > "$LOG/schema_vs_dryrun.log" 2>&1; echo "schema rc=$?" >> "$LOG/rc.txt"
"$REAL/.venv/bin/python" -I -B "$P/tests/test_finalizer.py" > "$LOG/test_finalizer.log" 2>&1; echo "finalizer rc=$?" >> "$LOG/rc.txt"
date -u > "$LOG/finished_utc.txt"
