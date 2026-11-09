#!/usr/bin/env bash
# v4 CPU tests on the v4 tree (make_tree.sh of patch.diff): the adapted fixtures, the dry run (now also the real
# run_selftest with its restored launches and two launch-specific defects) and the schema check. The companion tests
# run under real pytest in ../m0e_reshape_20261109_v4_companion/ (tools/ci_collect.py, tools/planted_defects.py).
#   run_tests_v4.sh <v4 tree> <log dir>
set -uo pipefail
TREE="$1"; LOG="$2"; mkdir -p "$LOG"
REPO="$(cd "$(dirname "$0")/../../.." && pwd)"; P="$REPO/serving/m0e_reshape_20261109_v4"
cd "$REPO"
export CUDA_VISIBLE_DEVICES=
rm -f "$P"/tests/out/fixtures_cpu.json "$P"/tests/out/dryrun_probe_cpu.json "$LOG/rc.txt"
date -u > "$LOG/started_utc.txt"
env OKC_NOLOCK=1 OKC_MEM=10G dev/gpurun .venv/bin/python -I -B "$P/tests/fixtures_cpu.py" --tree "$TREE" > "$LOG/fixtures_cpu.log" 2>&1; echo "fixtures rc=$?" >> "$LOG/rc.txt"
cp "$P/tests/out/fixtures_cpu.json" "$LOG/" 2>/dev/null
env OKC_NOLOCK=1 OKC_MEM=12G dev/gpurun .venv/bin/python -I -B "$P/tests/dryrun_probe_cpu.py" --tree "$TREE" > "$LOG/dryrun_probe_cpu.log" 2>&1; echo "dryrun rc=$?" >> "$LOG/rc.txt"
cp "$P/tests/out/dryrun_probe_cpu.json" "$LOG/" 2>/dev/null
python3 -I -B "$P/tests/schema_vs_dryrun.py" > "$LOG/schema_vs_dryrun.log" 2>&1; echo "schema rc=$?" >> "$LOG/rc.txt"
date -u > "$LOG/finished_utc.txt"
