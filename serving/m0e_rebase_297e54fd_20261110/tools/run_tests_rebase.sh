#!/usr/bin/env bash
# CPU tests of the rebased patch on its tree (tests/make_tree.sh of patch.diff on a full 297e54fd archive): the adapted
# fixtures, the dry run (with the real run_selftest) and the schema check. v4's runner (run_tests_v4.sh) with the new
# paths; the Python is .venv-judge (torch 2.14.1+cu130 git 5c488690 and triton 3.8.0, the versions in the new judge image
# f832b5c3, layer L30) unless PY is set. CPU only: CUDA hidden, dev/gpurun memory cap without the GPU lock, and no
# stale-lock housekeeping (OKC_SKIP_STALE_LOCK_CLEANUP=1: other sessions' build locks are left alone).
#   run_tests_rebase.sh <tree> <log dir>
set -uo pipefail
TREE="$1"; LOG="$2"; mkdir -p "$LOG"
REPO="$(cd "$(dirname "$0")/../../.." && pwd)"; P="$REPO/serving/m0e_rebase_297e54fd_20261110"
PY="${PY:-$REPO/.venv-judge/bin/python}"
cd "$REPO"
export CUDA_VISIBLE_DEVICES= OKC_SKIP_STALE_LOCK_CLEANUP=1
rm -f "$P"/tests/out/fixtures_cpu.json "$P"/tests/out/dryrun_probe_cpu.json "$LOG/rc.txt"
date -u > "$LOG/started_utc.txt"
"$PY" -c 'import sys, torch, triton; print(sys.version.split()[0], torch.__version__, torch.version.git_version, triton.__version__)' > "$LOG/python_env.txt" 2>&1
env OKC_NOLOCK=1 OKC_MEM=10G dev/gpurun "$PY" -I -B "$P/tests/fixtures_cpu.py" --tree "$TREE" > "$LOG/fixtures_cpu.log" 2>&1; echo "fixtures rc=$?" >> "$LOG/rc.txt"
cp "$P/tests/out/fixtures_cpu.json" "$LOG/" 2>/dev/null
env OKC_NOLOCK=1 OKC_MEM=12G dev/gpurun "$PY" -I -B "$P/tests/dryrun_probe_cpu.py" --tree "$TREE" > "$LOG/dryrun_probe_cpu.log" 2>&1; echo "dryrun rc=$?" >> "$LOG/rc.txt"
cp "$P/tests/out/dryrun_probe_cpu.json" "$LOG/" 2>/dev/null
python3 -I -B "$P/tests/schema_vs_dryrun.py" > "$LOG/schema_vs_dryrun.log" 2>&1; echo "schema rc=$?" >> "$LOG/rc.txt"
date -u > "$LOG/finished_utc.txt"
