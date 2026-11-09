#!/usr/bin/env bash
# v2 CPU tests on the one-build tree: the adapted fixtures, dry run and schema check (no finalizer test: the one-build
# patch has no SMALL_BLOCK_BOUNDS left to write), then the companion CPU tests and their planted-defect control.
#   run_tests_v2.sh <one-build tree> <scratch dir for the mutant copy> <log dir>
set -uo pipefail
TREE="$1"; WORK="$2"; LOG="$3"; mkdir -p "$LOG"
REPO="$(cd "$(dirname "$0")/../../.." && pwd)"; P="$REPO/serving/m0e_reshape_20261109_v2"
cd "$REPO"
export CUDA_VISIBLE_DEVICES=
rm -f "$P"/tests/out/fixtures_cpu.json "$P"/tests/out/dryrun_probe_cpu.json
date -u > "$LOG/started_utc.txt"
env OKC_NOLOCK=1 OKC_MEM=10G dev/gpurun .venv/bin/python -I -B "$P/tests/fixtures_cpu.py" --tree "$TREE" > "$LOG/fixtures_cpu.log" 2>&1; echo "fixtures rc=$?" >> "$LOG/rc.txt"
cp "$P/tests/out/fixtures_cpu.json" "$LOG/" 2>/dev/null
env OKC_NOLOCK=1 OKC_MEM=12G dev/gpurun .venv/bin/python -I -B "$P/tests/dryrun_probe_cpu.py" --tree "$TREE" > "$LOG/dryrun_probe_cpu.log" 2>&1; echo "dryrun rc=$?" >> "$LOG/rc.txt"
cp "$P/tests/out/dryrun_probe_cpu.json" "$LOG/" 2>/dev/null
python3 -I -B "$P/tests/schema_vs_dryrun.py" > "$LOG/schema_vs_dryrun.log" 2>&1; echo "schema rc=$?" >> "$LOG/rc.txt"
env OKC_NOLOCK=1 OKC_MEM=8G dev/gpurun .venv/bin/python -I -B "$P/companion_tests/tools/run_local_cpu.py" "$TREE" > "$LOG/companion_cpu.log" 2>&1; echo "companion rc=$?" >> "$LOG/rc.txt"
# planted-defect control on a copy: a chunk-length defect in runner.run, one bit-table entry, the damage check disabled
rm -rf "$WORK/mutant"; cp -a "$TREE" "$WORK/mutant"
M="$WORK/mutant/python/sglang/srt/layers/moe/muse_spark_wgs"
python3 -I -B - "$M" <<'PY'
import pathlib, sys
p = pathlib.Path(sys.argv[1])
for f, old, new in (("runner.py", "m1 = min(m, m0 + CHUNK_TOKENS)", "m1 = min(m, m0 + CHUNK_TOKENS - 1)"),
                    ("packing.py", "((6, 7, 8, 15), (22, 23, 24, 31)),", "((7, 6, 8, 15), (22, 23, 24, 31)),"),
                    ("admission.py", "        if damage is not None:\n            raise FastMoeIntegrityError(", "        if False:\n            raise FastMoeIntegrityError(")):
    s = (p / f).read_text(); assert s.count(old) == 1, (f, old); (p / f).write_text(s.replace(old, new))
print("mutated 3")
PY
env OKC_NOLOCK=1 OKC_MEM=8G dev/gpurun .venv/bin/python -I -B "$P/companion_tests/tools/run_local_cpu.py" "$WORK/mutant" > "$LOG/companion_cpu_mutant.log" 2>&1; echo "companion_mutant rc=$? (want 1)" >> "$LOG/rc.txt"
date -u > "$LOG/finished_utc.txt"
