#!/bin/bash
set -eu
d=$(realpath "$(dirname "$0")/..")
v=serving/m0e_v2g_20261116
work=$(mktemp -d "${DEV_JOB_SCRATCH:?}/focus.XXXXXX")
mkdir -p "$work/tests" "$work/tools" "$work/w"
cp "$v/tests/"{node_image.py,standin_wgs.py} "$work/tests/"
cp "$v/tools/node_image.sh" "$work/tools/"
python3 -B -c 'import sys; from pathlib import Path; sys.path.insert(0,sys.argv[1]); import node_checks; node_checks.install(Path(sys.argv[2]))' "$d/tests" "$work/tests"
OKC_MEM=8G dev/gpurun bash "$work/tools/node_image.sh" "$DEV_JOB_SCRATCH/graph-cand" "$work/w" "$d/evidence/focus" gpu
