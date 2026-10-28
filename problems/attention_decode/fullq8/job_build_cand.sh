#!/usr/bin/env bash
# CPU lane: compile a candidate, the hard3 base and the A/A copy of the base (no kernel launches).
#   bash job_build_cand.sh CAND.py OUTDIR
set -uo pipefail
cd "$(dirname "$0")/../../.."
export MAX_JOBS=8
python3 - "$1" "$2" <<'PY'
import sys
from pathlib import Path
sys.path[:0] = ['problems/attention_decode/fullq8', 'problems/attention_decode', 'h200']
import harness_ad as H
from ab_fq8 import BASE, aa_copy
out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
for f in (sys.argv[1], str(BASE), str(aa_copy(BASE, out))):
    H.load_module(f)._module(); print('BUILD_OK', f, flush=True)
PY
