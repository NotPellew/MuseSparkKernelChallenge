#!/usr/bin/env bash
# Window C analysis (local, after the fetch): study (c)'s post_proj_read.py with ONLY its result root swapped (c_falsifier.md section 3,
# the no-file-edit invocation), plus the validity reader on the same directory.
#   bash h200/spec/windowC/post_proj_swap.sh 1400     # reads h200/results/power_cap_1400/shard62   (1300: the step-down root)
set -uo pipefail
cd "$(dirname "$0")/../../.."
L=${1:?lock MHz (1400 or 1300)}
ROOT=h200/results/power_cap_$L/shard62
[[ -d $ROOT ]] || { echo "no $ROOT"; exit 2; }
echo "== validity (c section 2.3), lock $L"
python3 -I h200/spec/windowC/lockvalid.py pair "$ROOT" --lock "$L" --out "$ROOT/verdict.json"
echo "== eight ratios (post_proj_read.py, root swapped; populations must be n=1488 / 1488 / 120 / 120 per arm and rung)"
python3 - "$ROOT" <<'PY'
import sys
p = 'dev/research/serving_waitshift_2026-10-30/post_proj_read.py'
s = open(p).read()
assert 'h200/results/serving_rehearsal/shard62' in s, 'post_proj_read.py no longer has the expected root'
s = s.replace('h200/results/serving_rehearsal/shard62', sys.argv[1])
exec(compile(s, p, 'exec'))
PY
