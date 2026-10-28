#!/bin/bash
# Recompare the cubins job 0366 already built. No compile, no kernel launch.
cd "$(dirname "$0")/../../../.."
export PATH="/usr/local/cuda/bin:$PATH"
date -u
echo "FULLTU_RE_START $(date -u +%FT%TZ)"
python3 -u problems/prefill_layer/rebase/lab/fulltu_cubin.py --recompare
rc=$?
echo "FULLTU_RE_RC:$rc"
date -u
exit "$rc"
