#!/bin/bash
# Whole-TU cubin diff of prefill base vs hard2b. Judge nvcc via load_inline.
# Compiles only. Does not launch the candidate and does not exact-check.
cd "$(dirname "$0")/../../../.."
export CUDA_HOME=/usr/local/cuda
export PATH="$CUDA_HOME/bin:$PATH"
export TORCH_EXTENSIONS_DIR=/tmp/pf_fulltu_ext
export MAX_JOBS=8
date -u
echo "FULLTU_START $(date -u +%FT%TZ)"
python3 -u problems/prefill_layer/rebase/lab/fulltu_cubin.py
rc=$?
echo "FULLTU_RC:$rc"
date -u
exit "$rc"
