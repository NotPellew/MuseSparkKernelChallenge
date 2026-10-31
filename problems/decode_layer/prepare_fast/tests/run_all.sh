#!/usr/bin/env bash
# CPU-only: no torch, no GPU, no compiler. Run from anywhere:  OKC_NOLOCK=1 dev/gpurun problems/decode_layer/prepare_fast/tests/run_all.sh
set -euo pipefail
cd "$(dirname "$0")/.."
python3 -m unittest tests.test_sched tests.test_generator tests.test_lifecycle 2>&1 | grep -v '^\[np\|^\[prep2\|^\[path\|^\[gld\|^bfp disabled\|^fallback (no sgl\|^\.*\[prep2\]' | tail -15
