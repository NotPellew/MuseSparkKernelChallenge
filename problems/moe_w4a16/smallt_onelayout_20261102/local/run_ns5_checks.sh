#!/usr/bin/env bash
set -u
cd /home/yannic/Documents/Repos/MuseSparkKernelChallenge
S=problems/moe_w4a16/smallt_onelayout_20261102
export OKC_SKIP_STALE_LOCK_CLEANUP=1 MAX_JOBS=1 OKC_MEM=8G
timeout 1200 dev/gpurun .venv/bin/python dev/tools/preflight.py $S/cand_sow8_ns5.py --base $S/cand_sow8_v1.py --jobs 1 > $S/cand_sow8_ns5.preflight.log 2>&1; echo "cand rc=$?"; grep -E "VERDICT|IDENTICAL|WARN|FAIL" $S/cand_sow8_ns5.preflight.log | head -5
timeout 1200 dev/gpurun .venv/bin/python dev/tools/preflight.py $S/compile_sow_ns5.py --base $S/compile_sow_v1.py --jobs 1 > $S/compile_sow_ns5.preflight.log 2>&1; echo "sow rc=$?"; grep -E "sow_kernel|VERDICT|WARN|FAIL" $S/compile_sow_ns5.preflight.log | head -8
timeout 3000 dev/gpurun .venv-judge/bin/python $S/local_sow_test.py --regimes sc6 --ns 1 --out $S/local/local_sow_test_ns1.json > $S/local/local_sow_test_ns1.log 2>&1; echo "local ns1 rc=$?"; tail -2 $S/local/local_sow_test_ns1.log
