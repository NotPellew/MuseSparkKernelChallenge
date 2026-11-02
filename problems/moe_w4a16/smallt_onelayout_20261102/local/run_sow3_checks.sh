#!/usr/bin/env bash
set -u
cd /home/yannic/Documents/Repos/MuseSparkKernelChallenge
S=problems/moe_w4a16/smallt_onelayout_20261102
export OKC_SKIP_STALE_LOCK_CLEANUP=1 MAX_JOBS=1 OKC_MEM=8G
timeout 3000 dev/gpurun .venv-judge/bin/python $S/local_decode_sow_test.py --files keell_sow3 --out $S/local/local_decode_sow_test_sow3.json > $S/local/local_decode_sow_test_sow3.log 2>&1; echo "local rc=$?"; tail -2 $S/local/local_decode_sow_test_sow3.log
