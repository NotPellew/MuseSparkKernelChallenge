#!/usr/bin/env bash
set -u
cd /home/yannic/Documents/Repos/MuseSparkKernelChallenge
S=problems/moe_w4a16/smallt_onelayout_20261102
D=problems/decode_layer/pubbase_20261102
export OKC_SKIP_STALE_LOCK_CLEANUP=1 MAX_JOBS=1 OKC_MEM=8G
timeout 3000 dev/gpurun .venv-judge/bin/python $S/local_decode_sow_test.py --files trx_le3,keell_le3 --out $S/local/local_decode_sow_test_le3.json > $S/local/local_decode_sow_test_le3.log 2>&1; echo "local rc=$?"; tail -3 $S/local/local_decode_sow_test_le3.log
timeout 1200 dev/gpurun .venv/bin/python dev/tools/preflight.py $S/cand_sow1_v1.py --base $S/cand_sow8_v1.py --jobs 1 > $S/cand_sow1_v1.preflight.log 2>&1; echo "moe rc=$?"; grep -E "VERDICT|IDENTICAL|FAIL|WARN" $S/cand_sow1_v1.preflight.log | head -5
timeout 3000 dev/gpurun .venv/bin/python dev/tools/preflight.py $D/trx/cand_trx_p2_sowle3.py --base $D/trx/cand_trx_p2_sow.py --jobs 1 > $D/trx/cand_trx_p2_sowle3.preflight.log 2>&1; echo "trx rc=$?"; grep -E "VERDICT|IDENTICAL|FAIL|WARN|size" $D/trx/cand_trx_p2_sowle3.preflight.log | head -5
timeout 3000 dev/gpurun .venv/bin/python dev/tools/preflight.py $D/keell/cand_keell_p3_sowle3.py --base $D/keell/cand_keell_p3_sow.py --jobs 1 > $D/keell/cand_keell_p3_sowle3.preflight.log 2>&1; echo "keell rc=$?"; grep -E "VERDICT|IDENTICAL|FAIL|WARN|size" $D/keell/cand_keell_p3_sowle3.preflight.log | head -5
