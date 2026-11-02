#!/usr/bin/env bash
set -u
cd /home/yannic/Documents/Repos/MuseSparkKernelChallenge
S=problems/moe_w4a16/smallt_onelayout_20261102
D=problems/decode_layer/pubbase_20261102/keell
OKC_SKIP_STALE_LOCK_CLEANUP=1 MAX_JOBS=1 OKC_MEM=8G timeout 3000 dev/gpurun .venv-judge/bin/python $S/local_decode_sow_test.py --files keell --out $S/local/local_decode_sow_test_keell.json > $S/local/local_decode_sow_test_keell.log 2>&1
echo "local rc=$?"
tail -3 $S/local/local_decode_sow_test_keell.log
OKC_SKIP_STALE_LOCK_CLEANUP=1 MAX_JOBS=1 OKC_MEM=8G timeout 2400 dev/gpurun .venv/bin/python dev/tools/preflight.py $D/compile_sow_keell_p3.py --jobs 1 > $D/compile_sow_keell_p3.preflight.log 2>&1
echo "adapter rc=$?"
grep -E "sow_kernel|VERDICT" $D/compile_sow_keell_p3.preflight.log
OKC_SKIP_STALE_LOCK_CLEANUP=1 MAX_JOBS=1 OKC_MEM=8G timeout 3600 dev/gpurun .venv/bin/python dev/tools/preflight.py $D/cand_keell_p3_sow.py --base $D/cand_keell_p3.py --jobs 1 > $D/cand_keell_p3_sow.preflight.log 2>&1
echo "dropin rc=$?"
grep -E "VERDICT|IDENTICAL|WARN|FAIL" $D/cand_keell_p3_sow.preflight.log | head
