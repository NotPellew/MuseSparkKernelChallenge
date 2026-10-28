#!/bin/bash
# Prefill hard2b gate. No set -e. A/B is versus the base. Not a freeze by itself.
# The 13.0 SASS job decides whether a clean NOISE result may be exact-checked.
# Queued as: bash problems/prefill_layer/rebase/run_h2b_gate.sh
cd "$(dirname "$0")/../../.."
date -u
echo "H2B_GATE_START $(date -u +%FT%TZ)"
md5sum problems/prefill_layer/rebase/cand_vj_hard2b.py problems/prefill_layer/rebase/cand_vj_base.py

python3 -u problems/prefill_layer/rebase/vj_gate_h2.py numeric problems/prefill_layer/rebase/cand_vj_hard2b.py hard2b
echo "NUMERIC_RC:$?"
python3 -u problems/prefill_layer/rebase/vj_gate_h2.py soak problems/prefill_layer/rebase/cand_vj_hard2b.py hard2b
echo "SOAK_RC:$?"

mkdir -p problems/prefill_layer/rebase/ab_hard2
unset AB_A_PATH AB_B_PATH AB_AA_OLD AB_AA_NEW
export AB_A_PATH="$PWD/problems/prefill_layer/rebase/cand_vj_base.py"
export AB_B_PATH="$PWD/problems/prefill_layer/rebase/cand_vj_hard2b.py"
python3 -u dev/tools/vj_ab.py run prefill --blocks 5 --reps 24 --out problems/prefill_layer/rebase/ab_hard2/h2b_vs_base.json
echo "AB_BASE_RC:$?"
unset AB_A_PATH AB_B_PATH AB_AA_OLD AB_AA_NEW

mkdir -p /tmp
SYNC_PAGE64=small compute-sanitizer --tool synccheck --print-limit 40 --kernel-name-exclude regex=flash \
  python3 -u problems/prefill_layer/rebase/vj_sync.py problems/prefill_layer/rebase/cand_vj_hard2b.py \
  > /tmp/prefill_h2b_sync.log 2>&1
echo "SYNC_SAN_RC:$?"
python3 -u problems/prefill_layer/rebase/vj_sync.py --sync-log /tmp/prefill_h2b_sync.log
echo "SYNC_RC:$?"

echo "H2B_GATE_END $(date -u +%FT%TZ)"
date -u
