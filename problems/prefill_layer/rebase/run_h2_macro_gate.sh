#!/bin/bash
# Prefill hard2 macro gate. No set -e. No twin. A/B is versus the base.
# Queued as: bash problems/prefill_layer/rebase/run_h2_macro_gate.sh
cd "$(dirname "$0")/../../.."
date -u
echo "H2MACRO_GATE_START $(date -u +%FT%TZ)"

python3 -u problems/prefill_layer/rebase/vj_gate_h2.py numeric problems/prefill_layer/rebase/cand_vj_hard2.py hard2
echo "NUMERIC_RC:$?"
python3 -u problems/prefill_layer/rebase/vj_gate_h2.py soak problems/prefill_layer/rebase/cand_vj_hard2.py hard2
echo "SOAK_RC:$?"

mkdir -p problems/prefill_layer/rebase/ab_hard2
unset AB_A_PATH AB_B_PATH AB_AA_OLD AB_AA_NEW
export AB_A_PATH="$PWD/problems/prefill_layer/rebase/cand_vj_base.py"
export AB_B_PATH="$PWD/problems/prefill_layer/rebase/cand_vj_hard2.py"
python3 -u dev/tools/vj_ab.py run prefill --blocks 5 --reps 24 --out problems/prefill_layer/rebase/ab_hard2/h2macro_vs_base.json
echo "AB_BASE_RC:$?"
unset AB_A_PATH AB_B_PATH AB_AA_OLD AB_AA_NEW

mkdir -p /tmp
SYNC_PAGE64=small compute-sanitizer --tool synccheck --print-limit 40 --kernel-name-exclude regex=flash \
  python3 -u problems/prefill_layer/rebase/vj_sync.py problems/prefill_layer/rebase/cand_vj_hard2.py \
  > /tmp/prefill_h2macro_sync.log 2>&1
echo "SYNC_SAN_RC:$?"
python3 -u problems/prefill_layer/rebase/vj_sync.py --sync-log /tmp/prefill_h2macro_sync.log
echo "SYNC_RC:$?"

echo "H2MACRO_GATE_END $(date -u +%FT%TZ)"
date -u
