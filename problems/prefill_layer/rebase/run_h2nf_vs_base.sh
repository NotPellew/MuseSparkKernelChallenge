#!/bin/bash
# Info only: no-fence twin versus prefill base. Not a submit gate.
cd "$(dirname "$0")/../../.."
date -u
echo "H2NF_VS_BASE_START $(date -u +%FT%TZ)"
unset AB_A_PATH AB_B_PATH AB_AA_OLD AB_AA_NEW
export AB_A_PATH="$PWD/problems/prefill_layer/rebase/cand_vj_base.py"
export AB_B_PATH="$PWD/problems/prefill_layer/rebase/cand_vj_h2_nofence.py"
python3 -u dev/tools/vj_ab.py run prefill --blocks 5 --reps 24 --out problems/prefill_layer/rebase/ab_hard2/nofence_vs_base.json
echo "AB_RC:$?"
unset AB_A_PATH AB_B_PATH AB_AA_OLD AB_AA_NEW
echo "H2NF_VS_BASE_END $(date -u +%FT%TZ)"
date -u
