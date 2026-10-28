#!/bin/bash
# A/B: hard1 (attn_fwd_sk setmaxnreg kept) vs the same file with those four
# instructions removed. No set -e. Not an exact check. hard1 stays the freeze.
# Queued as: bash problems/prefill_layer/rebase/lab/run_h1_smnr.sh
cd "$(dirname "$0")/../../../.."
date -u
echo "H1_SMNR_START $(date -u +%FT%TZ)"
python3 -u problems/prefill_layer/rebase/lab/h1_smnr.py
gen=$?
echo "GEN_RC:$gen"
if [ "$gen" != 0 ]; then exit "$gen"; fi
md5sum problems/prefill_layer/rebase/cand_vj_hard1.py problems/prefill_layer/rebase/lab/h1smnr/nosmnr.py

mkdir -p problems/prefill_layer/rebase/ab_hard1
unset AB_A_PATH AB_B_PATH AB_AA_OLD AB_AA_NEW
export AB_A_PATH="$PWD/problems/prefill_layer/rebase/cand_vj_hard1.py"
export AB_B_PATH="$PWD/problems/prefill_layer/rebase/lab/h1smnr/nosmnr.py"
export AB_AA_OLD="okc_prefill_moe_"
export AB_AA_NEW="okc_prefill_moeaa_"
python3 -u dev/tools/vj_ab.py run prefill --blocks 5 --reps 24 --out problems/prefill_layer/rebase/ab_hard1/smnr_off_vs_hard1.json
ab=$?
echo "AB_RC:$ab"
unset AB_A_PATH AB_B_PATH AB_AA_OLD AB_AA_NEW
echo "H1_SMNR_END $(date -u +%FT%TZ)"
date -u
exit "$ab"
