#!/bin/bash
# Prefill hard1 elect.sync A/B versus hard1. No set -e. Labs only. Does not exact-check.
# hard1 stays the freeze. Queued as: bash problems/prefill_layer/rebase/lab/run_h1_elect.sh
cd "$(dirname "$0")/../../../.."
date -u
echo "H1_ELECT_START $(date -u +%FT%TZ)"
python3 -u problems/prefill_layer/rebase/lab/h1_elect.py
gen=$?
echo "GEN_RC:$gen"
if [ "$gen" != 0 ]; then exit "$gen"; fi
md5sum problems/prefill_layer/rebase/cand_vj_hard1.py problems/prefill_layer/rebase/lab/h1elect/elect.py

mkdir -p problems/prefill_layer/rebase/ab_hard1
unset AB_A_PATH AB_B_PATH AB_AA_OLD AB_AA_NEW
export AB_A_PATH="$PWD/problems/prefill_layer/rebase/cand_vj_hard1.py"
export AB_B_PATH="$PWD/problems/prefill_layer/rebase/lab/h1elect/elect.py"
export AB_AA_OLD="okc_prefill_moe_"
export AB_AA_NEW="okc_prefill_moeaa_"
python3 -u dev/tools/vj_ab.py run prefill --blocks 5 --reps 24 --out problems/prefill_layer/rebase/ab_hard1/elect_vs_hard1.json
ab=$?
echo "AB_RC:$ab"
unset AB_A_PATH AB_B_PATH AB_AA_OLD AB_AA_NEW
echo "H1_ELECT_END $(date -u +%FT%TZ)"
date -u
exit "$ab"
