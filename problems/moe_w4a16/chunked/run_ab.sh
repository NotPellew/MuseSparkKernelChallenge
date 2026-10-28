#!/bin/bash
set -e
cd "$(dirname "$0")/../../.."
unset AB_A_PATH AB_B_PATH AB_AA_OLD AB_AA_NEW
export AB_A_PATH="$PWD/problems/moe_w4a16/chunked/cand_chunked_base.py"
export AB_B_PATH="$PWD/problems/moe_w4a16/chunked/cand_chunked.py"
export AB_AA_OLD='name=f"okc_moe_w4a16_v216h3_'
export AB_AA_NEW='name=f"okc_moe_w4a16_chunkaa_'
python3 -u problems/moe_w4a16/chunked/ab_chunked.py run moe --blocks 5 --reps 24 \
  --out problems/moe_w4a16/chunked/results/chunked_ab.json
python3 -u problems/moe_w4a16/chunked/analyze_ab.py \
  problems/moe_w4a16/chunked/results/chunked_ab.json
