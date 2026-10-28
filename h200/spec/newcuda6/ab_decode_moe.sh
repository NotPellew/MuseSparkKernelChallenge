#!/usr/bin/env bash
# NEWCUDA_6 follow-up: decode A/B with --register-usage-level=3 on the MoE load_inline site ONLY (dec6moe.py), which
# is the port the SASS screen supports: the MoE kernel loses 256 instructions, the attention/bfp/olayer extensions keep
# their compiled flags. 5 blocks per side, A/A control, verdict by dev/tools/abstat.py.
set -u
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
NP_AB_B=h200/spec/newcuda6/patched/dec6moe.py \
python3 h200/spec/newcuda6/np_ab.py run decode \
  --variant 'aa|' \
  --variant 'rul3moe|-Xptxas --register-usage-level=3' \
  --blocks 5 --reps 12 --outdir "${OUTDIR:-h200/results/spec/newcuda6/ab/decode_moeonly}"
