#!/usr/bin/env bash
# NEWCUDA_6 step 3: paired graph-replay A/B for decode. A = the frozen candidate, B = the patched copy with
# --register-usage-level=3 / =10 (the only screened knob that changes SASS), plus the A/A (same flags, new ext name).
# 5 independent blocks per side, order alternating, verdict by dev/tools/abstat.py.
set -u
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
python3 h200/spec/newcuda6/np_ab.py run decode \
  --variant 'aa|' \
  --variant 'rul3|-Xptxas --register-usage-level=3' \
  --variant 'rul10|-Xptxas --register-usage-level=10' \
  --blocks 5 --reps 10 --outdir "${OUTDIR:-h200/results/spec/newcuda6/ab/decode}"
