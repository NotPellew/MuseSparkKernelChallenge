#!/usr/bin/env bash
# Prepare-only paired A/B of the m32w dispatch against the frozen r13 hybrid.
# judge_replica --vs times both arms in one process. Reps are forced even and
# the arm order alternates (candidate first on even reps, incumbent first on
# odd reps). Printed speedup is incumbent/candidate. summarize.py applies the
# 0.97 bar to candidate/incumbent. --check ends compares the candidate to the
# problem reference. --no-tests keeps this a timing pass. No cold-cache, so the
# second arm reuses the shared extension cache.
set -u
cd /home/yannic/Documents/Repos/MuseSparkKernelChallenge
mkdir -p dev/bf16_m32w/results
python3 h200/judge_replica.py \
  dev/bf16_m32w/cand_m32w.py \
  --vs dev/r13_hybrid/cand_r13_hybrid_frozen.py \
  --no-tests \
  --check ends \
  --reps 8 \
  --kernels \
  --json dev/bf16_m32w/results/ab.json
rc=$?
python3 dev/bf16_m32w/summarize.py dev/bf16_m32w/results/ab.json || true
exit "$rc"
