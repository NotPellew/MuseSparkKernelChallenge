#!/usr/bin/env bash
# Lab-only A/A. cand_aa.py is the board file with load_inline names prefixed
# aa0_. It is not a judge baseline. Two repeats, 16 reps, same --vs order as
# the config jobs. summarize.py reports the harness lean and counts nothing.
set -u
cd /home/yannic/Documents/Repos/MuseSparkKernelChallenge
mkdir -p dev/bf16_cfg/results
md5sum dev/bf16_cfg/cand_aa.py dev/r13_hybrid/cand_r13_hybrid_frozen.py
rc=0
run() {
  python3 h200/judge_replica.py dev/bf16_cfg/cand_aa.py \
    --vs dev/r13_hybrid/cand_r13_hybrid_frozen.py \
    --no-tests \
    --check ends \
    --reps 16 \
    --kernels \
    --json "$1"
  local one=$?
  if [[ $one -ne 0 ]]; then rc=$one; fi
}
run dev/bf16_cfg/results/aa_r1.json
run dev/bf16_cfg/results/aa_r2.json
python3 dev/bf16_cfg/summarize.py aa dev/bf16_cfg/results/aa_r1.json dev/bf16_cfg/results/aa_r2.json || true
exit "$rc"
