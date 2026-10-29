#!/usr/bin/env bash
# Unpooler d32 m32w sweep versus the frozen board file. The prepare screen
# picks one verified point. Two repeats of 16 reps. Count the shape only when
# both repeats clear the same-run unchanged median by at least 3%.
set -u
cd /home/yannic/Documents/Repos/MuseSparkKernelChallenge
mkdir -p dev/bf16_cfg/results
md5sum dev/bf16_cfg/cand_un32.py dev/r13_hybrid/cand_r13_hybrid_frozen.py
rc=0
run() {
  python3 h200/judge_replica.py dev/bf16_cfg/cand_un32.py \
    --vs dev/r13_hybrid/cand_r13_hybrid_frozen.py \
    --no-tests \
    --check ends \
    --reps 16 \
    --kernels \
    --json "$1"
  local one=$?
  if [[ $one -ne 0 ]]; then rc=$one; fi
}
run dev/bf16_cfg/results/un32_r1.json
run dev/bf16_cfg/results/un32_r2.json
python3 dev/bf16_cfg/summarize.py unpooler dev/bf16_cfg/results/un32_r1.json dev/bf16_cfg/results/un32_r2.json || true
exit "$rc"
