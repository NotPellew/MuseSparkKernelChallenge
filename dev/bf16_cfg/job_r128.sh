#!/usr/bin/env bash
# Router m128 S=16 and m256 S=8 versus the frozen board file. Two repeats of
# 16 reps. judge_replica alternates replay order. A shape counts only when
# both repeats beat the same-run median of the unchanged shapes. Pass the A/A
# jsons to summarize.py --aa once that job has finished.
set -u
cd /home/yannic/Documents/Repos/MuseSparkKernelChallenge
mkdir -p dev/bf16_cfg/results
md5sum dev/bf16_cfg/cand_r128.py dev/r13_hybrid/cand_r13_hybrid_frozen.py
rc=0
run() {
  python3 h200/judge_replica.py dev/bf16_cfg/cand_r128.py \
    --vs dev/r13_hybrid/cand_r13_hybrid_frozen.py \
    --no-tests \
    --check ends \
    --reps 16 \
    --kernels \
    --json "$1"
  local one=$?
  if [[ $one -ne 0 ]]; then rc=$one; fi
}
run dev/bf16_cfg/results/r128_r1.json
run dev/bf16_cfg/results/r128_r2.json
python3 dev/bf16_cfg/summarize.py router dev/bf16_cfg/results/r128_r1.json dev/bf16_cfg/results/r128_r2.json || true
exit "$rc"
