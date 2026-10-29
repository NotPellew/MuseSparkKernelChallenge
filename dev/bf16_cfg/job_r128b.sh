#!/usr/bin/env bash
# r128 re-run plus an A/A, each arm in its own process. split_ab.py aborts
# before timing unless both arms adopt the frozen HYBRID_ADOPT shapes.
# Two repeats, timing-process order swapped. No okc submit.
set -euo pipefail
cd /home/yannic/Documents/Repos/MuseSparkKernelChallenge 2>/dev/null || true
mkdir -p dev/bf16_cfg/results
md5sum dev/bf16_cfg/cand_r128.py dev/bf16_cfg/cand_aa.py \
  dev/r13_hybrid/cand_r13_hybrid_frozen.py dev/bf16_cfg/split_ab.py
AA=dev/bf16_cfg/cand_aa.py
R128=dev/bf16_cfg/cand_r128.py
BASE=dev/r13_hybrid/cand_r13_hybrid_frozen.py
python3 dev/bf16_cfg/split_ab.py --cand "$AA" --base "$BASE" --order cand-first --reps 16 \
  --json dev/bf16_cfg/results/aa2_r1.json
python3 dev/bf16_cfg/split_ab.py --cand "$AA" --base "$BASE" --order base-first --reps 16 \
  --json dev/bf16_cfg/results/aa2_r2.json
python3 dev/bf16_cfg/summarize.py aa \
  dev/bf16_cfg/results/aa2_r1.json dev/bf16_cfg/results/aa2_r2.json
python3 dev/bf16_cfg/split_ab.py --cand "$R128" --base "$BASE" --order cand-first --reps 16 \
  --json dev/bf16_cfg/results/r128b_r1.json
python3 dev/bf16_cfg/split_ab.py --cand "$R128" --base "$BASE" --order base-first --reps 16 \
  --json dev/bf16_cfg/results/r128b_r2.json
python3 dev/bf16_cfg/summarize.py router \
  dev/bf16_cfg/results/r128b_r1.json dev/bf16_cfg/results/r128b_r2.json \
  --aa dev/bf16_cfg/results/aa2_r1.json dev/bf16_cfg/results/aa2_r2.json
