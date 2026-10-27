#!/usr/bin/env bash
# replicate the DFSLOW-stress routing failure (batch 32, ctx 2000, full, kv_scale 1/64; seeds 11001..11030) on
# o10f-slow / o10f / o10e / o9i / o8a (board) -- one GPU-lock hold
cd "$(dirname "$0")/.."
export CUDA_HOME=/usr/local/cuda-13.4 PATH=/usr/local/cuda-13.4/bin:$PATH
PY=/home/yannic/Documents/Repos/MuseSparkKernelChallenge/.venv-judge/bin/python
C="batch 32, ctx 2000, layer full, page 1, kv_scale 0.015625"
for f in o11/_local_o10f_slow.py cand_o10f_frozen.py cand_o10e_frozen.py cand_o9i_frozen.py cand_o8a_frozen.py; do
  echo "== $f"; timeout 900 $PY o9/stress9h.py $f --reps 30 --seed 11000 --cases "$C" 2>&1 | grep -E "^OK|^FAIL|ALL OK|SOME FAILED|Error|Traceback"
done
