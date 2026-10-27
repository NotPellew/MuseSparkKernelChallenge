#!/usr/bin/env bash
# where does the pre-existing routing edge come from? o10f with SAFE_PLAN / no C1, and SGLang's baseline.py, same seeds
cd "$(dirname "$0")/.."
export CUDA_HOME=/usr/local/cuda-13.4 PATH=/usr/local/cuda-13.4/bin:$PATH
PY=/home/yannic/Documents/Repos/MuseSparkKernelChallenge/.venv-judge/bin/python
C="batch 32, ctx 2000, layer full, page 1, kv_scale 0.015625"
for pl in safe noc1 fa3all; do
  echo "== o10f --plan $pl"; timeout 900 $PY o9/stress9h.py cand_o10f_frozen.py --plan $pl --reps 30 --seed 11000 --cases "$C" 2>&1 | grep -E "^OK|^FAIL|Error|Traceback"
done
echo "== baseline.py"; timeout 900 $PY o9/stress9h.py baseline.py --reps 30 --seed 11000 --cases "$C" 2>&1 | grep -E "^OK|^FAIL|Error|Traceback" | cut -c1-300
