#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/../.."
export CUDA_HOME=/usr/local/cuda-13.4 PATH=/usr/local/cuda-13.4/bin:$PATH
PY=/home/yannic/Documents/Repos/MuseSparkKernelChallenge/.venv-judge/bin/python
for F in cand_o10f_frozen.py cand_o10g_frozen.py; do
  ../../dev/gpurun $PY o12/rate.py $F "batch 32, ctx 2000, layer full, page 1, kv_scale 0.015625" 5000 300000 2>&1 | grep "^FAIL\|^\[rate\]\|Error"
  ../../dev/gpurun $PY o12/rate.py $F "batch 33, ctx 2000, layer full, page 1" 3000 400000 2>&1 | grep "^FAIL\|^\[rate\]\|Error"
done
echo "RATE DONE $(date -u +%T)"
