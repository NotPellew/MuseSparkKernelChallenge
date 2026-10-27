#!/usr/bin/env bash
# o12 local gate of cand_r10_frozen_f.py / cand_r10_frozen_fp.py (attention_decode, C1 decode query fix [+ P])
set -u
cd "$(dirname "$0")/.."
export CUDA_HOME=/usr/local/cuda-13.4 PATH=/usr/local/cuda-13.4/bin:$PATH
PY=/home/yannic/Documents/Repos/MuseSparkKernelChallenge/.venv-judge/bin/python
GR=../../dev/gpurun
SAN=/usr/local/cuda-13.4/bin/compute-sanitizer
O=o12/gate
mkdir -p $O
for F in cand_r10_frozen_f.py cand_r10_frozen_fp.py; do
  for set in tests scored nearby; do
    $GR timeout 2400 $PY harness_ad.py $F --set $set --graph > $O/${F%.py}_${set}.log 2>&1; echo "$F $set exit $? $(grep -c '^PASS' $O/${F%.py}_${set}.log) pass $(grep -c '^FAIL\|^ERROR' $O/${F%.py}_${set}.log) fail"
  done
  for tool in racecheck memcheck synccheck; do
    extra=""; [ $tool = racecheck ] && extra="--racecheck-report hazard"
    for sh in "batch 4, ctx 3000, heads tp8, layer full" "batch 2, ctx 9000, heads tp8, layer full, kv_scale 0.015625" "batch 1, ctx 500, heads tp8, layer full, page 1" "batch 4, ctx 80000, heads tp8, layer full, spread mixed, dist coherent, page 1"; do
      $GR timeout 1800 $SAN --tool $tool $extra --kernel-name regex=dec_kernel $PY harness_ad.py $F --set "$sh" > $O/${F%.py}_san_${tool}.log 2>&1
      echo "$F $tool [$sh] exit $? $(grep -h 'RACECHECK SUMMARY\|ERROR SUMMARY' $O/${F%.py}_san_${tool}.log | tail -1) $(grep -c '^PASS' $O/${F%.py}_san_${tool}.log) pass"
    done
  done
done
echo "GATE R10F DONE $(date -u +%T)"
