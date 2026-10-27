#!/usr/bin/env bash
# o13: prepare-budget simulation of cand_o10i (plain + cz twin) on slow-node build times (o11/budget_sim_o11.py; the file
# prints its own [budget] lines). Slow-node ms build for r18 = 55 s (o10f measured 51.8 s on a slow node + 1 variant + the
# T4 DF check); every run takes the GPU lock on its own.  usage: bash o13/run_sims.sh <outdir>
set -u
cd "$(dirname "$0")/.."
export CUDA_HOME=/usr/local/cuda-13.4 PATH=/usr/local/cuda-13.4/bin:$PATH
PY=/home/yannic/Documents/Repos/MuseSparkKernelChallenge/.venv-judge/bin/python
GR=../../dev/gpurun
OUT=${1:-o13/sim}
EST=ms=55
mkdir -p $OUT
run() {  # tag cand scale fail cases [extra]
  local tag=$1 cand=$2 scale=$3 fail=$4 cases=$5 extra=${6:-}
  $GR timeout 900 $PY o11/budget_sim_o11.py $cand --scale $scale --fail "$fail" --cases $cases --tag $tag --est $EST $extra > $OUT/$tag.log 2>&1
  echo "$tag exit $? $(grep -c '^PASS' $OUT/$tag.log) pass $(grep -o '"sim_prepare_s": [0-9.]*' $OUT/$tag.log) $(grep -c 'LEAN\|SKIP' $OUT/$tag.log) lean/skip-lines" | tee -a $OUT/summary.txt
}
: > $OUT/summary.txt
for s in 1.00 1.15 1.30; do run plain_x$s cand_o10i_frozen.py $s "" scored; done
for s in 1.00 1.15 1.30; do run cz_x$s cand_o10i_cz_frozen.py $s "" scored --cz-nocores; done
run cz_x1.15_csl2,swv cand_o10i_cz_frozen.py 1.15 csl2,swv scored --cz-nocores
run cz_x1.00_cz cand_o10i_cz_frozen.py 1.00 cz scored --cz-nocores
run plain_x1.30_ms cand_o10i_frozen.py 1.30 ms scored
echo DONE | tee -a $OUT/summary.txt
