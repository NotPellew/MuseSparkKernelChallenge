#!/usr/bin/env bash
# o11: failure-injection battery for an o9j-patched o10-lineage file (+ its cz twin), all runs in ONE GPU-lock hold:
#   dev/gpurun bash problems/decode_layer/o11/run_o11_sims.sh <plain.py> <cz.py|-> <outdir>
# env O11_BASES=1: first the plan identity of the fix (cand_o10e_frozen.py vs o11/_o10e_j.py, scale 0).
# Slow-node build seconds for the o10 lineage (--est): ms 49.0 x 1.066 (cold sm_90a o10e / o9i), swv 39.5 x 1.02
# (o11/time_builds_o9i_o10e.log); R11-1 measured ms build 51.7, swv 40.8 on a slow node.
set -u
cd "$(dirname "$0")/.."
export CUDA_HOME=/usr/local/cuda-13.4 PATH=/usr/local/cuda-13.4/bin:$PATH
PY=/home/yannic/Documents/Repos/MuseSparkKernelChallenge/.venv-judge/bin/python
PLAIN=$1; CZ=$2; OUT=$3
EST=ms=52.2,swv=40.3
mkdir -p $OUT
run() {  # tag cand scale fail cases [extra]
  local tag=$1 cand=$2 scale=$3 fail=$4 cases=$5 extra=${6:-}
  timeout 900 $PY o11/budget_sim_o11.py $cand --scale $scale --fail "$fail" --cases $cases --tag $tag --est $EST $extra \
    > $OUT/$tag.log 2>&1
  echo "$tag exit $? $(grep -c '^PASS' $OUT/$tag.log) pass $(grep -o '"sim_prepare_s": [0-9.]*' $OUT/$tag.log)" | tee -a $OUT/summary.txt
}
: > $OUT/summary.txt
if [[ -n ${O11_BASES:-} ]]; then
  run local_base cand_o10e_frozen.py 0 "" scored "--dump-plans $OUT/plans_local_base.txt"
  run local_base_j o11/_o10e_j.py 0 "" scored "--dump-plans $OUT/plans_local_base_j.txt"
fi
run local_plain $PLAIN 0 "" tests,scored,nearby "--dump-plans $OUT/plans_local_plain.txt"
for s in 1.00 1.12 1.15 1.30; do
  for f in none csl2 swv csl2,swv; do
    ff=$f; [[ $f == none ]] && ff=""
    cases=scored; [[ $s == 1.00 && $f == none ]] && cases=tests,scored
    d=""; [[ $s == 1.00 && $f == none ]] && d="--dump-plans $OUT/plans_x1.00_plain.txt"
    run "x${s}_${f}" $PLAIN $s "$ff" $cases "$d"
  done
done
run x0.85_none $PLAIN 0.85 "" scored
run x0.85_csl2,sl2 $PLAIN 0.85 csl2,sl2 scored   # separate optional builds run only after a combined failure, and are
run x0.85_swv,wv8 $PLAIN 0.85 swv,wv8 scored     # admitted only on a fast node
run x0.85_swv,wv9 $PLAIN 0.85 swv,wv9 scored
run x1.00_lt $PLAIN 1.00 lt scored
run x1.30_all $PLAIN 1.30 csl2,swv,sl2,wv8,wv9,lt scored
if [[ $CZ != - ]]; then
  run cz_local $CZ 0 "" scored "--cz-nocores --dump-plans $OUT/plans_local_cz.txt"
  for s in 0.85 1.00 1.15 1.30; do
    run "cz_x${s}_none" $CZ $s "" scored --cz-nocores
  done
  run cz_x1.00_cz $CZ 1.00 cz scored --cz-nocores
  run cz_x1.15_csl2,swv $CZ 1.15 csl2,swv scored --cz-nocores
  run cz_x1.30_csl2,swv $CZ 1.30 csl2,swv scored --cz-nocores
fi
echo DONE | tee -a $OUT/summary.txt
