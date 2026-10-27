#!/usr/bin/env bash
# o9j: every local verification run in one GPU-lock hold. Run from anywhere as:
#   dev/gpurun bash problems/decode_layer/o9/run_o9j_sims.sh
set -u
cd "$(dirname "$0")/.."
export CUDA_HOME=/usr/local/cuda-13.4 PATH=/usr/local/cuda-13.4/bin:$PATH
PY=/home/yannic/Documents/Repos/MuseSparkKernelChallenge/.venv-judge/bin/python
OUT=o9/o9j_sim
mkdir -p $OUT
run() {  # tag cand scale fail cases [dump]
  local tag=$1 cand=$2 scale=$3 fail=$4 cases=$5 dump=${6:-}
  local extra=""
  [[ -n $dump ]] && extra="--dump-plans $OUT/$dump"
  timeout 900 $PY o9/budget_sim_o9j.py $cand --scale $scale --fail "$fail" --cases $cases --tag $tag $extra > $OUT/$tag.log 2>&1
  echo "$tag exit $? $(grep -c '^PASS' $OUT/$tag.log) pass" | tee -a $OUT/summary.txt
}
: > $OUT/summary.txt
run local_o9i    cand_o9i_frozen.py    0 "" tests,scored,nearby plans_local_o9i.txt
run local_o9j    cand_o9j_frozen.py    0 "" tests,scored,nearby plans_local_o9j.txt
run local_o9i_cz cand_o9i_cz_frozen.py 0 "" scored plans_local_o9i_cz.txt
run local_o9j_cz cand_o9j_cz_frozen.py 0 "" scored plans_local_o9j_cz.txt
for s in 1.00 1.12 1.15 1.30; do
  for f in none csl2 swv csl2,swv; do
    ff=$f; [[ $f == none ]] && ff=""
    d=""; [[ $s == 1.00 && $f == none ]] && d=plans_sim_x1.00_o9j.txt
    run "sim_x${s}_${f}" cand_o9j_frozen.py $s "$ff" tests,scored $d
  done
done
run sim_x0.82_swv,wv8   cand_o9j_frozen.py 0.82 swv,wv8 tests,scored
run sim_x0.82_csl2,sl2  cand_o9j_frozen.py 0.82 csl2,sl2 tests,scored
run sim_x1.00_lt        cand_o9j_frozen.py 1.00 lt tests,scored
run sim_x1.30_allopt    cand_o9j_frozen.py 1.30 csl2,swv,sl2,wv8,wv9,lt tests,scored
run cz_x1.00_none       cand_o9j_cz_frozen.py 1.00 "" tests,scored plans_cz_x1.00_o9j_cz.txt
run cz_x1.12_none       cand_o9j_cz_frozen.py 1.12 "" scored
run cz_x1.15_none       cand_o9j_cz_frozen.py 1.15 "" scored
run cz_x1.30_none       cand_o9j_cz_frozen.py 1.30 "" scored
run cz_x1.00_cz         cand_o9j_cz_frozen.py 1.00 cz scored
run cz_x1.15_csl2,swv   cand_o9j_cz_frozen.py 1.15 csl2,swv scored
run o9i_x1.15_swv       cand_o9i_frozen.py 1.15 swv none
run o9i_x1.12_csl2,swv  cand_o9i_frozen.py 1.12 csl2,swv none
echo DONE | tee -a $OUT/summary.txt
run2() {  # tag cand scale fail cases [dump]  -- with CZ_CORES = False (local cz plumbing, as o9/_local_o9i_cz.py)
  local extra=""
  [[ -n ${6:-} ]] && extra="--dump-plans $OUT/$6"
  timeout 900 $PY o9/budget_sim_o9j.py $2 --scale $3 --fail "$4" --cases $5 --tag $1 --cz-nocores $extra > $OUT/$1.log 2>&1
  echo "$1 exit $? $(grep -c '^PASS' $OUT/$1.log) pass" | tee -a $OUT/summary.txt
}
run2 czn_local_o9i_cz cand_o9i_cz_frozen.py 0 "" scored plans_czn_local_o9i_cz.txt
run2 czn_local_o9j_cz cand_o9j_cz_frozen.py 0 "" scored plans_czn_local_o9j_cz.txt
run2 czn_x1.00_none   cand_o9j_cz_frozen.py 1.00 "" tests,scored
run2 czn_x1.12_none   cand_o9j_cz_frozen.py 1.12 "" scored
run2 czn_x1.15_none   cand_o9j_cz_frozen.py 1.15 "" scored
run2 czn_x1.00_cz     cand_o9j_cz_frozen.py 1.00 cz scored
run2 czn_x0.82_swv    cand_o9j_cz_frozen.py 0.82 swv scored
echo DONE2 | tee -a $OUT/summary.txt
