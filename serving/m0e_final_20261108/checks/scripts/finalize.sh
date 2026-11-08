#!/usr/bin/env bash
# Run the reviewed v12 finalizer (serving/m0e_20261105_v12/tools/finalize_bounds.py) on the frozen Part A artifact of the
# H200 stage 3 PASS run, into a NEW directory. CPU only; -B; the results dir and v12 are only read.
set -u
cd /home/yannic/Documents/Repos/MuseSparkKernelChallenge
export CUDA_VISIBLE_DEVICES=
V12=serving/m0e_20261105_v12; R=h200/results/m0e_20261108T210612Z/raw_results; OUT=serving/m0e_final_20261108
[ -e "$OUT" ] && { echo "REFUSED: $OUT exists"; exit 2; }
echo "# $(date -u) finalize"
python3 -I -B $V12/tools/finalize_bounds.py --patch $V12/patch.diff --patch-md5 6afbe2f6bdd6579f4c71f4873abf3877 \
  --artifact $R/10_part_a/small_bounds.json \
  --artifact-sha256 4282a3a6ce5fb149cd40d7f2555134d00d18da946ecf53f36270927b4a7b0089 \
  --results $R --out $OUT
echo "finalizer rc=$?"
echo "# $(date -u) done"
