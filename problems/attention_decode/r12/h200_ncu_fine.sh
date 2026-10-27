#!/usr/bin/env bash
# fine-grained ncu (PC sampling every 32 cycles, N launches) of one SL / WV kernel of a candidate x scored shape, graph mode,
# cold L2 per kernel (--cache-control all), the box's locked clocks; exports the per-SASS-line source page.
# usage: bash problems/attention_decode/r12/h200_ncu_fine.sh <cand> <index> <kernel-regex> <name> [launches]
set -u
C=$1; I=$2; K=$3; N=$4; L=${5:-30}
O=h200/results/dev/att; mkdir -p $O
NCU=$(command -v ncu || echo /usr/local/cuda/bin/ncu)
$NCU --profile-from-start off --target-processes all --clock-control none --cache-control all --kernel-name-base demangled \
     --graph-profiling node --kernel-name "regex:$K" --launch-count $L --set full --import-source on --warp-sampling-interval 0 \
     -f -o $O/$N python3 h200/profile_one.py $C --mode graph --index $I --iters $L > $O/$N.log 2>&1
echo "ncu rc $?"
$NCU -i $O/$N.ncu-rep --page source --print-source sass --csv > $O/$N.sass.csv 2>> $O/$N.log
$NCU -i $O/$N.ncu-rep --page details > $O/$N.details.txt 2>> $O/$N.log
ls -la $O/$N.*
