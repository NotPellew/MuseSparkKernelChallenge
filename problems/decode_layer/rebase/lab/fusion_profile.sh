#!/usr/bin/env bash
# Phase-0 timeline of one candidate at the 12 scored shapes: nsys (graph-node trace, 20 cold-L2 replays per shape)
# + ncu (every kernel node of one replay per shape: duration, DRAM bytes, launch / occupancy, PM sampling timeline)
# + ncu graph totals (whole replay as one result after one flush: judge-like DRAM bytes incl. inter-kernel L2 reuse).
# usage (repo root, dev box): bash problems/decode_layer/rebase/lab/fusion_profile.sh <cand.py> <tag>
set -uo pipefail
C=$1; TAG=$2
R=problems/decode_layer/rebase
OUT=$R/lab/results/fusion; mkdir -p $OUT
D=$R/lab/fusion_driver.py
NSYS=$(command -v nsys); NCU=$(command -v ncu)
echo "== nsys"; date -u
$NSYS profile -t cuda,nvtx --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop \
  --force-overwrite true -o $OUT/${TAG}_nsys python3 $D $C $OUT/${TAG}_nsys nsys 20 > $OUT/${TAG}_nsys.log 2>&1
echo "nsys rc=$?"; grep -E "shape|DRIVER" $OUT/${TAG}_nsys.log | tail -14
$NSYS stats --report cuda_gpu_trace --format csv --force-export true -o $OUT/${TAG}_nsys $OUT/${TAG}_nsys.nsys-rep > /dev/null 2>&1
ls -la $OUT/${TAG}_nsys*csv
echo "== ncu nodes"; date -u
MET=gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,lts__t_bytes.sum,sm__cycles_active.avg,sm__cycles_active.max,gpc__cycles_elapsed.max,launch__grid_size,launch__block_size,launch__waves_per_multiprocessor,launch__occupancy_limit_registers,sm__warps_active.avg.pct_of_peak_sustained_active,dram__throughput.avg.pct_of_peak_sustained_elapsed
$NCU --profile-from-start off --graph-profiling node --cache-control all --clock-control none \
  --section PmSampling --pm-sampling-interval 1000 --metrics $MET -f -o $OUT/${TAG}_ncu \
  python3 $D $C $OUT/${TAG}_ncu ncu > $OUT/${TAG}_ncu.log 2>&1
rc=$?; echo "ncu rc=$rc"; tail -3 $OUT/${TAG}_ncu.log
if [ ! -f $OUT/${TAG}_ncu.ncu-rep ]; then
  echo "retry without the PM sampling interval"
  $NCU --profile-from-start off --graph-profiling node --cache-control all --clock-control none \
    --section PmSampling --metrics $MET -f -o $OUT/${TAG}_ncu python3 $D $C $OUT/${TAG}_ncu ncu > $OUT/${TAG}_ncu.log 2>&1
  echo "ncu rc=$?"; tail -3 $OUT/${TAG}_ncu.log
fi
$NCU -i $OUT/${TAG}_ncu.ncu-rep --page raw --csv --print-metric-instances values > $OUT/${TAG}_ncu_raw.csv 2>/dev/null
echo "raw rows: $(wc -l < $OUT/${TAG}_ncu_raw.csv)"; head -c 600 $OUT/${TAG}_ncu_raw.csv | tr ',' '\n' | grep -i pmsampl | head -20
echo "== ncu graph totals"; date -u
$NCU --profile-from-start off --graph-profiling graph --cache-control all --clock-control none \
  --metrics gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum -f -o $OUT/${TAG}_ncug \
  python3 $D $C $OUT/${TAG}_ncug ncu > $OUT/${TAG}_ncug.log 2>&1
echo "ncu graph rc=$?"
$NCU -i $OUT/${TAG}_ncug.ncu-rep --page raw --csv > $OUT/${TAG}_ncug_raw.csv 2>/dev/null
echo "FUSION PROFILE DONE"; date -u
