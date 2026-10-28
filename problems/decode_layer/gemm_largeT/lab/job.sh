#!/usr/bin/env bash
# gemm_largeT measurement jobs (box, judge image).  usage: bash problems/decode_layer/gemm_largeT/lab/job.sh <peak|base|sweep|ncu>
set -uo pipefail
L=problems/decode_layer/gemm_largeT/lab; OUT=$L/results; mkdir -p $OUT
case "$1" in
  peak|base|sweep|dirty|stream|hint|window|wt|bfp) python3 -u $L/measure.py $1 2>&1 | grep --line-buffered -v Warning ;;
  ncu)
    NCU=$(command -v ncu)
    $NCU --profile-from-start off --cache-control all --clock-control none --nvtx \
      --section SpeedOfLight --section MemoryWorkloadAnalysis --section ComputeWorkloadAnalysis \
      --section WarpStateStats --section LaunchStats --section Occupancy --section SchedulerStats \
      --metrics dram__bytes_read.sum,lts__t_bytes.sum,sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_active,launch__waves_per_multiprocessor,lts__t_sectors_srcunit_tex_op_read.sum,l1tex__m_xbar2l1tex_read_bytes.sum \
      -f -o $OUT/ncu_base python3 -u $L/measure.py ncuops > $OUT/ncu_base.log 2>&1
    echo "ncu rc=$?"; tail -3 $OUT/ncu_base.log
    $NCU -i $OUT/ncu_base.ncu-rep --page details --csv > $OUT/ncu_base_details.csv 2>/dev/null
    $NCU -i $OUT/ncu_base.ncu-rep --page raw --csv > $OUT/ncu_base_raw.csv 2>/dev/null
    python3 $L/ncu_summary.py $OUT/ncu_base_raw.csv ;;
esac
echo "GLT JOB DONE $1"
