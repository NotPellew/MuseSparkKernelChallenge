#!/usr/bin/env bash
# ncu stall attribution of the decode projection kernels (sk2 / sk2f: qkv, o, fused pooler+router, unpooler) at
# T = 1 / 8 / 16 on stack8d's builds, judge-like inputs, EAGER kernel_fn calls only (graph-node ncu LaunchFailed on
# decode files: dev/research/WORK_DISTRIBUTION_2026-10-28.md). One exclusive GPU job; four driver processes:
#   1. list     drv.py --list, no ncu: the kernel order of one eager call per shape (names the sk2 instances) + the
#               [o1] / [path] lines of prepare
#   2. metrics  ncu --metrics: h200/ncu.sh's fast set (bytes, DRAM / SM throughput, occupancy, regs, the full stall
#               breakdown) + issue active + SM active cycles avg / max / min (tail); 3 eager calls per shape
#               -> ncu_sum.py table (medians); twice: `met` (--cache-control none) and `metcold` (all)
#   3. sections ncu --section SpeedOfLight WarpStateStats SchedulerStats MemoryWorkloadAnalysis Occupancy LaunchStats
#               SourceCounters (per-SASS stall sampling); 1 eager call per shape. NOT --set full: it carries
#               WorkloadDistribution, which LaunchFailed on decode (job 0456).
# ncu conventions (h200/ncu.sh, RUNBOOK): --clock-control none (the box's `remote_dev.sh up` locked 1980 MHz and paused
# DCGM profiling on the host), --profile-from-start off, grep ERR_NVGPUCTRPERM / "resource was unavailable" (ncu can
# print it and exit 0). Cache control (KernelLab 29zo): the metrics table `met` and the sections pass use
# --cache-control none (ncu's flush distorts 5-15 us kernels); `metcold` repeats the metrics with --cache-control all as
# a reference. CAVEAT for `none`: ncu replays each kernel over several passes, and after pass 1 the weights may sit in
# L2 (qkv streams 28 MB < 50 MB L2), so DRAM bytes / stalls can read low; `all` reads high for o / pr / un (their x
# comes from L2 in the graph). ncu_sum.py --nsys compares each kernel's ncu duration with run_nsys.sh's graph-replay
# duration and flags > 15 % (trust the stall % only where xcheck = ok). Eager + kernel replay: griddepcontrol.wait
# returns at once (no PDL overlap).
#   bash problems/decode_layer/stack/ncu_proj/run_ncu.sh
# Exit: 0 ok; 1 any failed step / Traceback / missing DRV OK / NCU_SUM FAIL / md5 mismatch; 3 counters blocked.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
D=problems/decode_layer/stack/ncu_proj
C=problems/decode_layer/stack/cand_stack8d.py
OUT=h200/results/s8d_ncu
mkdir -p $OUT
echo "RUN_NCU start $(date -u +%FT%TZ)"
(cd $D && md5sum -c --quiet MD5SUMS) || { echo "MD5 MISMATCH vs ncu_proj/MD5SUMS"; exit 1; }
echo "cand $(md5sum $C)" | tee $OUT/stamp.txt
nvidia-smi --query-gpu=name,clocks.sm,clocks.max.sm,clocks.mem,clocks_event_reasons.active --format=csv 2>&1 | tee -a $OUT/stamp.txt

NCU=""
if [[ -n "${OKC_NCU:-}" && -x "${OKC_NCU}" ]]; then NCU=$OKC_NCU
elif command -v ncu >/dev/null 2>&1; then NCU=$(command -v ncu)
else for c in /usr/local/cuda/bin/ncu /usr/local/cuda-*/bin/ncu /opt/nvidia/nsight-compute/*/ncu; do
       [[ -x "$c" ]] && { NCU=$c; break; }; done; fi
[[ -n "$NCU" ]] || { echo "ncu not found"; exit 3; }
echo "ncu $NCU ($($NCU --version 2>/dev/null | tail -1))" | tee -a $OUT/stamp.txt

FAIL=0
check() {   # check <name> <rc>: fail loudly on rc, Traceback, missing DRV OK; exit 3 when the counters are blocked
  local name=$1 rc=$2 log=$OUT/$1.log
  tail -n 8 $log
  if grep -q "ERR_NVGPUCTRPERM\|resource was unavailable" $log; then
    echo "STEP $name: performance counters blocked (ERR_NVGPUCTRPERM / DCGM): needs --privileged and dcgmi profile --pause"
    exit 3
  fi
  if [ $rc != 0 ] || grep -q "Traceback" $log || ! grep -q "^DRV OK" $log; then echo "STEP $name FAILED rc=$rc"; FAIL=1; fi
}

echo "== list $(date -u +%T)"
timeout 300 python3 $D/drv.py $C $OUT/list --list > $OUT/list.log 2>&1; check list $?
grep -E "^\[o1\]|^\[path\]|^\[drv\]" $OUT/list.log | cut -c1-200
grep -E "^KERNEL" $OUT/list.log | grep -E "sk2_kernel" | cut -c1-120

STALLS="barrier branch_resolving dispatch_stall drain gmma imc_miss lg_throttle long_scoreboard math_pipe_throttle membar mio_throttle misc no_instruction not_selected selected short_scoreboard sleeping tex_throttle wait"
MET="gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed"
MET+=",sm__throughput.avg.pct_of_peak_sustained_elapsed,sm__warps_active.avg.pct_of_peak_sustained_active"
MET+=",launch__registers_per_thread,launch__grid_size,launch__block_size,launch__shared_mem_per_block_dynamic"
MET+=",launch__occupancy_limit_registers,launch__waves_per_multiprocessor,lts__t_sector_hit_rate.pct,sm__inst_executed.sum"
MET+=",smsp__cycles_active.avg,smsp__issue_active.avg.pct_of_peak_sustained_active"
MET+=",sm__cycles_active.avg,sm__cycles_active.max,sm__cycles_active.min,gpc__cycles_elapsed.max"
for s in $STALLS; do MET+=",smsp__average_warps_issue_stalled_${s}_per_issue_active.ratio"; done
BASE=(--profile-from-start off --target-processes all --clock-control none --kernel-name-base demangled)

NSYS_T=h200/results/s8d_nsys/sk2_durations.csv   # run_nsys.sh's graph-replay durations (queued before this job)
metrics() {   # metrics <name> <cache-control>: 3 eager calls per shape -> <name>.csv -> table_<name>.txt / .csv
  local n=$1 cc=$2
  echo "== metrics $n (--cache-control $cc) $(date -u +%T)"
  timeout 600 $NCU "${BASE[@]}" --cache-control $cc --kernel-name "regex:spin_kernel|sk2_kernel" --launch-count 400 \
    --metrics "$MET" -f -o $OUT/$n python3 $D/drv.py $C $OUT/$n --iters 3 > $OUT/$n.log 2>&1; check $n $?
  if [ -f $OUT/$n.ncu-rep ]; then
    $NCU -i $OUT/$n.ncu-rep --csv --page raw --print-units base > $OUT/$n.csv 2>> $OUT/$n.log
    python3 $D/ncu_sum.py $OUT/$n.csv $OUT/$n.order.json --out $OUT/table_$n.csv --nsys $NSYS_T > $OUT/table_$n.txt 2>&1 || FAIL=1
    cat $OUT/table_$n.txt
    grep -q "^NCU_SUM OK" $OUT/table_$n.txt || { echo "STEP ncu_sum $n FAILED"; FAIL=1; }
  else echo "metrics $n: no report"; FAIL=1; fi
}
metrics met none      # KernelLab 29zo: no ncu cache control at these 5-15 us kernels (the primary table)
metrics metcold all   # reference: cold L2 before every kernel (and before every replay pass)

echo "== sections $(date -u +%T)"
timeout 600 $NCU "${BASE[@]}" --cache-control none --kernel-name "regex:sk2_kernel" --launch-count 40 --import-source on \
  --section SpeedOfLight --section WarpStateStats --section SchedulerStats --section MemoryWorkloadAnalysis \
  --section Occupancy --section LaunchStats --section SourceCounters \
  --metrics sm__cycles_active.avg,sm__cycles_active.max,sm__cycles_active.min,smsp__issue_active.avg.pct_of_peak_sustained_active \
  -f -o $OUT/sec python3 $D/drv.py $C $OUT/sec --iters 1 > $OUT/sec.log 2>&1; check sec $?
if [ -f $OUT/sec.ncu-rep ]; then
  $NCU -i $OUT/sec.ncu-rep --page details > $OUT/sec.details.txt 2>> $OUT/sec.log
  $NCU -i $OUT/sec.ncu-rep --page source --print-source sass --csv > $OUT/sec.sass.csv 2>> $OUT/sec.log || true
  echo "sections: $(grep -c "sk2_kernel" $OUT/sec.details.txt) sk2 results in sec.details.txt"
else echo "sections: no report"; FAIL=1; fi

echo "== prepare path lines per process (must agree: O1 on at T <= 8)"
for n in list met metcold sec; do echo "$n: $(grep -E '^\[o1\]|^\[path\]' $OUT/$n.log | tr '\n' ' ' | cut -c1-300)"; done
ls -la $OUT | tail -20
echo "RUN_NCU DONE $(date -u +%FT%TZ) fail=$FAIL"
exit $FAIL
