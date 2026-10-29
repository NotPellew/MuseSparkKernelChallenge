#!/bin/bash
# bs256 probe box jobs (repo root on the box). usage: bash problems/moe_w4a16/bs256/probe/probe_jobs.sh warm|run|ncu
cd "$(dirname "$0")/../../../.."
P=problems/moe_w4a16/bs256/probe
mkdir -p $P/results
date -u; echo "PRB_JOB $1 $(md5sum $P/probe_h5.py | cut -c1-8) start $(date -u +%FT%TZ)"
case $1 in
  warm) python3 -u $P/warm_probe.py ;;
  run)  python3 -u $P/probe_run.py ;;
  ncu)
    NCU=$(command -v ncu || ls /usr/local/cuda/bin/ncu /usr/local/cuda-*/bin/ncu 2>/dev/null | head -1)
    [[ -n "$NCU" ]] || { echo "PRB_NCU: ncu not found"; exit 3; }
    STALLS="barrier branch_resolving dispatch_stall drain gmma imc_miss lg_throttle long_scoreboard math_pipe_throttle membar mio_throttle misc no_instruction not_selected selected short_scoreboard sleeping tex_throttle wait"
    M="gpu__time_duration.sum,dram__bytes_read.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed,sm__throughput.avg.pct_of_peak_sustained_elapsed"
    M+=",sm__inst_executed.sum,smsp__cycles_active.avg,smsp__issue_active.avg.pct_of_peak_sustained_active,sm__warps_active.avg.pct_of_peak_sustained_active"
    M+=",sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active,sm__inst_executed_pipe_tensor_op_gmma.sum"
    M+=",sm__pipe_alu_cycles_active.avg.pct_of_peak_sustained_active,sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active,lts__t_sector_hit_rate.pct"
    for s in $STALLS; do M+=",smsp__average_warps_issue_stalled_${s}_per_issue_active.ratio"; done
    "$NCU" --profile-from-start off --target-processes all --clock-control none --cache-control all --kernel-name-base demangled \
      --kernel-name regex:moe_fused --metrics "$M" -f -o $P/results/probe_ncu python3 -u $P/probe_ncu.py > $P/results/probe_ncu.log 2>&1
    echo "NCU_RC:$?"; grep -E "PRB_NCU|ERR_|==ERROR==" $P/results/probe_ncu.log | head -20
    if grep -qi "failed to find metric\|invalid metric" $P/results/probe_ncu.log; then
      echo "PRB_NCU: metric set rejected; retrying with the core set"
      M="gpu__time_duration.sum,dram__bytes_read.sum,sm__throughput.avg.pct_of_peak_sustained_elapsed,sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active,sm__inst_executed.sum"
      for s in gmma math_pipe_throttle not_selected long_scoreboard wait barrier; do M+=",smsp__average_warps_issue_stalled_${s}_per_issue_active.ratio"; done
      "$NCU" --profile-from-start off --target-processes all --clock-control none --cache-control all --kernel-name-base demangled \
        --kernel-name regex:moe_fused --metrics "$M" -f -o $P/results/probe_ncu python3 -u $P/probe_ncu.py >> $P/results/probe_ncu.log 2>&1
      echo "NCU_RC2:$?"
    fi
    [[ -f $P/results/probe_ncu.ncu-rep ]] && "$NCU" -i $P/results/probe_ncu.ncu-rep --csv --page raw --print-units base > $P/results/probe_ncu.csv && \
      python3 - <<'PY'
import csv
rows = list(csv.reader(open("problems/moe_w4a16/bs256/probe/results/probe_ncu.csv")))
hdr = rows[0]
keep = [i for i, h in enumerate(hdr) if h in ("ID",) or "duration" in h or "tensor" in h or "issue_active" in h or "throughput" in h
        or "inst_executed" in h or "pipe_alu" in h or "pipe_fma" in h or "stalled_gmma" in h or "stalled_math" in h
        or "stalled_not_selected" in h or "stalled_long" in h or "stalled_wait" in h or "stalled_barrier" in h or "dram__bytes" in h]
for r in rows[:1] + rows[2:]:
    print(" | ".join(r[i] for i in keep))
PY
    ;;
  *) echo "mode: warm|run|ncu"; exit 2 ;;
esac
echo "PRB_JOB $1 end $(date -u +%FT%TZ)"
