#!/bin/bash
# k12probe P1 (+ P2): measurement only, no okc. Results under h200/results/k12probe/.
#   bash dev/k12probe/job.sh
cd "$(dirname "$0")/../.."
P=dev/k12probe
R=h200/results/k12probe; mkdir -p $R
date -u; md5sum $P/k12probe.py $P/k12_v18.py reference.py | cut -c1-8
nvidia-smi --query-gpu=name,clocks.sm,clocks.max.sm,temperature.gpu,power.draw --format=csv,noheader
timeout 900 python3 -u $P/k12probe.py run $R 2>&1 | tee $R/run.log
echo "K12_RC:${PIPESTATUS[0]}"
NCU=$(command -v ncu || ls /usr/local/cuda/bin/ncu /usr/local/cuda-*/bin/ncu 2>/dev/null | head -1)
if [[ -n "$NCU" ]] && grep -q K12_DONE $R/run.log; then
  M="gpu__time_duration.sum,dram__bytes_read.sum,lts__t_bytes.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed"
  M+=",sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active,sm__inst_executed_pipe_tensor_op_gmma.sum"
  M+=",sm__pipe_alu_cycles_active.avg.pct_of_peak_sustained_active,sm__inst_executed.sum,launch__registers_per_thread"
  for s in gmma long_scoreboard barrier wait math_pipe_throttle; do M+=",smsp__average_warps_issue_stalled_${s}_per_issue_active.ratio"; done
  timeout 480 "$NCU" --profile-from-start off --target-processes all --clock-control none --cache-control all \
    --metrics "$M" -f -o $R/k12_ncu python3 -u $P/k12probe.py ncu > $R/ncu.log 2>&1
  echo "NCU_RC:$?"; grep -E "K12_NCU|==ERROR==" $R/ncu.log | head -30
  [[ -f $R/k12_ncu.ncu-rep ]] && "$NCU" -i $R/k12_ncu.ncu-rep --csv --page raw --print-units base > $R/k12_ncu.csv && \
    python3 - <<'PY'
import csv
rows = list(csv.reader(open("h200/results/k12probe/k12_ncu.csv")))
hdr = rows[0]
want = ("ID", "Kernel Name", "gpu__time_duration.sum", "dram__bytes_read.sum", "lts__t_bytes.sum",
        "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active", "sm__pipe_alu_cycles_active.avg.pct_of_peak_sustained_active",
        "smsp__average_warps_issue_stalled_gmma_per_issue_active.ratio", "smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio",
        "launch__registers_per_thread")
keep = [i for i, h in enumerate(hdr) if h in want]
for r in [rows[0]] + [r for r in rows[1:] if r and r[0].strip().isdigit()]:
    print("K12N " + " | ".join(r[i][:48] for i in keep))
PY
else
  echo "K12: ncu missing or run incomplete"
fi
CUOBJ=$(command -v cuobjdump || ls /usr/local/cuda/bin/cuobjdump 2>/dev/null | head -1)
SO=$(ls -t ${TORCH_EXTENSIONS_DIR:-$HOME/.cache/torch_extensions}/k12p_*/k12p_*.so 2>/dev/null | head -1)
[[ -n "$CUOBJ" && -n "$SO" ]] && "$CUOBJ" -sass "$SO" | awk '/Function :/{fn=$3} /WARPGROUP.DEPBAR/{d[fn]++} /SETMAXREG/{s[fn]++} END{for(k in d) print "K12_SASS " k " depbar " d[k] " setmaxreg " s[k]}' | sort | head -30
date -u
