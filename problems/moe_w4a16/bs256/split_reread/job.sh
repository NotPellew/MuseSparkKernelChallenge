#!/bin/bash
# Split-expert re-read probe (measurement only; c1b 832a2eae, no code change). Results under h200/results/split_reread/.
#   bash problems/moe_w4a16/bs256/split_reread/job.sh
cd "$(dirname "$0")/../../../.."
P=problems/moe_w4a16/bs256/split_reread
R=h200/results/split_reread; mkdir -p $R
date -u; md5sum problems/moe_w4a16/unitready/cand_push_c1b.py $P/split_reread.py | cut -c1-8
timeout 900 python3 -u $P/split_reread.py 2>&1 | tee $R/split_reread.log
echo "SR_RC:${PIPESTATUS[0]}"
NCU=$(command -v ncu || ls /usr/local/cuda/bin/ncu /usr/local/cuda-*/bin/ncu 2>/dev/null | head -1)
if [[ -n "$NCU" && -f $R/split_reread.json ]]; then
  M="gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,lts__t_sector_hit_rate.pct,dram__throughput.avg.pct_of_peak_sustained_elapsed"
  timeout 420 "$NCU" --profile-from-start off --target-processes all --clock-control none --cache-control all --kernel-name-base demangled \
    --kernel-name regex:moe_fused --metrics "$M" -f -o $R/split_reread_ncu python3 -u $P/split_reread_ncu.py > $R/split_reread_ncu.log 2>&1
  echo "NCU_RC:$?"; grep -E "SRN|ERR_|==ERROR==" $R/split_reread_ncu.log | head
  [[ -f $R/split_reread_ncu.ncu-rep ]] && "$NCU" -i $R/split_reread_ncu.ncu-rep --csv --page raw --print-units base > $R/split_reread_ncu.csv && \
    python3 - <<'PY'
import csv
rows = list(csv.reader(open("h200/results/split_reread/split_reread_ncu.csv")))
hdr = rows[0]
keep = [i for i, h in enumerate(hdr) if h in ("ID", "gpu__time_duration.sum", "dram__bytes_read.sum", "dram__bytes_write.sum", "lts__t_sector_hit_rate.pct", "dram__throughput.avg.pct_of_peak_sustained_elapsed")]
for r in [rows[0]] + [r for r in rows[1:] if r and r[0].strip().isdigit()]:
    print("SRN_ROW " + " | ".join(r[i] for i in keep))
PY
else
  echo "SRN: ncu missing or no timing json"
fi
date -u
