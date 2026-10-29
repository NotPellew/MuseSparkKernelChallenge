#!/bin/bash
set -uo pipefail
cd "$(dirname "$0")/../../.."
O=h200/results/kimi_rr
mkdir -p "$O"
unset AB_A_PATH AB_B_PATH AB_AA_OLD AB_AA_NEW
export AB_A_PATH="$PWD/problems/moe_w4a16/unitready/cand_push_c1b.py"
export AB_B_PATH="$PWD/problems/moe_w4a16/reread_kimi/cand_rr.py"
export AB_AA_OLD="okc_moe_w4a16_c1b_"
export AB_AA_NEW="okc_moe_w4a16_krraa_"
export AB_SEEDS="judge,1:4243,8:4250,16:4258,32:4274,128:4370,256:4498,16:23000,16:23008,128:135000,128:135001,256:263001,256:263003"
md5sum "$AB_A_PATH" "$AB_B_PATH" dev/tools/vj_ab.py dev/tools/abstat.py | cut -c1-8
timeout 1200 python3 -u dev/tools/vj_ab.py run moe --blocks 6 --reps 24 --out "$O/ab.json"
python3 -u dev/tools/abstat.py "$O/ab.json" | tee "$O/verdict.txt"
NCU=$(command -v ncu || ls /usr/local/cuda/bin/ncu /usr/local/cuda-*/bin/ncu 2>/dev/null | head -1)
if [[ -n "$NCU" ]]; then
  M="gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,lts__t_sector_hit_rate.pct,dram__throughput.avg.pct_of_peak_sustained_elapsed"
  timeout 420 "$NCU" --profile-from-start off --target-processes all --clock-control none --cache-control all --kernel-name-base demangled \
    --kernel-name regex:moe_fused --metrics "$M" -f -o "$O/ncu" python3 -u problems/moe_w4a16/reread_kimi/rr_ncu.py > "$O/ncu.log" 2>&1
  echo "NCU_RC:$?"
  if [[ -f "$O/ncu.ncu-rep" ]]; then
    "$NCU" -i "$O/ncu.ncu-rep" --csv --page raw --print-units base > "$O/ncu.csv"
    python3 - <<'PY'
import csv
rows = list(csv.reader(open("h200/results/kimi_rr/ncu.csv")))
hdr = rows[0]
keep = [i for i, h in enumerate(hdr) if h in ("ID", "gpu__time_duration.sum", "dram__bytes_read.sum", "dram__bytes_write.sum", "lts__t_sector_hit_rate.pct", "dram__throughput.avg.pct_of_peak_sustained_elapsed")]
for r in [rows[0]] + [r for r in rows[1:] if r and r[0].strip().isdigit()]:
    print("RR_NCU_ROW " + " | ".join(r[i] for i in keep))
PY
  fi
else
  echo "RR_NCU: ncu not found"
fi
echo RR_AB_DONE
