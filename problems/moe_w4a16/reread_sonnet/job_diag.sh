#!/usr/bin/env bash
# RR diagnosis after the 0590 REAL LOSS (+2.2..6.6 % on every WGS shape, non-split ones too). Results under h200/results/reread_sonnet/diag/.
#  1. smoke of v2 (32-bit wgs_cta_of on the pre-join path) and v2z (RRB 0 = position-unit table only, c1b layout and chunks)
#  2. ncu DRAM bytes (moe_fused) of c1b / RR (0590 file) / v2 on bs256 263009 (3 extra jobs) and bs128 135084, bs256 4498 (no split)
#  3. 4-block A/B + A/A vs c1b for v2z (fixed cost of the table path) and v2 (full), seeds judge + 128:4370 + 256:4498 + 128:135084 + 256:263009
set -uo pipefail
cd "$(dirname "$0")/../../.."
P=problems/moe_w4a16/reread_sonnet
O=h200/results/reread_sonnet/diag; mkdir -p $O
A=problems/moe_w4a16/unitready/cand_push_c1b.py
date -u; md5sum $A $P/cand_reread_sonnet.py $P/cand_reread_sonnet2.py $P/cand_reread_sonnet2z.py $P/ncu_one.py | cut -c1-8
for v in 2 2z; do
  timeout 900 python3 -u $P/smoke.py $P/cand_reread_sonnet$v.py 2>&1 | tee $O/smoke_$v.log | grep -E "RR_SMOKE|BAD|Traceback" | tail -3
done
NCU=$(command -v ncu || ls /usr/local/cuda/bin/ncu /usr/local/cuda-*/bin/ncu 2>/dev/null | head -1)
if [[ -n "$NCU" ]]; then
  M="gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,lts__t_sector_hit_rate.pct"
  for c in $A:c1b $P/cand_reread_sonnet.py:rr $P/cand_reread_sonnet2.py:rr2; do
    f=${c%%:*}; n=${c##*:}
    timeout 420 "$NCU" --profile-from-start off --target-processes all --clock-control none --cache-control all --kernel-name-base demangled \
      --kernel-name regex:moe_fused --metrics "$M" --csv --page raw --print-units base \
      python3 -u $P/ncu_one.py $f 256:263009 128:135084 256:4498 > $O/ncu_$n.csv 2> $O/ncu_$n.err
    echo "NCU_RC $n $?"; grep -E '"[0-9]+","[0-9]+"' $O/ncu_$n.csv | python3 -c "
import csv,sys
rows=list(csv.reader(open('$O/ncu_$n.csv'))); h=None
for r in rows:
    if r and r[0]=='ID': h=r
    elif h and len(r)==len(h) and r[0].isdigit(): print('SRN_ROW $n', {k:r[h.index(k)] for k in ('gpu__time_duration.sum','dram__bytes_read.sum','dram__bytes_write.sum','lts__t_sector_hit_rate.pct')})
" 
  done
else echo "ncu missing"; fi
unset AB_SEED_BASE
for v in 2z 2; do
  export AB_A_PATH=$A AB_B_PATH=$P/cand_reread_sonnet$v.py AB_AA_OLD="okc_moe_w4a16_c1b_" AB_AA_NEW="okc_moe_w4a16_c1baa_"
  export AB_SEEDS="judge,128:4370,256:4498,128:135084,256:263009"
  timeout 900 python3 -u dev/tools/vj_ab.py run moe --blocks 4 --out $O/ab_$v.json 2>&1 | tee $O/ab_$v.log | grep -E "AB_WROTE|Traceback|SystemExit" | tail -3
  test -f $O/ab_$v.json && python3 dev/tools/abstat.py $O/ab_$v.json | head -30
done
echo RR_DIAG_DONE; date -u
