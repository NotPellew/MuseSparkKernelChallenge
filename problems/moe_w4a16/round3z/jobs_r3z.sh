#!/bin/bash
# V1z smem-pad arm (round3z) box job: 2 processes x 150 rounds, bs 8 / 16, then --decide. Measurement only (no okc).
# Outputs h200/results/round3z_pad/ (r3z_h200_p{1,2}.json, decide.txt, clocks.csv, job.log). No clock lock (box ~1830 MHz).
cd "$(dirname "$0")/../../.."
F=problems/moe_w4a16/round3z
R=h200/results/round3z_pad; mkdir -p $R
date -u
echo "R3Z_JOB md5:" $(md5sum $F/r3z_c1b.py $F/r3z_run.py $F/jobs_r3z.sh problems/moe_w4a16/round2/stp_run.py problems/moe_w4a16/round2/r2b_run.py | cut -c1-8)
nvidia-smi --query-gpu=name,clocks.sm,clocks.max.sm,power.draw,temperature.gpu,clocks_throttle_reasons.active --format=csv
nvidia-smi --query-gpu=timestamp,clocks.sm,power.draw,temperature.gpu,clocks_throttle_reasons.active --format=csv,noheader -lms 200 > $R/clocks.csv 2>/dev/null &
SAMPLER=$!
rm -f $R/r3z_h200_p[0-9].json
rc=0
for k in 1 2; do
  R3Z_PROC=$k timeout 420 python3 -u $F/r3z_run.py arms 2>&1 | tee -a $R/job.log | grep -v "^rm:"; r=${PIPESTATUS[0]}
  echo "R3Z_RC_P$k:$r"; [[ $r == 0 ]] || rc=1
done
kill $SAMPLER 2>/dev/null
python3 -u $F/r3z_run.py --decide | tee $R/decide.txt || rc=1
python3 - $R/clocks.csv <<'PY'
import statistics, sys
v = []
for l in open(sys.argv[1]):
    p = [x.strip() for x in l.split(",")]
    try: v.append(float(p[1].split()[0]))
    except (ValueError, IndexError): pass
print(f"R3Z_CLOCKS n={len(v)} min={min(v) if v else None} median={statistics.median(v) if v else None} max={max(v) if v else None}")
PY
echo "R3Z_RC:$rc"; date -u
exit $rc
