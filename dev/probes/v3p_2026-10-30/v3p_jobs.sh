#!/bin/bash
# U01 V3p falsifier box job (repo root on the box). MEASUREMENT ONLY (no candidate, no okc). 2 fresh processes x V3P_ROUNDS
# (default 120) rounds, bs 8 and 16, judge seeds, read-only flush, then --agree. Results h200/results/v3p_2026-10-30/
# (v3p_h200_p<k>.json, v3p_cta_h200_p<k>.npz, v3p_agree.txt, job.log, clocks.csv). Exit 1 on any failed process / failed agree
# (an INVALID or INCOMPLETE decision exits 1; GO / FAIL / INCONCLUSIVE exit 0). No clock lock (the box runs a flat 1830 MHz;
# same-run ratios only). Timeouts (`timeout -k 10`): process 1 540 s (it also builds anything not pushed to the box cache), process 2 240 s;
# process 2 is SKIPPED when process 1 ended with rc 3 (V3P_INVALID hang: a warm-up replay did not finish in 10 s) or was killed (124 / 137 / 143).
cd "$(dirname "$0")/../../.."
P=dev/probes/v3p_2026-10-30
R=h200/results/v3p_2026-10-30; mkdir -p $R; rm -f $R/v3p_h200_p[0-9].json $R/v3p_cta_h200_p[0-9].npz $R/v3p_agree.txt $R/job.log
date -u
FPS_MD5=97e6ea4a127e89e049fd6b94cc3e2285
[[ "$(md5sum dev/probes/feed_probe_2026-10-29/fp_stream.py | cut -d' ' -f1)" == "$FPS_MD5" ]] || { echo "V3P_INVALID fp_stream.py md5 != $FPS_MD5 (V3 must stay byte-identical)"; exit 1; }
echo "V3P_JOB md5:" $(md5sum $P/v3p_stream.py $P/v3p_run.py $P/v3p_jobs.sh dev/probes/feed_probe_2026-10-29/fp_stream.py \
  problems/moe_w4a16/round2/stp_c1b.py problems/moe_w4a16/round2/stp_stream.py problems/moe_w4a16/round2/stp_run.py | cut -c1-8)
nvidia-smi --query-gpu=name,clocks.sm,clocks.max.sm,power.draw,temperature.gpu,clocks_throttle_reasons.active --format=csv
nvidia-smi --query-gpu=timestamp,clocks.sm,power.draw,temperature.gpu,clocks_throttle_reasons.active --format=csv,noheader -lms 200 > $R/clocks.csv 2>/dev/null &
SAMPLER=$!
rc=0
k=1
for tmo in ${V3P_TIMEOUT:-540} ${V3P_TIMEOUT2:-240}; do
  V3P_PROC=$k timeout -k 10 $tmo python3 -u $P/v3p_run.py 2>&1 | tee -a $R/job.log | grep -v "^rm:"; r=${PIPESTATUS[0]}
  echo "V3P_RC_P$k:$r"; [[ $r == 0 ]] || rc=1
  if [[ $k == 1 && ( $r == 3 || $r == 124 || $r == 137 || $r == 143 ) ]]; then
    echo "V3P_SKIP_P2: process 1 rc $r (hang or killed); process 2 not started"; break
  fi
  k=$((k+1))
done
kill $SAMPLER 2>/dev/null
timeout -k 10 120 python3 -u $P/v3p_run.py --agree | tee -a $R/job.log || rc=1
python3 - $R/clocks.csv <<'PY'
import statistics, sys
v = []
for l in open(sys.argv[1]):
    p = [x.strip() for x in l.split(",")]
    try: v.append(float(p[1].split()[0]))
    except (ValueError, IndexError): pass
print(f"V3P_CLOCKS n={len(v)} min={min(v) if v else None} median={statistics.median(v) if v else None} max={max(v) if v else None}")
PY
echo "V3P_RC:$rc"; date -u
exit $rc
