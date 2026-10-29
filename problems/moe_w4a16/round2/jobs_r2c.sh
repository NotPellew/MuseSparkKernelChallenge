#!/bin/bash
# MoE round 2c (Opus #1) box jobs, repo root on the box; outputs under h200/results/round2c_opus1. Measurement only.
#   mio   H-HMIO timing arms (r2c_run.py mio: V1n, V1m = +16 LDS.128 / unit on the helper, V1f = matched FFMA control (48 dependent FFMAs),
#         V1h = helper-lite replication), 2 processes x 120 rounds, bs 1 / 8 / 16, read-only flush
#   ncu   ncu stall-reason balance of c1b's skinny moe_fused at bs8 (scored index 3) / bs16 (index 1): mio_throttle and
#         short_scoreboard max / avg per sub-partition, normalized by sm__inst_executed max / avg (intra-SM); eager
#         kernel_fn via h200/profile_one.py, --cache-control none --clock-control none; then r2c_run.py --decide -> h_hmio.txt
# Both: try to lock the SM clock (nvidia-smi -lgc 1980,1980) and print it, plus clocks / throttle reasons sampled every
# 0.5 s while the job runs (summary at the end).
cd "$(dirname "$0")/../../.."
F=problems/moe_w4a16/round2
R=h200/results/round2c_opus1; mkdir -p $R
MODE=$1
date -u
echo "R2C_JOB $MODE md5:" $(md5sum $F/mio_c1b.py $F/r2c_run.py $F/r2b_run.py $F/stp_run.py $F/jobs_r2c.sh \
  problems/moe_w4a16/unitready/cand_push_c1b.py h200/profile_one.py | cut -c1-8)
echo "R2C_CLOCK_LOCK: $(nvidia-smi -lgc 1980,1980 2>&1 | tail -1)"
nvidia-smi --query-gpu=clocks.sm,clocks.max.sm,clocks.mem,power.draw,temperature.gpu,clocks_throttle_reasons.active --format=csv
CLK=$R/clocks_${MODE}.csv
nvidia-smi --query-gpu=timestamp,clocks.sm,power.draw,temperature.gpu,clocks_throttle_reasons.active --format=csv,noheader -lms 500 > $CLK 2>/dev/null &
SAMPLER=$!
rc=0
case $MODE in
  mio)   rm -f $R/mio_h200_p[0-9].json
         for k in 1 2; do R2C_PROC=$k timeout 900 python3 -u $F/r2c_run.py mio; r=$?; echo "R2C_RC_mio_P$k:$r"; [[ $r == 0 ]] || rc=1; done ;;
  ncu)   NCU=""
         if [[ -n "${OKC_NCU:-}" && -x "${OKC_NCU}" ]]; then NCU=$OKC_NCU; elif command -v ncu >/dev/null 2>&1; then NCU=$(command -v ncu); else
           for c in /usr/local/cuda/bin/ncu /usr/local/cuda-*/bin/ncu /opt/nvidia/nsight-compute/*/ncu; do [[ -x "$c" ]] && { NCU=$c; break; }; done; fi
         [[ -n "$NCU" ]] || { echo "R2C_NCU: ncu not found"; kill $SAMPLER 2>/dev/null; exit 3; }
         echo "R2C_NCU $NCU ($("$NCU" --version 2>/dev/null | tail -1))"
         MET=smsp__warps_issue_stalled_mio_throttle.max,smsp__warps_issue_stalled_mio_throttle.avg,smsp__warps_issue_stalled_short_scoreboard.max,smsp__warps_issue_stalled_short_scoreboard.avg,smsp__issue_active.max,smsp__issue_active.avg,smsp__inst_executed.max,smsp__inst_executed.avg,sm__inst_executed.max,sm__inst_executed.avg,smsp__warps_launched.max,smsp__warps_launched.avg,gpu__time_duration.sum
         C=problems/moe_w4a16/unitready/cand_push_c1b.py
         for ix in 3 1; do
           timeout 600 "$NCU" --profile-from-start off --target-processes all --clock-control none --cache-control none \
             --kernel-name-base demangled --kernel-name regex:moe_fused --launch-count 3 --metrics "$MET" -f -o $R/ncu2_idx$ix \
             python3 h200/profile_one.py $C --mode eager --index $ix --iters 3 > $R/ncu2_idx$ix.log 2>&1
           r=$?; echo "R2C_NCU_RC idx$ix:$r"
           if grep -q "ERR_NVGPUCTRPERM\|resource was unavailable" $R/ncu2_idx$ix.log; then echo "R2C_NCU: counters blocked"; tail -5 $R/ncu2_idx$ix.log; kill $SAMPLER 2>/dev/null; exit 3; fi
           [[ $r == 0 && -f $R/ncu2_idx$ix.ncu-rep ]] || { rc=1; tail -20 $R/ncu2_idx$ix.log; continue; }
           "$NCU" --import $R/ncu2_idx$ix.ncu-rep --csv --page raw --print-units base > $R/ncu2_idx$ix.csv 2>/dev/null || rc=1
         done
         python3 - "$R" <<'EOF' || rc=1
import csv, json, os, sys
R = sys.argv[1]
out = {}
for ix, bs in ((3, 8), (1, 16)):
    f = os.path.join(R, f"ncu2_idx{ix}.csv")
    if not os.path.exists(f):
        continue
    rows = list(csv.reader(open(f)))
    hdr = rows[0]
    data = [r for r in rows[2:] if r and len(r) == len(hdr)]
    def col(name):  # "n/a" cells skipped
        i = hdr.index(name)
        o = []
        for r in data:
            try:
                o.append(float(r[i].replace(",", "")))
            except ValueError:
                pass
        return o
    def ratio(m):  # median over the profiled launches of max / avg
        try:
            mx, av = col(f"{m}.max"), col(f"{m}.avg")
            v = sorted(a / b for a, b in zip(mx, av) if b)
            return round(v[len(v) // 2], 4) if v else None
        except ValueError:
            return None
    sm = ratio("sm__inst_executed")
    d = {"launches": len(data), "sm_inst_max_over_avg": sm, "issue_max_over_avg": ratio("smsp__issue_active"),
         "inst_max_over_avg": ratio("smsp__inst_executed"),
         "warps_max": col("smsp__warps_launched.max"), "warps_avg": col("smsp__warps_launched.avg"),
         "duration_ns": col("gpu__time_duration.sum")}
    for r_ in ("mio_throttle", "short_scoreboard"):
        x = ratio(f"smsp__warps_issue_stalled_{r_}")
        d[f"{r_}_max_over_avg"] = x
        d[f"{r_}_intra"] = None if x is None or not sm else round(x / sm, 4)
    out[f"bs{bs}"] = d
json.dump(out, open(os.path.join(R, "ncu2_summary.json"), "w"), indent=1)
print("R2C_NCU_SUMMARY " + json.dumps(out))
EOF
         python3 -u $F/r2c_run.py --decide || rc=1 ;;
  *) echo "mode: mio|ncu"; kill $SAMPLER 2>/dev/null; exit 2 ;;
esac
kill $SAMPLER 2>/dev/null
python3 - "$CLK" <<'EOF'
import statistics, sys
v = []
for l in open(sys.argv[1]):
    p = [x.strip() for x in l.split(",")]
    try:
        v.append(float(p[1].split()[0]))
    except (ValueError, IndexError):
        pass
print(f"R2C_CLOCKS SM MHz during the job: n={len(v)} min={min(v) if v else None} median={statistics.median(v) if v else None} max={max(v) if v else None}")
EOF
echo "R2C_RC $MODE:$rc"
date -u
exit $rc
