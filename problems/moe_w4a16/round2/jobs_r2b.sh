#!/bin/bash
# MoE round 2b (Opus #1) box jobs, repo root on the box; outputs under h200/results/round2b_opus1. Measurement only.
#   hl    K1L falsifier part 2: helper-lite + helper-heavy timing arms (r2b_run.py hl, 2 processes x 120 rounds, bs 1 / 8 / 16,
#         read-only flush; R2B_HEAVY=1 is the default)
#   ncu   K1L falsifier part 1: ncu per-sub-partition issue balance of c1b's skinny moe_fused at bs8 (scored index 3) and
#         bs16 (index 1), eager kernel_fn inside profile_one.py's profiler range (--clock-control none on the box's locked
#         1980 MHz, --cache-control none per KernelLab 29zo, ERR_NVGPUCTRPERM grep); then the pre-registered decision
#         (r2b_run.py --decide -> k1l_falsifier.txt: needs the hl results too, reports what is missing)
#   wgs   rider: read-only-flush structure split V1 / V2 / V2f / V3 at bs 32 / 128 / 256 (r2b_run.py wgs, 2 processes)
cd "$(dirname "$0")/../../.."
F=problems/moe_w4a16/round2
R=h200/results/round2b_opus1; mkdir -p $R
MODE=$1
date -u
echo "R2B_JOB $MODE md5:" $(md5sum $F/hl_c1b.py $F/r2b_run.py $F/stp_run.py $F/stp_stream.py $F/jobs_r2b.sh \
  problems/moe_w4a16/unitready/cand_push_c1b.py dev/probes/feed_probe_2026-10-29/fp_c1b.py dev/probes/feed_probe_2026-10-29/fp_stream.py \
  h200/profile_one.py | cut -c1-8)
rc=0
case $MODE in
  hl|wgs) [[ $MODE == hl ]] && export R2B_HEAVY=${R2B_HEAVY:-1}   # the helper-heavy arm is part of the K1L rule (default ON)
         rm -f $R/${MODE}_h200_p[0-9].json
         for k in 1 2; do R2B_PROC=$k timeout 900 python3 -u $F/r2b_run.py $MODE; r=$?; echo "R2B_RC_${MODE}_P$k:$r"; [[ $r == 0 ]] || rc=1; done ;;
  ncu)   NCU=""
         if [[ -n "${OKC_NCU:-}" && -x "${OKC_NCU}" ]]; then NCU=$OKC_NCU; elif command -v ncu >/dev/null 2>&1; then NCU=$(command -v ncu); else
           for c in /usr/local/cuda/bin/ncu /usr/local/cuda-*/bin/ncu /opt/nvidia/nsight-compute/*/ncu; do [[ -x "$c" ]] && { NCU=$c; break; }; done; fi
         [[ -n "$NCU" ]] || { echo "R2B_NCU: ncu not found"; exit 3; }
         echo "R2B_NCU $NCU ($("$NCU" --version 2>/dev/null | tail -1)); clocks: $(nvidia-smi --query-gpu=clocks.sm,clocks.max.sm --format=csv,noheader)"
         # SM-level rollups (KernelLab 29zp): the smsp max/avg ratios are GPU-wide over 528 sub-partitions, so an inter-SM
         # imbalance would pass them; (a) gates on the INTRA-SM excess = smsp issue max/avg / sm inst max/avg
         MET_CORE=smsp__inst_executed.sum,smsp__inst_executed.max,smsp__inst_executed.avg,smsp__inst_executed.min,smsp__issue_active.max,smsp__issue_active.avg,smsp__issue_active.min,smsp__warps_launched.max,smsp__warps_launched.avg,smsp__cycles_active.avg,gpu__time_duration.sum,sm__inst_executed.max,sm__inst_executed.avg
         MET=$MET_CORE,sm__cycles_active.max,sm__cycles_active.avg
         C=problems/moe_w4a16/unitready/cand_push_c1b.py
         for ix in 3 1; do
           for met in "$MET" "$MET_CORE"; do   # retry once without the optional sm__cycles_active if a metric is rejected
             timeout 600 "$NCU" --profile-from-start off --target-processes all --clock-control none --cache-control none \
               --kernel-name-base demangled --kernel-name regex:moe_fused --launch-count 3 --metrics "$met" -f -o $R/ncu_idx$ix \
               python3 h200/profile_one.py $C --mode eager --index $ix --iters 3 > $R/ncu_idx$ix.log 2>&1
             r=$?; echo "R2B_NCU_RC idx$ix:$r ($( [[ $met == $MET ]] && echo full || echo core ) metrics)"
             [[ $r == 0 && -f $R/ncu_idx$ix.ncu-rep ]] && break
             grep -qi "metric" $R/ncu_idx$ix.log || break
           done
           if grep -q "ERR_NVGPUCTRPERM\|resource was unavailable" $R/ncu_idx$ix.log; then echo "R2B_NCU: counters blocked"; tail -5 $R/ncu_idx$ix.log; exit 3; fi
           [[ $r == 0 && -f $R/ncu_idx$ix.ncu-rep ]] || { rc=1; tail -20 $R/ncu_idx$ix.log; continue; }
           "$NCU" --import $R/ncu_idx$ix.ncu-rep --csv --page raw --print-units base > $R/ncu_idx$ix.csv 2>/dev/null || rc=1
         done
         python3 - "$R" <<'EOF' || rc=1
import csv, json, os, sys
R = sys.argv[1]
out = {}
for ix, bs in ((3, 8), (1, 16)):
    f = os.path.join(R, f"ncu_idx{ix}.csv")
    if not os.path.exists(f):
        continue
    rows = list(csv.reader(open(f)))
    hdr = rows[0]
    data = [r for r in rows[2:] if r and len(r) == len(hdr)]   # row 1 = units
    def col(name):  # base units (--print-units base: ns for durations); "n/a" cells -> skipped
        i = hdr.index(name)
        out_ = []
        for r in data:
            try:
                out_.append(float(r[i].replace(",", "")))
            except ValueError:
                pass
        return out_
    def ratio(m):
        mx, av = col(f"{m}.max"), col(f"{m}.avg")
        return sorted(a / b for a, b in zip(mx, av) if b)[len(mx) // 2]   # median over the profiled launches
    def ratio_min(m):
        mn, av = col(f"{m}.min"), col(f"{m}.avg")
        return sorted(a / b for a, b in zip(mn, av) if b)[len(mn) // 2]
    def opt_ratio(m):
        try:
            return round(ratio(m), 4)
        except (ValueError, IndexError):
            return None
    sm_inst = opt_ratio("sm__inst_executed")
    smsp_issue, smsp_inst = ratio("smsp__issue_active"), ratio("smsp__inst_executed")
    out[f"bs{bs}"] = {"launches": len(data), "inst_max_over_avg": round(smsp_inst, 4),
                      "sm_inst_max_over_avg": sm_inst, "sm_cycles_max_over_avg": opt_ratio("sm__cycles_active"),
                      "intra_issue": None if not sm_inst else round(smsp_issue / sm_inst, 4),
                      "intra_inst": None if not sm_inst else round(smsp_inst / sm_inst, 4),
                      "inst_min_over_avg": round(ratio_min("smsp__inst_executed"), 4),
                      "issue_max_over_avg": round(ratio("smsp__issue_active"), 4),
                      "issue_min_over_avg": round(ratio_min("smsp__issue_active"), 4),
                      "warps_max": col("smsp__warps_launched.max"), "warps_avg": col("smsp__warps_launched.avg"),
                      "duration_ns": col("gpu__time_duration.sum")}
json.dump(out, open(os.path.join(R, "ncu_summary.json"), "w"), indent=1)
print("R2B_NCU_SUMMARY " + json.dumps(out))
EOF
         python3 -u $F/r2b_run.py --decide || rc=1 ;;
  *) echo "mode: hl|ncu|wgs"; exit 2 ;;
esac
echo "R2B_RC $MODE:$rc"
date -u
exit $rc
