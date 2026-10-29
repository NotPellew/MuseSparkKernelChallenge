#!/bin/bash
# MoE round 3 (Opus) box jobs, repo root on the box; outputs under h200/results/round3_opus. Measurement only (no okc).
#   arms    r3_run.py arms in 2 processes x 150 rounds, bs 1 / 8 / 16, read-only flush, interleaved arms:
#           V1n c1b | V1s stamps | V1w IDEA 1 (NW=16 + SKSM) | V1ws stamps | V1z control (SKSM only) | V1t IDEA 2 (TG at bs 8 / 16) | V1ts stamps
#           round 3b: V1r / V1rs release diet | V1a1-3 ablation ladder (bs 8 / 16, TIMING ONLY) | V1d D3 per-token last-B stamps
#           then r3_run.py --decide -> decide.txt (IDEA1 / IDEA2 / RELDIET / ABLATION verdicts + D3 info; rules in r3_run.py's docstring)
#   ncu     warp-state stall breakdown of the skinny moe_fused at bs16 (scored index 1) and bs8 (index 3) for c1b
#           (cand_push_c1b.py) and IDEA 1 (r3_nw16.py): eager kernel_fn via h200/profile_one.py, --cache-control none
#           --clock-control none -> ncu3_summary.json (info, not gated), then --decide again
#   decide  only the decision step
# No clock lock (the box holds ~1830 MHz under load; 1980 is not required). The SM clock is sampled every 200 ms while a
# mode runs (clocks_<mode>.csv); --decide checks the samples inside the timed windows (steady: median >= 1700 MHz, min >=
# median - 60). Any failing step makes the job exit non-zero (fail loudly); data is kept.
cd "$(dirname "$0")/../../.."
F=problems/moe_w4a16/round3
R=h200/results/round3_opus; mkdir -p $R
MODE=$1
date -u
echo "R3_JOB $MODE md5:" $(md5sum $F/r3_c1b.py $F/r3_nw16.py $F/r3_tg.py $F/r3_rel.py $F/r3_run.py $F/jobs_r3.sh $F/make_r3.py \
  problems/moe_w4a16/round2/stp_c1b.py problems/moe_w4a16/round2/stp_run.py problems/moe_w4a16/round2/r2b_run.py \
  problems/moe_w4a16/unitready/cand_push_c1b.py h200/profile_one.py | cut -c1-8)
nvidia-smi --query-gpu=name,clocks.sm,clocks.max.sm,clocks.mem,power.draw,temperature.gpu,clocks_throttle_reasons.active --format=csv
CLK=$R/clocks_${MODE}.csv
nvidia-smi --query-gpu=timestamp,clocks.sm,power.draw,temperature.gpu,clocks_throttle_reasons.active --format=csv,noheader -lms 200 > $CLK 2>/dev/null &
SAMPLER=$!
rc=0
case $MODE in
  arms)  rm -f $R/r3_h200_p[0-9].json $R/r3_cta_h200_p[0-9].npz
         for k in 1 2; do R3_PROC=$k R3_MD5=$(md5sum $F/r3_c1b.py | cut -c1-8) timeout 1500 python3 -u $F/r3_run.py arms; r=$?
           echo "R3_RC_arms_P$k:$r"; [[ $r == 0 ]] || rc=1; done
         kill $SAMPLER 2>/dev/null; SAMPLER=
         python3 -u $F/r3_run.py --decide || rc=1 ;;
  ncu)   NCU=""
         if [[ -n "${OKC_NCU:-}" && -x "${OKC_NCU}" ]]; then NCU=$OKC_NCU; elif command -v ncu >/dev/null 2>&1; then NCU=$(command -v ncu); else
           for c in /usr/local/cuda/bin/ncu /usr/local/cuda-*/bin/ncu /opt/nvidia/nsight-compute/*/ncu; do [[ -x "$c" ]] && { NCU=$c; break; }; done; fi
         [[ -n "$NCU" ]] || { echo "R3_NCU: ncu not found"; kill $SAMPLER 2>/dev/null; exit 3; }
         echo "R3_NCU $NCU ($("$NCU" --version 2>/dev/null | tail -1))"
         STALLS="barrier branch_resolving dispatch_stall drain gmma imc_miss lg_throttle long_scoreboard math_pipe_throttle membar mio_throttle misc no_instruction not_selected selected short_scoreboard sleeping tex_throttle wait"
         MET="gpu__time_duration.sum,smsp__issue_active.avg,smsp__issue_active.max,smsp__cycles_active.avg,smsp__cycles_active.max"
         MET+=",smsp__inst_executed.avg,smsp__inst_executed.max,sm__inst_executed.avg,sm__inst_executed.max,launch__registers_per_thread"
         MET+=",launch__block_size,launch__shared_mem_per_block_dynamic,smsp__warps_launched.avg,smsp__warps_launched.max"
         for s in $STALLS; do MET+=",smsp__average_warps_issue_stalled_${s}_per_issue_active.ratio"; done
         for spec in "c1b:problems/moe_w4a16/unitready/cand_push_c1b.py" "nw16:$F/r3_nw16.py"; do
           lab=${spec%%:*}; C=${spec#*:}
           for ix in 1 3; do
             timeout 600 "$NCU" --profile-from-start off --target-processes all --clock-control none --cache-control none \
               --kernel-name-base demangled --kernel-name regex:moe_fused --launch-count 3 --metrics "$MET" -f -o $R/ncu3_${lab}_idx$ix \
               python3 h200/profile_one.py $C --mode eager --index $ix --iters 3 > $R/ncu3_${lab}_idx$ix.log 2>&1
             r=$?; echo "R3_NCU_RC $lab idx$ix:$r"
             if grep -q "ERR_NVGPUCTRPERM\|resource was unavailable" $R/ncu3_${lab}_idx$ix.log; then echo "R3_NCU: counters blocked"; tail -5 $R/ncu3_${lab}_idx$ix.log; kill $SAMPLER 2>/dev/null; exit 3; fi
             [[ $r == 0 && -f $R/ncu3_${lab}_idx$ix.ncu-rep ]] || { rc=1; tail -20 $R/ncu3_${lab}_idx$ix.log; continue; }
             "$NCU" --import $R/ncu3_${lab}_idx$ix.ncu-rep --csv --page raw --print-units base > $R/ncu3_${lab}_idx$ix.csv 2>/dev/null || rc=1
           done
         done
         python3 - "$R" <<'EOF' || rc=1
import csv, json, os, statistics, sys
R = sys.argv[1]
out = {}
for lab in ("c1b", "nw16"):
    for ix, bs in ((1, 16), (3, 8)):
        f = os.path.join(R, f"ncu3_{lab}_idx{ix}.csv")
        if not os.path.exists(f):
            continue
        rows = list(csv.reader(open(f)))
        hdr = rows[0]
        data = [r for r in rows[2:] if r and len(r) == len(hdr)]
        def col(name):
            if name not in hdr:
                return []
            i = hdr.index(name)
            o = []
            for r in data:
                try:
                    o.append(float(r[i].replace(",", "")))
                except ValueError:
                    pass
            return o
        med = lambda v: round(statistics.median(v), 4) if v else None
        d = {"launches": len(data), "regs": med(col("launch__registers_per_thread")), "block": med(col("launch__block_size")),
             "smem_dyn": med(col("launch__shared_mem_per_block_dynamic")), "duration_ns": med(col("gpu__time_duration.sum")),
             "issue_active_frac_avg": None, "issue_active_frac_max_smsp": None,
             "warps_per_smsp_avg": med(col("smsp__warps_launched.avg")), "warps_per_smsp_max": med(col("smsp__warps_launched.max"))}
        ia, ca, im, cm = col("smsp__issue_active.avg"), col("smsp__cycles_active.avg"), col("smsp__issue_active.max"), col("smsp__cycles_active.max")
        if ia and ca:
            d["issue_active_frac_avg"] = med([a / b for a, b in zip(ia, ca) if b])
        if im and cm:
            d["issue_active_frac_max_smsp"] = med([a / b for a, b in zip(im, cm) if b])
        st = {}
        for h in hdr:
            if h.startswith("smsp__average_warps_issue_stalled_") and h.endswith("_per_issue_active.ratio"):
                st[h[len("smsp__average_warps_issue_stalled_"):-len("_per_issue_active.ratio")]] = med(col(h))
        d["stall_per_issue_top"] = sorted(((k, v) for k, v in st.items() if v is not None), key=lambda kv: -kv[1])[:8]
        d["stall_per_issue"] = st
        out[f"{lab}_bs{bs}"] = d
json.dump(out, open(os.path.join(R, "ncu3_summary.json"), "w"), indent=1)
print("R3_NCU_SUMMARY " + json.dumps({k: {x: v[x] for x in ("regs", "block", "issue_active_frac_avg", "issue_active_frac_max_smsp", "stall_per_issue_top")} for k, v in out.items()}))
if len(out) < 4:
    print(f"R3_NCU_SUMMARY_INCOMPLETE {sorted(out)}")
    sys.exit(1)
EOF
         kill $SAMPLER 2>/dev/null; SAMPLER=
         python3 -u $F/r3_run.py --decide || rc=1 ;;
  decide) kill $SAMPLER 2>/dev/null; SAMPLER=; python3 -u $F/r3_run.py --decide || rc=1 ;;
  *) echo "mode: arms|ncu|decide"; kill $SAMPLER 2>/dev/null; exit 2 ;;
esac
[[ -n "$SAMPLER" ]] && kill $SAMPLER 2>/dev/null
python3 - "$CLK" <<'EOF'
import statistics, sys
v = []
for l in open(sys.argv[1]):
    p = [x.strip() for x in l.split(",")]
    try:
        v.append(float(p[1].split()[0]))
    except (ValueError, IndexError):
        pass
print(f"R3_CLOCKS SM MHz during the job (incl. idle phases): n={len(v)} min={min(v) if v else None} median={statistics.median(v) if v else None} max={max(v) if v else None}")
EOF
echo "R3_RC $MODE:$rc"
date -u
exit $rc
