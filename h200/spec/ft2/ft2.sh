#!/usr/bin/env bash
# FT-2: full timing of the two remaining problems at the judge shapes, ONE job per problem, resumable.
#   bash h200/spec/ft2/ft2.sh <bf16|prefill> [all | p0,p1,p2,p3,report]       env: OUT REPS FORCE=1 PY NCU_TOPN
# Passes (README.md has the pre-registered readings):
#   p0  capability probe: versions, SM clock, ncu counters allowed?, nsys gpu-metrics supported?  (writes caps.env)
#   p1  clean CUDA-graph timing: judge-like loop (fresh input -> gate -> READ-ONLY torch.sum flush >= 256 MB -> event ->
#       replay -> event), process A then a SECOND PROCESS B (A/A), nvidia-smi 100 ms log alongside (P4)
#   p2  nsys --cuda-graph-trace=node, >= 20 replays per shape (25 + 3 warm), per-kernel exclusive time + gaps; then gpu-metrics
#       in its OWN run on 4 shapes
#   p3  ncu --set full --import-source yes --cache-control all --clock-control none, top-N kernels at 4 shapes (skipped when
#       p0 says counters are blocked); raw / source exports + the phase table of these kernels
#   report  ft2_report.py -> ft2_<problem>_table.csv, aa.csv, checks.txt
# Every step runs in the background with a TERM trap (the worker's `timeout -s TERM -k 10` signals our group only), so a kill
# keeps what ran: the report is rewritten after every pass. A pass whose .done_<pass> marker exists is skipped (FORCE=1 reruns).
# Not a candidate and not a submission: measurement only. No okc.
set -uo pipefail
cd "$(dirname "$0")/../../.."
REPO=$PWD
L=h200/spec/ft_phase
S=h200/spec/ft2
PROB=${1:?usage: ft2.sh <bf16|prefill> [passes]}
PASSES=${2:-all}
case $PROB in
  bf16)    REPS=${REPS:-200}; SHAPES3=${SHAPES3:-2,8,10,27};  TOPN=${NCU_TOPN:-3}; T_P1=900;  T_P2=900;  T_P3=1200 ;;
  prefill) REPS=${REPS:-30};  SHAPES3=${SHAPES3:-0,3,5,7};    TOPN=${NCU_TOPN:-6}; T_P1=1500; T_P2=1500; T_P3=1500 ;;
  *) echo "unknown problem $PROB"; exit 2 ;;
esac
OUT=${OUT:-h200/results/ft2/$PROB}
mkdir -p "$OUT"
source $L/ftsh.sh
want() { [[ "$PASSES" == all || ",$PASSES," == *",$1,"* ]]; }
report() { $PY $S/ft2_report.py --problem $PROB --dir "$OUT" > "$OUT/report.log" 2>&1; tail -n 12 "$OUT/report.log"; }
ft_trap report
echo "FT2 $PROB start $(date -u +%FT%TZ) passes=$PASSES out=$OUT"
CAND=$(ft_cand $PROB) || { echo "CANDIDATE sha256 mismatch vs h200/BOARD.json"; exit 1; }
echo "cand $(md5sum $CAND)" | tee "$OUT/stamp.txt"
(cd $L && md5sum -c --quiet MD5SUMS 2>&1 | head -3) || true
ft_find_tools
echo "ncu=${NCU:-MISSING} nsys=${NSYS:-MISSING}" | tee -a "$OUT/stamp.txt"
DRV=($PY $L/ftdrv.py --problem $PROB --cand $CAND)

if want p0 && ! ft_is_done p0; then
  {
    date -u +%FT%TZ; uname -r
    nvidia-smi --query-gpu=name,driver_version,clocks.sm,clocks.max.sm,clocks.mem,power.limit,clocks_event_reasons.active --format=csv
    [[ -n "$NCU" ]] && $NCU --version | tail -1; [[ -n "$NSYS" ]] && $NSYS --version
    $PY -c "import torch;print('torch',torch.__version__,'cuda',torch.version.cuda)"
    [[ -n "$NSYS" ]] && $NSYS profile --gpu-metrics-devices=help 2>&1 | head -6
  } > "$OUT/p0.txt" 2>&1
  CAP_NCU=blocked
  if [[ -n "$NCU" ]]; then
    ft_step p0_ncu 180 $NCU --clock-control none --section SpeedOfLight --launch-count 1 -f -o "$OUT/p0_ncu" $PY -c "import torch;a=torch.randn(512,512,device='cuda');(a@a).sum().item()"
    if grep -q "ERR_NVGPUCTRPERM\|not permitted\|resource was unavailable" "$OUT/p0_ncu.log"; then CAP_NCU=blocked
    elif [[ -f "$OUT/p0_ncu.ncu-rep" ]]; then CAP_NCU=ok; fi
  fi
  CAP_GM=no
  grep -q "NVIDIA" "$OUT/p0.txt" && ! grep -qi "None of the installed GPUs are supported\|Insufficient privilege" "$OUT/p0.txt" && CAP_GM=ok
  printf 'CAP_NCU=%s\nCAP_GM=%s\n' $CAP_NCU $CAP_GM > "$OUT/caps.env"
  cat "$OUT/caps.env"
  ft_done p0
fi
[[ -f "$OUT/caps.env" ]] && source "$OUT/caps.env"

if want p1 && ! ft_is_done p1; then
  # A then a second process B: the A/A pair; --resume inside a pass finishes shapes that a killed run left
  ft_step_smi p1A $T_P1 "${DRV[@]}" --mode time --out "$OUT" --tag A --reps "$REPS" --resume; rcA=$?
  ft_step_smi p1B $T_P1 "${DRV[@]}" --mode time --out "$OUT" --tag B --reps "$REPS" --resume; rcB=$?
  report
  [[ $rcA == 0 && $rcB == 0 ]] && ft_done p1
fi

if want p2 && ! ft_is_done p2; then
  if [[ -n "$NSYS" ]]; then
    ft_step p2_nsys $T_P2 $NSYS profile -t cuda,nvtx --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop \
        --force-overwrite true -o "$OUT/n" "${DRV[@]}" --mode nsys --out "$OUT" --tag n --reps 25 --warm 3; rc=$?
    ft_step p2_stats 300 $NSYS stats --report cuda_gpu_trace --format csv --force-export true -o "$OUT/n" "$OUT/n.nsys-rep"
    ft_step p2_report 120 $PY $L/nsys_report.py --trace "$OUT/n_cuda_gpu_trace.csv" --schedule "$OUT/nsys_n.schedule.json" --out "$OUT" --tag n; rcr=$?
    cat "$OUT/p2_report.log" | cut -c1-200 | tail -n 14
    report
    # gpu-metrics in its OWN run (metric sampling perturbs the replays; never mixed into the per-kernel trace)
    if [[ "${CAP_GM:-no}" == ok ]]; then
      ft_step p2_gm 900 $NSYS profile -t cuda --gpu-metrics-devices=all --gpu-metrics-frequency=10000 --capture-range=cudaProfilerApi \
          --capture-range-end=stop --force-overwrite true -o "$OUT/gm" "${DRV[@]}" --mode nsys --out "$OUT" --tag gm --shapes "$SHAPES3" --reps 25 --warm 3
      ft_step p2_gm_exp 300 $NSYS export --type sqlite --force-overwrite true -o "$OUT/gm.sqlite" "$OUT/gm.nsys-rep"
      $PY $L/gm_summary.py "$OUT/gm.sqlite" --out "$OUT/gm_summary.csv" > "$OUT/gm_summary.txt" 2>&1; tail -n 3 "$OUT/gm_summary.txt"
    else
      echo "p2 gpu-metrics skipped (CAP_GM=${CAP_GM:-unknown}; see p0.txt)"
    fi
    [[ $rc == 0 && $rcr == 0 ]] && ft_done p2
  else
    echo "p2 skipped: nsys missing"
  fi
fi

if want p3 && ! ft_is_done p3; then
  if [[ -n "$NCU" && "${CAP_NCU:-blocked}" == ok ]]; then
    if [[ -f "$OUT/kernels_n.csv" ]]; then
      RX=$($PY $L/pick_top.py --kernels "$OUT/kernels_n.csv" --shapes "$SHAPES3" --top "$TOPN")
      LC=$($PY $L/pick_top.py --kernels "$OUT/kernels_n.csv" --shapes "$SHAPES3" --top "$TOPN" --count)
    else
      RX=""; LC=200
    fi
    echo "p3 kernel filter: $RX  launch-count $LC"
    KF=(); [[ -n "$RX" ]] && KF=(--kernel-name "$RX")
    ft_step p3_ncu $T_P3 $NCU --set full --import-source yes --cache-control all --clock-control none --graph-profiling node \
        --profile-from-start off --target-processes all --kernel-name-base function "${KF[@]}" --launch-count "$LC" -f -o "$OUT/p3" \
        "${DRV[@]}" --mode ncu --out "$OUT" --tag p3 --shapes "$SHAPES3"; rc=$?
    NCU_DETAILS=1 ft_export_ncu "$OUT/p3" "$OUT/p3_ncu.log"
    $PY $L/phase_report.py --dir "$OUT" --tag p3 --problem $PROB --times "$OUT/kernels_n.csv" --gaps "$OUT/gaps_n.csv" \
        --shapes-csv "$OUT/shapes_n.csv" --sass "$OUT/p3.sass.csv" --raw "$OUT/p3.raw.csv" > "$OUT/p3_phase.log" 2>&1; tail -n 2 "$OUT/p3_phase.log"
    [[ $rc == 0 ]] && ft_done p3
  else
    echo "p3 skipped: ncu counters blocked or ncu missing (CAP_NCU=${CAP_NCU:-unknown})"
  fi
fi

report
echo "FT2 $PROB DONE $(date -u +%FT%TZ)"
