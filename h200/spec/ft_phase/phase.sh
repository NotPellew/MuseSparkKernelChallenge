#!/usr/bin/env bash
# All-kernel PHASE pass: every kernel of one candidate, split into phases (times at EVERY judge shape, ncu at selected shapes).
#   bash h200/spec/ft_phase/phase.sh <key> [passes]      key: bf16|prefill|attention|moe|decode|stack10
#   passes (comma list or "all" = warm,times,ncu,report):  warm times ncu report | stamp (separate, decode/stack10/moe only)
#   env: OUT  CHUNKS=<ncu processes, selected shapes split evenly>  WARM=0|1  REUSE_FT2=0|1 (reuse h200/results/ft2/<key>/kernels_n.csv)
#        FORCE=1  PY  NCU_TIMEOUT=<s per chunk>  MIX=family|inst  PHASE_SHAPES=<comma list | all> (overrides the selection)
# ncu shapes (KernelLab zw must-fix 3, T3 2026-10-31): phase_shapes.py picks the smallest / median / largest TASK-floor shape plus
#   a greedy cover so every kernel family (MIX=inst: every instantiation) in kernels_n.csv is profiled at >= 1 shape. The pick is
#   written once to $OUT/shapes_sel.list (+ reasoning in shapes_sel.txt) and reused on resume, so the chunk markers stay valid.
# What it does (README.md has the readings):
#   warm   ftdrv --mode warm over all shapes (the cold first prepare happens here, not in a profiled run)
#   times  clean per-kernel in-graph times: nsys --cuda-graph-trace=node, 25 + 3 warm replays/shape (or reuse FT-2's)
#   ncu    ncu node mode, ONE launch per kernel node, --clock-control none --cache-control all, sections SourceCounters
#          WarpStateStats LaunchStats SpeedOfLight, --import-source yes (warp-stall PC sampling); exports raw + source pages
#   report phase_report.py: SASS -> phases (phase_attr.py), phase us = sample share x clean kernel time
#   stamp  where a stamp build exists: decode = stack9 stamp (cand_s9_stamp.py; stack10 = stack9 + a HOST-only smem change, device
#          code identical -> the stack9 stamps stand for both), MoE = round2 stp_run.py (c1b STP stamps). Existing scripts, existing
#          shapes (decode T1/2/4/8/16 sliding, MoE bs 1/8/16): the shapes outside that set have ncu-proportion only.
# Measurement only. No okc. Failures are recorded in the logs and the summary, never silent.
set -uo pipefail
cd "$(dirname "$0")/../../.."
REPO=$PWD
L=h200/spec/ft_phase
KEY=${1:?usage: phase.sh <bf16|prefill|attention|moe|decode|stack10> [passes]}
PASSES=${2:-all}
case $KEY in
  bf16|attention|moe) PROB=$KEY; DEFCH=1 ;;
  prefill|decode) PROB=$KEY; DEFCH=2 ;;
  stack10) PROB=decode; DEFCH=2 ;;
  *) echo "unknown key $KEY"; exit 2 ;;
esac
CHUNKS=${CHUNKS:-$DEFCH}
OUT=${OUT:-h200/results/ft_phase/$KEY}
mkdir -p "$OUT"
source $L/ftsh.sh
want() { [[ "$PASSES" == all && "$1" != stamp ]] || [[ ",$PASSES," == *",$1,"* ]]; }
report() {
  if ls "$OUT"/ncu_c*.schedule.json >/dev/null 2>&1; then
    for t in $(ls "$OUT"/ncu_c*.schedule.json 2>/dev/null | sed 's/.*ncu_\(c[0-9]*\)\.schedule.json/\1/'); do
      $PY $L/phase_report.py --dir "$OUT" --tag $t --problem $KEY --times "$OUT/kernels_n.csv" --gaps "$OUT/gaps_n.csv" \
          --shapes-csv "$OUT/shapes_n.csv" --sass "$OUT/ncu_$t.sass.csv" --raw "$OUT/ncu_$t.raw.csv" > "$OUT/report_$t.log" 2>&1
      tail -n 2 "$OUT/report_$t.log"
    done
  else
    echo "report: no ncu chunk finished yet"
  fi
}
ft_trap report
echo "PHASE $KEY start $(date -u +%FT%TZ) passes=$PASSES chunks=$CHUNKS out=$OUT"
if [[ $KEY == stack10 ]]; then
  CAND=problems/decode_layer/stack/stack10/cand_stack10.py
  (cd problems/decode_layer/stack/stack10 && grep " cand_stack10.py$" MD5SUMS | md5sum -c --quiet -) || { echo "stack10 cand md5 mismatch vs stack10/MD5SUMS"; exit 1; }
else
  CAND=$(ft_cand $KEY) || { echo "CANDIDATE sha256 mismatch vs h200/BOARD.json"; exit 1; }
fi
echo "cand $(md5sum $CAND)" | tee "$OUT/stamp.txt"
(cd $L && md5sum -c --quiet MD5SUMS 2>&1 | head -3) || true
ft_find_tools
echo "ncu=${NCU:-MISSING} nsys=${NSYS:-MISSING}" | tee -a "$OUT/stamp.txt"
DRV=($PY $L/ftdrv.py --problem $PROB --cand $CAND)
if [[ $PROB == decode ]]; then   # judge-image builds staged in the repo (same list as stack10/s10_jobs.sh); copy-if-absent, no compile needed
  D=${TORCH_EXTENSIONS_DIR:-/okc_cache/torch_ext}; mkdir -p "$D"
  SS=problems/decode_layer/stack; DL=problems/decode_layer
  for d in $SS/stack10/ext_cache/*/ $SS/stack9/ext_cache/*/ $SS/ext_cache/*/ $DL/v2b_t16/ext_cache/*/ $DL/o1_nobarrier/ext_cache/*/ $DL/np2rr_v2b/ext_cache/*/; do
    [ -d "$d" ] || continue; n=$(basename $d); [ -d $D/$n ] || { cp -a $d $D/$n && rm -f $D/$n/lock && echo "installed $n"; }
  done
fi
$PY $L/ftdrv.py --problem $PROB --cand $CAND --mode list --out "$OUT" > "$OUT/shapes_list.txt"
NSHAPES=$(grep -c . "$OUT/shapes_list.txt")
echo "$NSHAPES judge shapes"

if want warm && [[ "${WARM:-1}" == 1 ]] && ! ft_is_done warm; then
  ft_step warm 1500 "${DRV[@]}" --mode warm --out "$OUT" --tag w && ft_done warm
fi

if want times && ! ft_is_done times; then
  F2=h200/results/ft2/$KEY
  if [[ "${REUSE_FT2:-1}" == 1 && -f $F2/kernels_n.csv && -f $F2/gaps_n.csv && -f $F2/shapes_n.csv ]]; then
    cp $F2/kernels_n.csv $F2/gaps_n.csv $F2/shapes_n.csv "$OUT/"; echo "times: reused FT-2's node trace tables from $F2"; ft_done times
  elif [[ -n "$NSYS" ]]; then
    ft_step times_nsys 1500 $NSYS profile -t cuda,nvtx --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop \
        --force-overwrite true -o "$OUT/n" "${DRV[@]}" --mode nsys --out "$OUT" --tag n --reps 25 --warm 3; rc=$?
    ft_step times_stats 300 $NSYS stats --report cuda_gpu_trace --format csv --force-export true -o "$OUT/n" "$OUT/n.nsys-rep"
    ft_step times_report 120 $PY $L/nsys_report.py --trace "$OUT/n_cuda_gpu_trace.csv" --schedule "$OUT/nsys_n.schedule.json" --out "$OUT" --tag n; rcr=$?
    tail -n 3 "$OUT/times_report.log" | cut -c1-200
    [[ $rc == 0 && $rcr == 0 ]] && ft_done times
  else
    echo "times skipped: nsys missing (phase us will be empty; shares only)"
  fi
fi

if want ncu && ! ft_is_done ncu; then
  if [[ -z "$NCU" ]]; then echo "ncu missing: skipped"
  else
    ft_step ncu_probe 180 $NCU --section SpeedOfLight --launch-count 1 -f -o "$OUT/ncu_probe" $PY -c "import torch;a=torch.randn(512,512,device='cuda');(a@a).sum().item()"
    if grep -q "ERR_NVGPUCTRPERM\|not permitted\|resource was unavailable" "$OUT/ncu_probe.log"; then
      echo "ncu COUNTERS BLOCKED: phase pass cannot run on this box (see ncu_probe.log)"; ft_done ncu_blocked
    else
      if [[ -n "${PHASE_SHAPES:-}" ]]; then
        [[ $PHASE_SHAPES == all ]] && SEL=$(seq -s, 0 $((NSHAPES - 1))) || SEL=$PHASE_SHAPES
        echo "ncu shapes: PHASE_SHAPES override" > "$OUT/shapes_sel.txt"
      elif [[ -s "$OUT/shapes_sel.list" && "${FORCE:-0}" != 1 ]]; then
        SEL=$(cat "$OUT/shapes_sel.list"); echo "ncu shapes: reused $OUT/shapes_sel.list"
      else
        SEL=$($PY $L/phase_shapes.py --list "$OUT/shapes_list.txt" --kernels "$OUT/kernels_n.csv" --shapes-csv "$OUT/shapes_n.csv" \
              --mix "${MIX:-family}" 2> "$OUT/shapes_sel.txt") || SEL=""
      fi
      [[ -n "$SEL" ]] || { echo "ncu shapes: selection FAILED (see shapes_sel.txt): every shape"; SEL=$(seq -s, 0 $((NSHAPES - 1))); }
      echo "$SEL" > "$OUT/shapes_sel.list"
      sed 's/^/   /' "$OUT/shapes_sel.txt" | cut -c1-220
      IFS=, read -ra SELA <<< "$SEL"; NSEL=${#SELA[@]}
      echo "ncu at $NSEL of $NSHAPES shapes: $SEL"
      per=$(( (NSEL + CHUNKS - 1) / CHUNKS )); okall=1
      for ((c = 0; c < CHUNKS; c++)); do
        lo=$((c * per)); (( lo >= NSEL )) && break
        SH=$(IFS=,; echo "${SELA[*]:lo:per}")
        ft_is_done ncu_c$c && { echo "chunk c$c done earlier"; continue; }
        ft_step ncu_c$c ${NCU_TIMEOUT:-1500} $NCU --profile-from-start off --target-processes all --clock-control none --cache-control all \
            --graph-profiling node --kernel-name-base demangled --launch-count 5000 \
            --section SourceCounters --section WarpStateStats --section LaunchStats --section SpeedOfLight --import-source yes \
            -f -o "$OUT/ncu_c$c" "${DRV[@]}" --mode ncu --out "$OUT" --tag c$c --shapes "$SH"
        rc=$?
        ft_export_ncu "$OUT/ncu_c$c" "$OUT/ncu_c$c.log"
        [[ $rc == 0 && -f "$OUT/ncu_c$c.schedule.json" ]] && ft_done ncu_c$c || okall=0
        report
      done
      [[ $okall == 1 ]] && ft_done ncu
    fi
  fi
fi

if want report; then report; fi

if want stamp; then
  case $KEY in
    decode|stack10)
      S=problems/decode_layer/stack/stamp
      SO=$OUT/stamp_s9; mkdir -p $SO
      (cd $S && md5sum -c --quiet MD5SUMS) || { echo "stamp/MD5SUMS mismatch"; exit 1; }
      D=${TORCH_EXTENSIONS_DIR:-/okc_cache/torch_ext}
      for d in $S/ext_cache/*/; do [ -d "$d" ] || continue; n=$(basename $d); [ -d $D/$n ] || { cp -a $d $D/$n && rm -f $D/$n/lock && echo "installed $n"; }; done
      ft_step stamp_clock 300 $PY $S/stamp_drv.py --clock-only
      grep -q "^CLOCK OK" "$OUT/stamp_clock.log" || { echo "stamp: SM clock not steady (exit 4 rule): stamps skipped"; tail -3 "$OUT/stamp_clock.log"; }
      if grep -q "^CLOCK OK" "$OUT/stamp_clock.log"; then
        ft_step stamp_run 900 $PY $S/stamp_drv.py $S/cand_s9_stamp.py $SO --reps 30
        $PY $S/stamp_sum.py $SO > $SO/summary.txt 2>&1; tail -n 12 $SO/summary.txt | cut -c1-200
      fi ;;
    moe)
      R=h200/results/round2_opus1
      # existing stamp harness; STP_PROC=ft writes stp_h200_pft.json (never the p1/p2 files or gate_c1.txt of the earlier probe)
      export STP_ROUNDS=${STP_ROUNDS:-40} STP_PROC=ft
      ft_step stamp_stp 900 $PY -u problems/moe_w4a16/round2/stp_run.py
      cp $R/stp_h200_pft.json "$OUT/" 2>/dev/null && echo "copied stp_h200_pft.json" ;;
    *) echo "no stamp build for $KEY" ;;
  esac
fi
gzip -f "$OUT"/ncu_c*.sass.csv 2>/dev/null   # the source exports are 100+ MB; phase_attr.read_blocks reads .csv.gz
echo "PHASE $KEY DONE $(date -u +%FT%TZ)"
