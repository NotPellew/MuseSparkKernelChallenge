#!/usr/bin/env bash
# M1 (window B, Q2 MoE math): Nsight Compute on the MoE board kernel c1b (h200/candidates/moe_w4a16/board1030_c1b, md5 832a2eae)
# at bs32 (moe_fused<false>) and bs256 (moe_fused<true>) on the judge seeds, read-only L2 flush. See README.md.
#   bash h200/spec/m1/m1.sh        env: OUT=... LAUNCHES=3 NCU=/path/to/ncu
# One exclusive GPU job, ~6 min warm (+~3 min if the WGS module is not in the extension cache). A failing step does not stop the job:
# summary.txt is rewritten after every step. --clock-control none is MANDATORY (the default `base` locks ~1455 MHz on this box).
set -uo pipefail
cd "$(dirname "$0")/../../.."
D=h200/spec/m1
OUT=${OUT:-h200/results/m1_moe_ncu}
LAUNCHES=${LAUNCHES:-3}
mkdir -p "$OUT"
LOGGER=""
cleanup() { [[ -n "$LOGGER" ]] && kill "$LOGGER" 2>/dev/null; }
trap cleanup EXIT
trap 'echo "M1 TERM/INT at $(date -u +%T): partial summary"; cleanup; summ; exit 143' TERM INT
summ() {
  { echo "# M1 summary (generated $(date -u +%FT%TZ)); reading rules: $D/README.md"; cat "$OUT/stamp.txt" 2>/dev/null; echo
    grep -h "M1_TIME\|M1_REF" "$OUT"/time_bs*.log 2>/dev/null; echo
    for bs in 32 256; do [[ -f "$OUT/bs$bs.sass.csv" ]] && grep -h "sm__cycles_elapsed.avg.per_second\|gpu__time_duration" "$OUT/bs$bs.raw.txt" 2>/dev/null | head -8; done; echo
    args=(); for bs in 32 256; do [[ -s "$OUT/bs$bs.sass.csv" ]] && args+=("bs$bs=$OUT/bs$bs.sass.csv"); done
    [[ ${#args[@]} -gt 0 ]] && python3 $D/m1_loops.py "${args[@]}" --top 10
  } > "$OUT/summary.txt" 2>&1
}
echo "M1 start $(date -u +%FT%TZ)" | tee "$OUT/stamp.txt"
echo "c1b md5 $(md5sum h200/candidates/moe_w4a16/board1030_c1b/cand_push_c1b.py | cut -c1-32)  (want 832a2eaefea0f102a92c17009a3010a7)" | tee -a "$OUT/stamp.txt"
nvidia-smi --query-gpu=name,clocks.sm,clocks.max.sm,clocks.mem,clocks_event_reasons.active,power.limit --format=csv | tee -a "$OUT/stamp.txt"
NCU=${NCU:-}
if [[ -z "$NCU" ]]; then
  if [[ -n "${OKC_NCU:-}" && -x "${OKC_NCU}" ]]; then NCU=$OKC_NCU
  elif command -v ncu >/dev/null 2>&1; then NCU=$(command -v ncu)
  else for c in /usr/local/cuda/bin/ncu /usr/local/cuda-*/bin/ncu /opt/nvidia/nsight-compute/*/ncu; do [[ -x "$c" ]] && { NCU=$c; break; }; done; fi
fi
echo "ncu ${NCU:-MISSING} ($([[ -n $NCU ]] && $NCU --version 2>/dev/null | tail -1))" | tee -a "$OUT/stamp.txt"

# 1) graph-timed reference run at both sizes: compiles and caches the WGS module, checks the output, gives the context times
for bs in 32 256; do
  echo "== time bs$bs $(date -u +%T)"
  nvidia-smi --query-gpu=timestamp,clocks.sm,clocks_event_reasons.active,power.draw --format=csv,noheader -lms 100 > "$OUT/clk_time_bs$bs.csv" 2>&1 & LOGGER=$!
  timeout -k 10 600 python3 -u $D/m1_drv.py --bs $bs --mode time > "$OUT/time_bs$bs.log" 2>&1; echo "rc=$?"
  kill $LOGGER 2>/dev/null; wait $LOGGER 2>/dev/null; LOGGER=""
  grep -h "M1_TIME\|M1_REF\|Traceback\|Error" "$OUT/time_bs$bs.log" | cut -c1-200
done
summ
[[ -n "$NCU" ]] || { echo "ncu missing"; exit 3; }

# 2) ncu: sections of the task (InstructionStats, SourceCounters = per-PC stall sampling, WarpStateStats, SchedulerStats) + launch/SOL context.
SEC=(--section LaunchStats --section Occupancy --section SpeedOfLight --section InstructionStats --section WarpStateStats --section SchedulerStats --section SourceCounters)
MET=gpu__time_duration.sum,sm__cycles_elapsed.avg.per_second,sm__cycles_elapsed.avg,sm__cycles_active.avg,launch__grid_size,launch__registers_per_thread,launch__shared_mem_per_block_dynamic,dram__bytes_read.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed
ncu_run() {   # ncu_run <bs> <extra ncu args...>
  local bs=$1; shift
  local n=bs$bs
  echo "== ncu bs$bs $* $(date -u +%T)"
  nvidia-smi --query-gpu=timestamp,clocks.sm,clocks_event_reasons.active,power.draw --format=csv,noheader -lms 100 > "$OUT/clk_$n.csv" 2>&1 & LOGGER=$!
  timeout -k 10 ${NCU_TIMEOUT:-170} $NCU --profile-from-start off --target-processes all --clock-control none --cache-control all \
      --kernel-name-base demangled --kernel-name "regex:moe_fused" --launch-count "$LAUNCHES" \
      --import-source yes --warp-sampling-interval 0 "$@" -f -o "$OUT/$n" \
      python3 -u $D/m1_drv.py --bs $bs --mode prof --launches "$LAUNCHES" > "$OUT/$n.log" 2>&1
  local rc=$?
  kill $LOGGER 2>/dev/null; wait $LOGGER 2>/dev/null; LOGGER=""
  grep -q "ERR_NVGPUCTRPERM\|resource was unavailable" "$OUT/$n.log" && echo "  COUNTERS BLOCKED"
  echo "  rc=$rc report=$([[ -f $OUT/$n.ncu-rep ]] && echo yes || echo NO) $(grep -c '==ERROR==' "$OUT/$n.log") error lines"
  if [[ -f "$OUT/$n.ncu-rep" ]]; then
    timeout 120 $NCU -i "$OUT/$n.ncu-rep" --page source --print-source sass --csv > "$OUT/$n.sass.csv" 2>>"$OUT/$n.log"
    timeout 60 $NCU -i "$OUT/$n.ncu-rep" --page details > "$OUT/$n.details.txt" 2>>"$OUT/$n.log"
    timeout 60 $NCU -i "$OUT/$n.ncu-rep" --page raw --csv --print-units base --metrics "$MET" > "$OUT/$n.raw.txt" 2>>"$OUT/$n.log"
  fi
  summ
}
for bs in 32 256; do
  ncu_run $bs "${SEC[@]}"
  # fallback if the per-PC stall columns are missing (section set not enough on this ncu): the full set, as the earlier jobs used
  if [[ ! -s "$OUT/bs$bs.sass.csv" ]] || ! head -3 "$OUT/bs$bs.sass.csv" | grep -q "Warp Stall Sampling"; then
    echo "  bs$bs: no per-PC stall columns -> retry with --set full"; ncu_run $bs --set full
  fi
done
cat "$OUT/summary.txt"
nvidia-smi --query-gpu=clocks.sm,clocks.mem,clocks_event_reasons.active --format=csv | tee -a "$OUT/stamp.txt"
echo "M1 DONE $(date -u +%FT%TZ)"
