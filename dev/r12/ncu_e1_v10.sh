#!/usr/bin/env bash
# E1 v10 (o m=1 and m=8) next to kernel_fn. Fast ncu set: instructions, bytes, stalls.
# Warmup is outside the profile. One range per launch. See dev/r12/NOTES.md.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
cd "$REPO"
PY="${PY:-python3}"
NCU="${OKC_NCU:-ncu}"
if ! command -v "$NCU" >/dev/null 2>&1; then
  for c in /usr/local/cuda/bin/ncu /opt/nvidia/nsight-compute/*/ncu; do
    [[ -x "$c" ]] && NCU="$c" && break
  done
fi
D="$REPO/h200/results/dev/e1v10"
mkdir -p "$D"
LOG="$D/run.log"
STALLS="barrier branch_resolving dispatch_stall drain gmma imc_miss lg_throttle long_scoreboard math_pipe_throttle membar mio_throttle misc no_instruction not_selected selected short_scoreboard sleeping tex_throttle wait"
MET="gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed"
MET+=",sm__throughput.avg.pct_of_peak_sustained_elapsed,sm__warps_active.avg.pct_of_peak_sustained_active"
MET+=",launch__registers_per_thread,launch__grid_size,launch__block_size,launch__waves_per_multiprocessor"
MET+=",lts__t_sector_hit_rate.pct,lts__t_bytes.sum,sm__inst_executed.sum"
MET+=",sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active"
for s in $STALLS; do MET+=",smsp__average_warps_issue_stalled_${s}_per_issue_active.ratio"; done
CORE="gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,sm__inst_executed.sum,lts__t_bytes.sum"
CORE+=",sm__warps_active.avg.pct_of_peak_sustained_active,launch__registers_per_thread"
CORE+=",smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio"
CORE+=",smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio"
CORE+=",smsp__average_warps_issue_stalled_not_selected_per_issue_active.ratio"
CORE+=",smsp__average_warps_issue_stalled_no_instruction_per_issue_active.ratio"

echo "[e1v10] $(date -u +%H:%M:%S) ncu=$("$NCU" --version 2>&1 | grep -i version | head -1) out=$D" | tee "$LOG"
rm -f "$D/e1v10.ncu-rep" "$D/e1v10_raw.csv"
set +e
"$NCU" --target-processes all --clock-control none --profile-from-start off \
  --cache-control none --kernel-name-base demangled --metrics "$MET" \
  -f -o "$D/e1v10" "$PY" "$REPO/dev/r12/ncu_e1_v10.py" 2>&1 | tee -a "$LOG"
rc=${PIPESTATUS[0]}
if [[ $rc -ne 0 ]] && grep -qi "failed to find metric\|invalid metric" "$LOG"; then
  echo "[e1v10] retrying with the core metric set" | tee -a "$LOG"
  "$NCU" --target-processes all --clock-control none --profile-from-start off \
    --cache-control none --kernel-name-base demangled --metrics "$CORE" \
    -f -o "$D/e1v10" "$PY" "$REPO/dev/r12/ncu_e1_v10.py" 2>&1 | tee -a "$LOG"
  rc=${PIPESTATUS[0]}
fi
set -e
if grep -q "ERR_NVGPUCTRPERM\|resource was unavailable" "$LOG"; then
  echo "[e1v10] PROFILING BLOCKED: counters not permitted" | tee -a "$LOG"
  exit 3
fi
if [[ ! -f "$D/e1v10.ncu-rep" ]]; then
  echo "[e1v10] ERROR: no $D/e1v10.ncu-rep (ncu rc=$rc)" | tee -a "$LOG"
  exit 1
fi
"$NCU" -i "$D/e1v10.ncu-rep" --csv --page raw --print-units base >"$D/e1v10_raw.csv"
"$PY" "$REPO/h200/ncu_summary.py" "$D/e1v10_raw.csv" | tee -a "$LOG"
"$PY" "$REPO/dev/r12/ncu_e1_v10.py" --parse "$D/e1v10_raw.csv" | tee -a "$LOG"
echo "[e1v10] rc=$rc csv=$D/e1v10_raw.csv" | tee -a "$LOG"
exit "$rc"
