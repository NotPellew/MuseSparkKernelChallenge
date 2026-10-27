#!/usr/bin/env bash
# compress.sat.ncu_czk: Nsight Compute on the czk lab kernels (MEASUREMENT ONLY). Is the compressed czk kernel
# DRAM-, issue/ALU- or latency-bound, and how does it differ from the plain-bf16 control, the Triton incumbent and lsk?
#
# usage: bash cz_ncu.sh --out DIR [--shapes pooler:1,pooler:32] [--from cz_lab_summary.json] [--full-count 2]
#                       [--name czk] [--no-lsk]
# 1. fast metric set (bytes, DRAM %, SM %, issue %, ALU pipe, occupancy, regs, warp-stall breakdown) on every kernel
#    of the driver's profiler range: per shape inc / czk1 (compressed) / czk0 (plain, same cfg) / czk5 (cp.async
#    ring) / lsk; --cache-control all = cold L2 per kernel, --clock-control none (lock clocks first, setup.sh does).
# 2. --set full on the first FULL_COUNT compressed czk launches (czk_m1_*), details page exported.
# 3. summary: h200/ncu_summary.py + cz_ncu_drv.py --summarize (per-kernel verdict, DECISION lines, METRICS_JSON).
# Exit: 0 ok, 3 ncu missing / counters blocked (run_all: skipped), 1 error.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
H200="$(cd "$HERE/../../.." && pwd)"
PY="${PY:-python3}"
OUT="" SHAPES="pooler:1,pooler:32" FROM="" FULLCOUNT=2 NAME="czk" NOLSK=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --out) OUT="$2"; shift 2 ;;
    --shapes) SHAPES="$2"; shift 2 ;;
    --from) FROM="$2"; shift 2 ;;
    --full-count) FULLCOUNT="$2"; shift 2 ;;
    --name) NAME="$2"; shift 2 ;;
    --no-lsk) NOLSK=(--no-lsk); shift ;;
    -h|--help) sed -n '2,12p' "$0"; exit 0 ;;
    *) echo "cz_ncu.sh: unknown arg $1" >&2; exit 1 ;;
  esac
done
OUT="${OUT:-${OKC_EXP_OUT:-/tmp/cz_ncu}}"
mkdir -p "$OUT"

find_ncu() {
  if [[ -n "${OKC_NCU:-}" && -x "${OKC_NCU}" ]]; then echo "$OKC_NCU"; return; fi
  if command -v ncu >/dev/null 2>&1; then command -v ncu; return; fi
  local c
  for c in /usr/local/cuda/bin/ncu /usr/local/cuda-*/bin/ncu /opt/nvidia/nsight-compute/*/ncu; do
    [[ -x "$c" ]] && { echo "$c"; return; }
  done
}
NCU="$(find_ncu)"
if [[ -z "$NCU" ]]; then echo "cz_ncu.sh: ncu not found"; exit 3; fi
echo "cz_ncu.sh: $NCU ($("$NCU" --version 2>/dev/null | tail -1))"
blocked() { grep -q "ERR_NVGPUCTRPERM\|resource was unavailable" "$1"; }

DRV=("$HERE/cz_ncu_drv.py" --shapes "$SHAPES" --order-out "$OUT/$NAME.order.json" "${NOLSK[@]}")
DRVF=("$HERE/cz_ncu_drv.py" --shapes "$SHAPES" --order-out "$OUT/$NAME.full_order.json" --no-lsk)
[[ -n "$FROM" && -f "$FROM" ]] && { DRV+=(--from "$FROM"); DRVF+=(--from "$FROM"); }
KRX="czk_m|_skinny_kernel|lsk_kernel"
COMMON=(--profile-from-start off --target-processes all --clock-control none --cache-control all
        --kernel-name-base demangled)

STALLS="barrier branch_resolving dispatch_stall drain lg_throttle long_scoreboard math_pipe_throttle membar mio_throttle misc no_instruction not_selected selected short_scoreboard sleeping tex_throttle wait"
FAST="gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed"
FAST+=",sm__throughput.avg.pct_of_peak_sustained_elapsed,sm__warps_active.avg.pct_of_peak_sustained_active"
FAST+=",launch__registers_per_thread,launch__grid_size,launch__block_size,launch__shared_mem_per_block_dynamic"
FAST+=",launch__occupancy_limit_registers,launch__waves_per_multiprocessor,lts__t_sector_hit_rate.pct"
FAST+=",sm__inst_executed.sum,smsp__cycles_active.avg,sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active"
for s in $STALLS; do FAST+=",smsp__average_warps_issue_stalled_${s}_per_issue_active.ratio"; done
EXT="$FAST,smsp__issue_active.avg.pct_of_peak_sustained_active,sm__pipe_alu_cycles_active.avg.pct_of_peak_sustained_active"
EXT+=",sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active,sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_active"
CORE="gpu__time_duration.sum,dram__bytes_read.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed,sm__throughput.avg.pct_of_peak_sustained_elapsed,launch__registers_per_thread"

rc_all=0
LOG="$OUT/$NAME.fast.log"
: >"$LOG"
for MET in "$EXT" "$FAST" "$CORE"; do
  "$NCU" "${COMMON[@]}" --kernel-name "regex:$KRX" --launch-count 200 --metrics "$MET" -f -o "$OUT/$NAME.fast" \
      "$PY" "${DRV[@]}" >>"$LOG" 2>&1
  rc=$?
  if blocked "$LOG"; then echo "cz_ncu.sh: performance counters blocked (ERR_NVGPUCTRPERM / DCGM): need root / SYS_ADMIN"; exit 3; fi
  if [[ $rc -ne 0 ]] && grep -qi "failed to find metric\|invalid metric\|unknown metric" "$LOG"; then
    echo "cz_ncu.sh: metric set unsupported here, retrying with a smaller set"; continue
  fi
  break
done
grep "^NCU_ORDER\|^PIN\|cz_ncu_drv:" "$LOG" | head -40
if [[ -f "$OUT/$NAME.fast.ncu-rep" ]]; then
  "$NCU" -i "$OUT/$NAME.fast.ncu-rep" --csv --page raw --print-units base >"$OUT/$NAME.fast.csv" 2>>"$LOG"
  echo "cz_ncu.sh: fast -> $OUT/$NAME.fast.ncu-rep ($(($(wc -l <"$OUT/$NAME.fast.csv") - 2)) kernel results)"
  "$PY" "$H200/ncu_summary.py" "$OUT/$NAME.fast.csv" --out "$OUT/$NAME.summary.csv" || true
  "$PY" "$HERE/cz_ncu_drv.py" --summarize "$OUT/$NAME.fast.csv" --order "$OUT/$NAME.order.json" \
      --out "$OUT/$NAME.verdict.json" || rc_all=1
else
  echo "cz_ncu.sh: fast set failed (rc=$rc); tail of $LOG:"; tail -20 "$LOG"; exit 1
fi

if [[ "$FULLCOUNT" -gt 0 ]]; then
  LOG="$OUT/$NAME.full.log"
  "$NCU" "${COMMON[@]}" --kernel-name "regex:czk_m1_" --launch-count "$FULLCOUNT" --set full --import-source on \
      -f -o "$OUT/$NAME.full" "$PY" "${DRVF[@]}" >"$LOG" 2>&1
  if blocked "$LOG"; then echo "cz_ncu.sh: counters blocked on the full set"; exit 3; fi
  if [[ -f "$OUT/$NAME.full.ncu-rep" ]]; then
    "$NCU" -i "$OUT/$NAME.full.ncu-rep" --page details >"$OUT/$NAME.details.txt" 2>>"$LOG"
    echo "cz_ncu.sh: full -> $OUT/$NAME.full.ncu-rep (details: $OUT/$NAME.details.txt)"
    grep -iE "DRAM Throughput|Memory Throughput|Duration|Issue Slots Busy|Achieved Occupancy|Registers Per" \
        "$OUT/$NAME.details.txt" | head -24
  else
    echo "cz_ncu.sh: full set failed; tail of $LOG:"; tail -15 "$LOG"; rc_all=1
  fi
fi
exit $rc_all
