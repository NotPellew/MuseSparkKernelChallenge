#!/usr/bin/env bash
# Nsight Compute on one candidate x one shape (graph replays), fast metric set + full set + graph totals.
#
# usage: bash h200/ncu.sh --cand FILE [--problem bf16] (--index N | --shape 'm 1, layer qkv_gate')
#             [--kernel REGEX] [--fast-kernel REGEX (fast set only; default = --kernel)]
#             [--count 3 (replays, fast set)] [--full-count 1 (kernel launches, full set)]
#             [--set fast|full|both] [--mode graph|eager] [--graph-profiling node|graph] [--no-graph-totals]
#             [--clock none|base] [--fresh-cache] [--out DIR] [--name NAME]
#
# CUDA graphs: --mode graph (default) replays the captured graph as the judge does. With --graph-profiling node
# (default) ncu profiles every kernel NODE of the graph as its own result (kernel replay). CAVEAT: --cache-control all
# flushes the caches before EVERY profiled kernel, so each kernel starts with a cold L2 -- the judge only starts the
# GRAPH cold, and later kernels may hit data an earlier kernel left in L2. Per-kernel DRAM bytes / durations of
# downstream kernels are therefore pessimistic. The NAME.graph result (--graph-profiling graph, on by default in graph
# mode; --no-graph-totals to skip) profiles the whole replay as ONE result after a single flush: judge-like totals
# (duration, DRAM bytes) including inter-kernel L2 reuse and PDL overlap. --mode eager profiles plain kernel_fn calls.
# Clocks: --clock none (default) keeps the box's clocks (lock them to 1980 MHz with nvidia-smi -lgc first);
# ncu's own default would lock to base clock and distort durations.
# Caches: the warm Triton / torch-extension caches are used (no recompiles); --fresh-cache uses empty ones (cold
# compile, minutes for big files). SASS sizes come from the warm caches, filtered to the profiled kernels' names.
#
# Outputs in DIR: NAME.fast.ncu-rep/.csv, NAME.full.ncu-rep, NAME.graph.ncu-rep/.csv, NAME.details.txt, NAME.sass.csv,
#                 NAME.summary.csv, NAME.sass_sizes.csv
# Exit: 0 ok, 3 ncu missing / counters blocked (ERR_NVGPUCTRPERM) -> run_all marks "skipped", 1 error.
set -uo pipefail
H200="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PY:-python3}"
CAND="" PROBLEM="" INDEX="" SHAPE="" KERNEL=".*" COUNT=3 FULLCOUNT=1 SET="both" MODE="graph" GPROF="node"
CLOCK="none" OUT="" NAME="" FRESH=0 GTOTALS=1 FKERNEL=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --cand) CAND="$2"; shift 2 ;;
    --problem) PROBLEM="$2"; shift 2 ;;
    --index) INDEX="$2"; shift 2 ;;
    --shape) SHAPE="$2"; shift 2 ;;
    --kernel) KERNEL="$2"; shift 2 ;;
    --fast-kernel) FKERNEL="$2"; shift 2 ;;
    --count) COUNT="$2"; shift 2 ;;
    --full-count) FULLCOUNT="$2"; shift 2 ;;
    --set) SET="$2"; shift 2 ;;
    --mode) MODE="$2"; shift 2 ;;
    --graph-profiling) GPROF="$2"; shift 2 ;;
    --clock) CLOCK="$2"; shift 2 ;;
    --fresh-cache) FRESH=1; shift ;;
    --no-graph-totals) GTOTALS=0; shift ;;
    --out) OUT="$2"; shift 2 ;;
    --name) NAME="$2"; shift 2 ;;
    -h|--help) sed -n '2,28p' "$0"; exit 0 ;;
    *) echo "ncu.sh: unknown arg $1" >&2; exit 1 ;;
  esac
done
[[ -n "$CAND" ]] || { echo "ncu.sh: --cand required" >&2; exit 1; }
OUT="${OUT:-$H200/results/ncu_adhoc}"
NAME="${NAME:-$(basename "$CAND" .py)_${INDEX:-x}}"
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
if [[ -z "$NCU" ]]; then echo "ncu.sh: ncu not found (setup.sh installs it)"; exit 3; fi
echo "ncu.sh: $NCU ($("$NCU" --version 2>/dev/null | tail -1))"

DRV=("$H200/profile_one.py" "$CAND" --mode "$MODE")
[[ $FRESH == 1 ]] && DRV+=(--cache-dir "$OUT/$NAME.cache")
[[ -n "$PROBLEM" ]] && DRV+=(--problem "$PROBLEM")
[[ -n "$INDEX" ]] && DRV+=(--index "$INDEX")
[[ -n "$SHAPE" ]] && DRV+=(--shape "$SHAPE")

BASE=(--profile-from-start off --target-processes all --clock-control "$CLOCK" --cache-control all
      --kernel-name-base demangled)
[[ "$MODE" == graph ]] && BASE+=(--graph-profiling "$GPROF")
COMMON=("${BASE[@]}" --kernel-name "regex:$KERNEL")                 # full set
FCOMMON=("${BASE[@]}" --kernel-name "regex:${FKERNEL:-$KERNEL}")    # fast set

# fast set: bytes, throughput, occupancy, registers, warp-stall breakdown (incl. no_instruction = icache misses)
STALLS="barrier branch_resolving dispatch_stall drain gmma imc_miss lg_throttle long_scoreboard math_pipe_throttle membar mio_throttle misc no_instruction not_selected selected short_scoreboard sleeping tex_throttle wait"
FAST="gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed"
FAST+=",sm__throughput.avg.pct_of_peak_sustained_elapsed,sm__warps_active.avg.pct_of_peak_sustained_active"
FAST+=",launch__registers_per_thread,launch__grid_size,launch__block_size,launch__shared_mem_per_block_dynamic"
FAST+=",launch__shared_mem_per_block_static,launch__occupancy_limit_registers,launch__waves_per_multiprocessor"
FAST+=",lts__t_sector_hit_rate.pct,sm__inst_executed.sum,smsp__cycles_active.avg"
# tensor pipe: on GH100 the hmma metric counts HMMA/HFMA2.MMA/HGMMA/QGMMA (wgmma included); _tensor_ = all tensor ops;
# the gmma instruction count says whether wgmma is used at all (ncu --query-metrics --chip gh100)
FAST+=",sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_active"
FAST+=",sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active,sm__inst_executed_pipe_tensor_op_gmma.sum"
for s in $STALLS; do FAST+=",smsp__average_warps_issue_stalled_${s}_per_issue_active.ratio"; done
CORE="gpu__time_duration.sum,dram__bytes_read.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed,sm__throughput.avg.pct_of_peak_sustained_elapsed,launch__registers_per_thread"

# ncu can print ERR_NVGPUCTRPERM and still exit 0: always grep. DCGM profiling holding the counters looks like
# "driver resource was unavailable" (pause it on the host: sudo dcgmi profile --pause).
blocked() { grep -q "ERR_NVGPUCTRPERM\|resource was unavailable" "$1"; }
rc_all=0

if [[ "$SET" == fast || "$SET" == both ]]; then
  LOG="$OUT/$NAME.fast.log"
  "$NCU" "${FCOMMON[@]}" --launch-count "$((COUNT * 200))" --metrics "$FAST" -f -o "$OUT/$NAME.fast" \
      "$PY" "${DRV[@]}" --iters "$COUNT" >"$LOG" 2>&1
  rc=$?
  if blocked "$LOG"; then echo "ncu.sh: performance counters blocked (ERR_NVGPUCTRPERM): need root / --cap-add SYS_ADMIN"; exit 3; fi
  if [[ $rc -ne 0 ]] && grep -qi "failed to find metric\|invalid metric" "$LOG"; then
    echo "ncu.sh: some fast metrics unsupported here; retrying with the core set"
    "$NCU" "${FCOMMON[@]}" --launch-count "$((COUNT * 200))" --metrics "$CORE" -f -o "$OUT/$NAME.fast" \
        "$PY" "${DRV[@]}" --iters "$COUNT" >>"$LOG" 2>&1
    rc=$?
  fi
  if [[ -f "$OUT/$NAME.fast.ncu-rep" ]]; then
    "$NCU" -i "$OUT/$NAME.fast.ncu-rep" --csv --page raw --print-units base >"$OUT/$NAME.fast.csv" 2>>"$LOG"
    echo "ncu.sh: fast -> $OUT/$NAME.fast.ncu-rep ($(($(wc -l <"$OUT/$NAME.fast.csv") - 2)) kernel results)"
  else
    echo "ncu.sh: fast set failed (rc=$rc); tail of $LOG:"; tail -15 "$LOG"; rc_all=1
  fi
fi

if [[ "$SET" == full || "$SET" == both ]]; then
  LOG="$OUT/$NAME.full.log"
  # full set on the first FULLCOUNT matching kernel launches of ONE replay
  "$NCU" "${COMMON[@]}" --launch-count "$FULLCOUNT" --set full --import-source on -f -o "$OUT/$NAME.full" \
      "$PY" "${DRV[@]}" --iters 1 >"$LOG" 2>&1
  rc=$?
  if blocked "$LOG"; then echo "ncu.sh: performance counters blocked (ERR_NVGPUCTRPERM)"; exit 3; fi
  if [[ -f "$OUT/$NAME.full.ncu-rep" ]]; then
    "$NCU" -i "$OUT/$NAME.full.ncu-rep" --page details >"$OUT/$NAME.details.txt" 2>>"$LOG"
    "$NCU" -i "$OUT/$NAME.full.ncu-rep" --page source --print-source sass --csv >"$OUT/$NAME.sass.csv" 2>>"$LOG" || true
    echo "ncu.sh: full -> $OUT/$NAME.full.ncu-rep (details: $OUT/$NAME.details.txt)"
  else
    echo "ncu.sh: full set failed (rc=$rc); tail of $LOG:"; tail -15 "$LOG"; rc_all=1
  fi
fi

if [[ "$MODE" == graph && $GTOTALS == 1 && ( "$SET" == fast || "$SET" == both ) ]]; then
  LOG="$OUT/$NAME.graph.log"
  # the whole replay as one result, one flush before it (judge-like): totals incl. L2 reuse between kernels
  GCOMMON=(--profile-from-start off --target-processes all --clock-control "$CLOCK" --cache-control all
           --graph-profiling graph)
  "$NCU" "${GCOMMON[@]}" --launch-count 1 --metrics "$CORE,dram__bytes_write.sum" -f -o "$OUT/$NAME.graph" \
      "$PY" "${DRV[@]}" --iters 1 >"$LOG" 2>&1
  if [[ -f "$OUT/$NAME.graph.ncu-rep" ]]; then
    "$NCU" -i "$OUT/$NAME.graph.ncu-rep" --csv --page raw --print-units base >"$OUT/$NAME.graph.csv" 2>>"$LOG"
    "$PY" - "$OUT/$NAME.graph.csv" <<'PYEOF' || true
import csv, sys
rows = [r for r in csv.reader(open(sys.argv[1], errors="replace")) if r]
h = next((i for i, r in enumerate(rows) if r[0] == "ID"), None)
if h is not None:
    head, body = rows[h], [r for r in rows[h + 1:] if r[0] and r[0][0].isdigit()]
    for r in body[:1]:
        d = dict(zip(head, r))
        def f(k):
            try:
                return float(str(d.get(k, "")).replace(",", ""))
            except ValueError:
                return None
        t, b = f("gpu__time_duration.sum"), f("dram__bytes_read.sum")
        if t:
            print(f"METRIC graph_us={t / 1e3:.2f}" + (f" graph_dram_read_mb={b / 2**20:.1f} graph_tbps={b / t / 1e3:.2f}" if b else ""))
PYEOF
  else
    echo "ncu.sh: graph totals failed (see $LOG; older ncu may lack --graph-profiling graph)"; tail -5 "$LOG"
  fi
fi

# SASS (machine code) sizes of the profiled kernels: fresh cache = only this file's kernels; warm caches = filtered
if [[ $FRESH == 1 ]]; then
  "$PY" "$H200/sass_sizes.py" "$OUT/$NAME.cache" --csv "$OUT/$NAME.sass_sizes.csv" >/dev/null 2>&1 || true
elif [[ -f "$OUT/$NAME.fast.csv" ]]; then
  "$PY" "$H200/sass_sizes.py" --warm --names-from "$OUT/$NAME.fast.csv" --csv "$OUT/$NAME.sass_sizes.csv" >/dev/null 2>&1 || true
fi
if [[ -f "$OUT/$NAME.fast.csv" ]]; then
  "$PY" "$H200/ncu_summary.py" "$OUT/$NAME.fast.csv" --sass "$OUT/$NAME.sass.csv" --elf "$OUT/$NAME.sass_sizes.csv" \
      --out "$OUT/$NAME.summary.csv" || rc_all=1
fi
exit $rc_all
