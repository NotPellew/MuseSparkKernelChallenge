#!/usr/bin/env bash
# NCU pass over the top kernels of a problem's comparison (the optional step of h200/vjeux_cmp/cmp.py).
#
# usage: bash h200/vjeux_cmp/cmp_ncu.sh --problem decode [--shapes 0,4] [--files ours-o11a,vjeux]
#             [--top 3] [--iters 1] [--launch-cap 12] [--clock none] [--out DIR]
#
# Needs the timing+trace JSON of a previous `cmp.py --problem P` run (it picks the top kernels by traced time from
# results/P.json). Per (file, shape) it runs ncu once, with a --kernel-name regex of those top kernels, around the
# EAGER kernel_fn (h200/profile_one.py --mode eager: prepare + capture + warmup + cudaProfilerStart/Stop per call).
# Conventions follow h200/ncu.sh: --clock-control none (the box is locked to 1980 MHz by remote_dev.sh up),
# --cache-control all (cold L2 per profiled kernel), --profile-from-start off (only the profiler range).
#
# Metrics: duration, DRAM throughput %, achieved occupancy, inst issued per cycle, registers/thread, smem/block,
# grid/block size, and the full warp-stall breakdown. Raw CSVs land in results/ncu/<problem>/; fold them into
# results/<problem>.json and .md with `python3 h200/vjeux_cmp/cmp.py --problem P --ncu-parse`.
#
# Exit: 0 ok, 2 no plan / no ncu, 3 counters blocked (ERR_NVGPUCTRPERM), 1 ncu error.
set -uo pipefail
H200="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO="$(dirname "$H200")"
PY="${PY:-python3}"
PROBLEM="" SHAPES="" FILES="" TOP=3 ITERS=1 CAP=12 CLOCK="none" OUT=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --problem) PROBLEM="$2"; shift 2 ;;
    --shapes) SHAPES="$2"; shift 2 ;;
    --files) FILES="$2"; shift 2 ;;
    --top) TOP="$2"; shift 2 ;;
    --iters) ITERS="$2"; shift 2 ;;
    --launch-cap) CAP="$2"; shift 2 ;;
    --clock) CLOCK="$2"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    -h|--help) sed -n '2,26p' "$0"; exit 0 ;;
    *) echo "cmp_ncu.sh: unknown arg $1" >&2; exit 1 ;;
  esac
done
[[ -n "$PROBLEM" ]] || { echo "cmp_ncu.sh: --problem required" >&2; exit 1; }
OUT="${OUT:-$H200/vjeux_cmp/results/ncu/$PROBLEM}"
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
[[ -n "$NCU" ]] || { echo "cmp_ncu.sh: ncu not found (setup.sh installs it)"; exit 2; }
echo "cmp_ncu.sh: $NCU ($("$NCU" --version 2>/dev/null | tail -1))"

PLAN_ARGS=(--problem "$PROBLEM" --ncu-plan --ncu-top "$TOP")
[[ -n "$SHAPES" ]] && PLAN_ARGS+=(--ncu-shapes "$SHAPES")
[[ -n "$FILES" ]] && PLAN_ARGS+=(--ncu-files "$FILES")
PLAN="$("$PY" "$H200/vjeux_cmp/cmp.py" "${PLAN_ARGS[@]}")" || { echo "cmp_ncu.sh: no plan (run cmp.py --problem $PROBLEM first)"; exit 2; }
[[ -n "$PLAN" ]] || { echo "cmp_ncu.sh: empty plan"; exit 2; }

STALLS="barrier branch_resolving dispatch_stall drain gmma imc_miss lg_throttle long_scoreboard math_pipe_throttle membar mio_throttle misc no_instruction not_selected selected short_scoreboard sleeping tex_throttle wait"
METRICS="gpu__time_duration.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed"
METRICS+=",sm__warps_active.avg.pct_of_peak_sustained_active,sm__inst_issued.avg.per_cycle_active"
METRICS+=",launch__registers_per_thread,launch__shared_mem_per_block_dynamic,launch__grid_size,launch__block_size"
METRICS+=",dram__bytes_read.sum,dram__bytes_write.sum,lts__t_sector_hit_rate.pct"
for s in $STALLS; do METRICS+=",smsp__average_warps_issue_stalled_${s}_per_issue_active.ratio"; done

rc_all=0
n=0
while IFS=$'\t' read -r role idx shape rx calls file loose; do
  [[ -n "${role:-}" ]] || continue
  n=$((n + 1))
  name="${role}__s${idx}"
  echo "[$n] $role shape $idx (${calls} launches/call): $shape"
  LOG="$OUT/$name.log"
  run_ncu() {  # $1 = kernel regex, $2 = log
    "$NCU" --profile-from-start off --target-processes all --clock-control "$CLOCK" --cache-control all \
        --kernel-name-base demangled --kernel-name "regex:$1" --launch-count "$CAP" \
        --metrics "$METRICS" --csv -f -o "$OUT/$name" \
        "$PY" "$H200/profile_one.py" "$file" --problem "$PROBLEM" --shape "$shape" --mode eager --iters "$ITERS" \
        >"$2" 2>&1
  }
  run_ncu "$rx" "$LOG"
  rc=$?
  # the traced name is the demangled one Python prints; ncu's demangled base carries the template types as casts
  # ("(bool)0" for "false"): retry once with the template arguments stripped from the kernel names.
  if [[ -n "${loose:-}" && "$loose" != "$rx" ]] && grep -q "No kernels were profiled" "$LOG"; then
    echo "    no kernel matched the exact name; retrying with the template-stripped name"
    run_ncu "$loose" "$LOG"
    rc=$?
  fi
  if grep -q "ERR_NVGPUCTRPERM\|resource was unavailable" "$LOG"; then
    echo "cmp_ncu.sh: performance counters blocked (ERR_NVGPUCTRPERM): need root / --cap-add SYS_ADMIN"; exit 3
  fi
  if [[ -f "$OUT/$name.ncu-rep" ]] && ! grep -q "No kernels were profiled" "$LOG"; then
    "$NCU" -i "$OUT/$name.ncu-rep" --csv --page raw --print-units base >"$OUT/$name.csv" 2>>"$LOG"
    echo "    -> $OUT/$name.csv ($(($(wc -l <"$OUT/$name.csv") - 1)) rows)"
  else
    echo "    FAILED rc=$rc; tail of $LOG:"; tail -12 "$LOG"; rc_all=1
    rm -f "$OUT/$name.ncu-rep"
  fi
done <<< "$PLAN"

echo "cmp_ncu.sh: done ($n runs) -> $OUT"
echo "next: python3 h200/vjeux_cmp/cmp.py --problem $PROBLEM --ncu-parse"
exit $rc_all
