#!/usr/bin/env bash
# compute-sanitizer (memcheck / synccheck / racecheck) on ONE eager kernel_fn call of one shape, on the REAL sm_90a
# path (the local 5070 Ti only runs the mma.sync emulation builds of the wgmma / TMA kernels; lesson 3 asks for
# sanitizer runs on every new kernel). Driver: h200/profile_one.py --mode eager --warmup 0 --iters 1 (import +
# prepare + one call; prepare's own self-tests / gates run under the tool too, filtered by --kns).
#
#   bash h200/experiments/r9tools/sanitize_one.sh --cand FILE --problem attention (--index N | --shape 'batch 2, ...')
#        --kns wv9 [--tools memcheck,synccheck,racecheck] [--out DIR] [--name NAME] [--timeout 600]
#
# --kns: substring of the MANGLED kernel name (compute-sanitizer --kernel-name kns=...); only those kernels are
#        instrumented (torch / Triton kernels run uninstrumented).
# memcheck runs with PYTORCH_NO_CUDA_MEMORY_CACHING=1 (every tensor its own cudaMalloc, so out-of-bounds accesses
# inside torch's pooled blocks are caught).
# Prints `METRIC san_<name>_<tool>=<errors>` per tool, `METRIC san_<name>_racecheck_other=<hazards outside the
# memcpy_async class>` and `METRIC san_<name>_verdict=CLEAN|ERRORS|INCONCLUSIVE` (<name> = --name, default san) (ERRORS = memcheck / synccheck errors; INCONCLUSIVE = a tool did
# not finish, or racecheck hazards of another class than 'invalid memcpy_async synchronization').
# Caveat (attention NOTES, round 9): racecheck does not follow cp.async.mbarrier.arrive completion across threads,
# so racecheck hazards on a cp.async + mbarrier ring can be false positives; memcheck and synccheck must be 0.
# Exit: 0 ran (read the verdict), 3 compute-sanitizer missing (run_all records "skipped"), 1 usage / driver error.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
H200="$(cd "$HERE/../.." && pwd)"
PY="${PY:-python3}"
[[ -n "${OKC_PY:-}" ]] && PY="$OKC_PY"
CAND="" PROB="" INDEX="" SHAPE="" KNS="" TOOLS="memcheck,synccheck,racecheck" OUT="" NAME="san" TMO=600
while [[ $# -gt 0 ]]; do
  case "$1" in
    --cand) CAND="$2"; shift 2 ;;
    --problem) PROB="$2"; shift 2 ;;
    --index) INDEX="$2"; shift 2 ;;
    --shape) SHAPE="$2"; shift 2 ;;
    --kns) KNS="$2"; shift 2 ;;
    --tools) TOOLS="$2"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    --name) NAME="$2"; shift 2 ;;
    --timeout) TMO="$2"; shift 2 ;;
    --py) PY="$2"; shift 2 ;;
    *) echo "sanitize_one.sh: unknown arg $1"; exit 1 ;;
  esac
done
[[ -n "$CAND" && -n "$KNS" && ( -n "$INDEX" || -n "$SHAPE" ) ]] || { echo "usage: see the header"; exit 1; }
CS="$(command -v compute-sanitizer 2>/dev/null)"
for c in "${CUDA_HOME:-/nonexistent}/bin/compute-sanitizer" /usr/local/cuda/bin/compute-sanitizer \
         /usr/local/cuda-*/bin/compute-sanitizer; do
  [[ -z "$CS" && -x "$c" ]] && CS="$c"
done
if [[ -z "$CS" ]]; then echo "compute-sanitizer not found (PATH, \$CUDA_HOME/bin, /usr/local/cuda*/bin)"; exit 3; fi
OUT="${OUT:-$H200/results/san_adhoc}"
mkdir -p "$OUT"
DRV=("$PY" -u "$H200/profile_one.py" "$CAND" --mode eager --warmup 0 --iters 1 --no-flush)
[[ -n "$PROB" ]] && DRV+=(--problem "$PROB")
if [[ -n "$INDEX" ]]; then DRV+=(--index "$INDEX"); else DRV+=(--shape "$SHAPE"); fi
echo "[san] $($CS --version 2>/dev/null | tail -1)  cand=$(basename "$CAND")  shape=${INDEX:+index $INDEX}${SHAPE}  kns=$KNS"
bad=0 incon=0
IFS=',' read -r -a TL <<< "$TOOLS"
for t in "${TL[@]}"; do
  log="$OUT/${NAME}_${t}.log"
  extra=()
  envs=()
  case "$t" in
    memcheck) envs=(PYTORCH_NO_CUDA_MEMORY_CACHING=1) ;;
    racecheck) extra=(--racecheck-report hazard) ;;
    synccheck) ;;
    *) echo "[san] unknown tool $t"; continue ;;
  esac
  t0=$(date +%s)
  if [[ "$t" == racecheck ]]; then
    # every hazard is printed (so the memcpy_async class can be separated), but only the summary, the driver lines
    # and hazards OUTSIDE that class (+ 4 lines of context) reach the log: the full output is ~80 MB per small shape
    env "${envs[@]}" timeout "$TMO" "$CS" --tool "$t" --kernel-name "kns=$KNS" --print-limit 0 "${extra[@]}" \
        "${DRV[@]}" 2>&1 | awk '
          /invalid memcpy_async synchronization/ { mc++; ctx = 0; next }
          /Potential .* hazard detected/ { print; ctx = 4; next }
          ctx > 0 { print; ctx--; next }
          /^========= / && !/SUMMARY/ { next }
          { print }
          END { print "[san] memcpy_async-class hazards (not printed): " mc + 0 }' > "$log"
    rc=${PIPESTATUS[0]}
  else
    env "${envs[@]}" timeout "$TMO" "$CS" --tool "$t" --kernel-name "kns=$KNS" --print-limit 40 "${extra[@]}" \
        "${DRV[@]}" > "$log" 2>&1
    rc=$?
  fi
  dt=$(( $(date +%s) - t0 ))
  summ="$(grep -E "ERROR SUMMARY|RACECHECK SUMMARY" "$log" | tail -1)"
  if [[ "$summ" == *RACECHECK* ]]; then
    n="$(echo "$summ" | grep -oE '\([0-9]+ error' | grep -oE '[0-9]+')"
  else
    n="$(echo "$summ" | grep -oE '[0-9]+ error' | head -1 | grep -oE '^[0-9]+')"
  fi
  drv_ok=1
  grep -q "\[profile_one\] iter 0" "$log" || drv_ok=0
  if [[ -z "$n" || $drv_ok == 0 ]]; then
    echo "[san] $t: INCONCLUSIVE (rc $rc, ${dt}s; driver finished: $drv_ok; summary: '${summ:-none}') -> $log"
    tail -5 "$log" | sed 's/^/[san]    /'
    incon=1
    echo "METRIC san_${NAME}_${t}=nan"
    continue
  fi
  echo "[san] $t: $summ (${dt}s) -> $log"
  echo "METRIC san_${NAME}_${t}=$n"
  if [[ "$t" == racecheck ]]; then
    # hazards of another class than cp.async completion tracking (the known false-positive class on mbarrier rings)
    other="$(grep -E "Potential .* hazard detected" "$log" | grep -vc "invalid memcpy_async synchronization")"
    echo "METRIC san_${NAME}_racecheck_other=$other"
    echo "[san] racecheck: $other hazard(s) outside the 'invalid memcpy_async synchronization' class"
    if [[ "$other" != 0 ]]; then
      grep -E "Potential .* hazard detected" "$log" | grep -v "invalid memcpy_async synchronization" | head -6 \
        | sed 's/^/[san]    /'
      grep -A3 -E "Potential .* hazard detected" "$log" | grep -E "at 0x|\.cu" | head -6 | sed 's/^/[san]    /'
      incon=1
    fi
    continue
  fi
  if [[ "$n" != 0 ]]; then
    grep -E "^========= (Invalid|Error|Race|Barrier|.*hazard)|at 0x|in .*\.cu" "$log" | head -12 | sed 's/^/[san]    /'
    bad=1
  fi
done
if [[ $bad == 1 ]]; then v=ERRORS; elif [[ $incon == 1 ]]; then v=INCONCLUSIVE; else v=CLEAN; fi
echo "METRIC san_${NAME}_verdict=$v"
exit 0
