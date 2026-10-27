#!/usr/bin/env bash
# Run the six DEV_SESSION 2026-10-28 orchestrator items back to back, in priority order, each under its
# own timeout, and print every DECISION line at the end.
#
# usage (on the H200 box, from the repo root):
#   bash h200/remote_dev.sh run --timeout 5400 -- bash h200/dev1028/run_all_orch.sh
#   bash h200/dev1028/run_all_orch.sh o3b o3            # a subset, in the order given
#   bash h200/dev1028/run_all_orch.sh --list            # what would run
#   O3B_T=900 O1_T=600 bash h200/dev1028/run_all_orch.sh   # override one timeout (seconds)
#
# Timeouts are generous: an item that needs more than its budget is more likely stuck (prepare, a
# compile, or a profile loop) than slow, and the remaining items matter more than that one. A timeout
# is reported as "timeout" and does not stop the rest. Exit 0 only when every item exited 0.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
OUT="${OKC_DEV1028_OUT:-$REPO/h200/results/dev1028}"
mkdir -p "$OUT"
ALL=(o3b o3 o5b o2 o1 o6)
declare -A T=( [o3b]=1500 [o3]=1200 [o5b]=900 [o2]=1500 [o1]=900 [o6]=900 )
declare -A TITLE=(
  [o3b]="decode DRAM bytes + achieved BW per kernel (ncu)"
  [o3]="decode chain nsys timeline: gaps, idle, PDL overlap"
  [o5b]="bf16 pooler byte model: x from DRAM or L2 (ncu)"
  [o2]="MoE mkw buckets 256/512/1024/2048 sanitizer"
  [o1]="attention WV9 B33-64 static SYNC + merge_t sanitizer"
  [o6]="bf16 GEMM libraries (deep_gemm/flashinfer) vs cuBLASLt"
)
if [ "${1:-}" = "--list" ]; then
  for it in "${ALL[@]}"; do printf '%-4s %5ss  %s\n' "$it" "${T[$it]}" "${TITLE[$it]}"; done
  exit 0
fi
RUN=("${@:-}")
[ $# -eq 0 ] && RUN=("${ALL[@]}")
LOG="$OUT/run_all_$(date -u +%H%M%S).log"
echo "[run_all] $(date -u +%H:%M:%S) items: ${RUN[*]}  out=$OUT  log=$LOG"
T0=$(date +%s)
declare -A RC EL
for it in "${RUN[@]}"; do
  [ -f "$HERE/$it.sh" ] || { echo "[run_all] $it: no such item"; RC[$it]=127; continue; }
  TMO=""
  eval "TMO=\${${it^^}_T:-}"
  TMO="${TMO:-${T[$it]}}"
  echo ""
  echo "=============================================================="
  echo "[run_all] $it ($TITLE[$it]) -- timeout ${TMO}s -- $(date -u +%H:%M:%S)"
  echo "=============================================================="
  s=$(date +%s)
  timeout --signal=INT --kill-after=60 "$TMO" bash "$HERE/$it.sh"
  RC[$it]=$?
  EL[$it]=$(( $(date +%s) - s ))
  case ${RC[$it]} in
    0)   echo "[run_all] $it ok in ${EL[$it]}s" ;;
    124|130) echo "[run_all] $it TIMEOUT after ${EL[$it]}s" ;;
    3)   echo "[run_all] $it SKIPPED (profiling counters blocked) in ${EL[$it]}s" ;;
    *)   echo "[run_all] $it FAILED rc=${RC[$it]} in ${EL[$it]}s" ;;
  esac
  echo "--- $it DECISION ---"
  grep -h "^DECISION" "$OUT/$it/run.log" 2>/dev/null | tail -2 || echo "  (no decision line)"
done
TOT=$(( $(date +%s) - T0 ))
echo ""
echo "=============================================================="
echo "[run_all] summary ($(( TOT / 60 ))m$(( TOT % 60 ))s total)"
printf '  %-4s %8s %8s  %s\n' item secs rc title
for it in "${RUN[@]}"; do
  case ${RC[$it]:-?} in 0) st=ok ;; 124|130) st=TIMEOUT ;; 3) st=skipped ;; *) st="rc=${RC[$it]:-?}" ;; esac
  printf '  %-4s %8s %8s  %s\n' "$it" "${EL[$it]:--}" "$st" "${TITLE[$it]}"
done
echo "[run_all] decisions:"
grep -h "^DECISION" "$OUT"/*/run.log 2>/dev/null | sed 's/^/  /' | tail -12
echo "[run_all] logs in $OUT; fetch with: bash h200/remote_dev.sh fetch"
bad=0; for it in "${RUN[@]}"; do [ "${RC[$it]:-1}" = "0" ] || bad=1; done
echo "[run_all] $(date -u +%H:%M:%S) done, $([ $bad -eq 0 ] && echo 'all items ok' || echo 'some items did not finish cleanly')"
exit $bad
