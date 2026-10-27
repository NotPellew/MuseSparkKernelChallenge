#!/usr/bin/env bash
# Nsight Systems timeline of a few CUDA-graph replays (cold L2 flush visible between them) for one candidate x shape.
#
# usage: bash h200/nsys.sh --cand FILE [--problem bf16] (--index N | --shape '...') [--iters 3] [--mode graph|eager]
#                          [--out DIR] [--name NAME]
# --cuda-graph-trace=node shows every kernel node of the graph (gaps between nodes = launch latency / PDL overlap).
# Outputs: NAME.nsys-rep, NAME_cuda_gpu_trace.csv, NAME_cuda_gpu_kern_sum.csv. Exit 3 if nsys is missing.
set -uo pipefail
H200="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PY:-python3}"
CAND="" PROBLEM="" INDEX="" SHAPE="" ITERS=3 MODE="graph" OUT="" NAME=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --cand) CAND="$2"; shift 2 ;;
    --problem) PROBLEM="$2"; shift 2 ;;
    --index) INDEX="$2"; shift 2 ;;
    --shape) SHAPE="$2"; shift 2 ;;
    --iters) ITERS="$2"; shift 2 ;;
    --mode) MODE="$2"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    --name) NAME="$2"; shift 2 ;;
    -h|--help) sed -n '2,8p' "$0"; exit 0 ;;
    *) echo "nsys.sh: unknown arg $1" >&2; exit 1 ;;
  esac
done
[[ -n "$CAND" ]] || { echo "nsys.sh: --cand required" >&2; exit 1; }
OUT="${OUT:-$H200/results/nsys_adhoc}"
NAME="${NAME:-$(basename "$CAND" .py)_${INDEX:-x}}"
mkdir -p "$OUT"
NSYS=""
[[ -n "${OKC_NSYS:-}" && -x "${OKC_NSYS}" ]] && NSYS="$OKC_NSYS"   # host install mounted into the container (go.sh)
[[ -z "$NSYS" ]] && NSYS="$(command -v nsys || true)"
if [[ -z "$NSYS" ]]; then
  for c in /usr/local/cuda/bin/nsys /usr/local/cuda-*/bin/nsys /opt/nvidia/nsight-systems/*/bin/nsys; do
    [[ -x "$c" ]] && { NSYS="$c"; break; }
  done
fi
[[ -n "$NSYS" ]] || { echo "nsys.sh: nsys not found"; exit 3; }
DRV=("$H200/profile_one.py" "$CAND" --mode "$MODE" --iters "$ITERS" --single-range)
[[ -n "$PROBLEM" ]] && DRV+=(--problem "$PROBLEM")
[[ -n "$INDEX" ]] && DRV+=(--index "$INDEX")
[[ -n "$SHAPE" ]] && DRV+=(--shape "$SHAPE")
"$NSYS" profile -t cuda,nvtx --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop \
    --force-overwrite true -o "$OUT/$NAME" "$PY" "${DRV[@]}" >"$OUT/$NAME.nsys.log" 2>&1
rc=$?
REP="$OUT/$NAME.nsys-rep"
if [[ ! -f "$REP" ]]; then echo "nsys.sh: no report (rc=$rc)"; tail -15 "$OUT/$NAME.nsys.log"; exit 1; fi
"$NSYS" stats --report cuda_gpu_trace,cuda_gpu_kern_sum --format csv --force-export true -o "$OUT/$NAME" "$REP" \
    >>"$OUT/$NAME.nsys.log" 2>&1 || true
echo "nsys.sh: $REP"
for f in "$OUT/${NAME}"_cuda_gpu_kern_sum*.csv; do
  [[ -f "$f" ]] && { echo "--- kernel summary ($f)"; head -12 "$f" | cut -c1-200; }
done
"$PY" "$H200/ncu_summary.py" --nsys-trace "$OUT/${NAME}_cuda_gpu_trace.csv" 2>/dev/null || true
exit 0
