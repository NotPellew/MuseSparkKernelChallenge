#!/usr/bin/env bash
# C7: ncu clock check + in-context graph profiling test. See README.md. One exclusive GPU job, ~6-10 min on the H200.
#   bash h200/spec/c7_ncuclock/c7.sh [CAND] [PROBLEM] [SHAPE]     env: OUT=... REPS=200 ITERS=3
# Never exits early on a failed ncu step: failures are the result (recorded in summary.txt).
set -uo pipefail
cd "$(dirname "$0")/../../.."
D=h200/spec/c7_ncuclock
C=${1:-problems/decode_layer/stack/cand_stack8d.py}
P=${2:-muse_decode_layer}
S=${3:-"batch 1, ctx 80000, layer sliding, page 1, dist soft"}
OUT=${OUT:-h200/results/c7_ncu_clock}
REPS=${REPS:-200}; ITERS=${ITERS:-3}
mkdir -p "$OUT"
echo "C7 start $(date -u +%FT%TZ)" | tee "$OUT/stamp.txt"
echo "cand $(md5sum $C)" | tee -a "$OUT/stamp.txt"
echo "shape: $S" | tee -a "$OUT/stamp.txt"
nvidia-smi --query-gpu=name,clocks.sm,clocks.max.sm,clocks.mem,clocks_event_reasons.active --format=csv | tee -a "$OUT/stamp.txt"
NCU=""
if [[ -n "${OKC_NCU:-}" && -x "${OKC_NCU}" ]]; then NCU=$OKC_NCU
elif command -v ncu >/dev/null 2>&1; then NCU=$(command -v ncu)
else for c in /usr/local/cuda/bin/ncu /usr/local/cuda-*/bin/ncu /opt/nvidia/nsight-compute/*/ncu; do [[ -x "$c" ]] && { NCU=$c; break; }; done; fi
echo "ncu ${NCU:-MISSING} ($([[ -n $NCU ]] && $NCU --version 2>/dev/null | tail -1))" | tee -a "$OUT/stamp.txt"
DRV=(python3 $D/c7_drv.py "$C" --problem "$P" --shape "$S")

clocklog() {   # clocklog <name> <cmd...>: run cmd with nvidia-smi 100 ms clock log alongside
  local n=$1; shift
  nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,clocks_event_reasons.active,utilization.gpu --format=csv,noheader -lms 100 > "$OUT/clk_$n.csv" 2>&1 &
  local pid=$!
  sleep 0.5
  "$@"; local rc=$?
  sleep 0.5; kill $pid 2>/dev/null; wait $pid 2>/dev/null
  return $rc
}

echo "== 1 event timing of the graph (no profiler) $(date -u +%T)"
clocklog time timeout 600 "${DRV[@]}" --reps "$REPS" > "$OUT/time.log" 2>&1; echo "rc=$?"; grep -E "C7_TIME|C7_DRV|Traceback|\[o1\]|\[path\]" "$OUT/time.log" | cut -c1-200

echo "== 2 nsys graph replays (kernel durations) $(date -u +%T)"
clocklog nsys timeout 600 bash h200/nsys.sh --cand "$C" --problem "$P" --shape "$S" --iters 10 --mode graph --out "$OUT" --name c7_nsys > "$OUT/nsys.run.log" 2>&1; echo "rc=$?"

MET="gpu__time_duration.sum,sm__cycles_elapsed.avg.per_second,sm__cycles_elapsed.avg,sm__cycles_active.avg,gpc__cycles_elapsed.max,dram__bytes_read.sum,dram__bytes_write.sum"
ncu_run() {   # ncu_run <name> <clock-control> <graph-profiling> <launch-count> [extra ncu args]
  local n=$1 cc=$2 gp=$3 lc=$4; shift 4
  echo "== ncu $n (clock-control $cc, graph-profiling $gp) $(date -u +%T)"
  [[ -n "$NCU" ]] || { echo "ncu missing"; return 3; }
  clocklog "$n" timeout 900 $NCU --profile-from-start off --target-processes all --clock-control "$cc" --cache-control all \
      --graph-profiling "$gp" --kernel-name-base demangled --launch-count "$lc" --metrics "$MET" "$@" -f -o "$OUT/$n" \
      "${DRV[@]}" --iters "$ITERS" > "$OUT/$n.log" 2>&1
  local rc=$?
  grep -q "ERR_NVGPUCTRPERM\|resource was unavailable" "$OUT/$n.log" && echo "  COUNTERS BLOCKED"
  [[ -f "$OUT/$n.ncu-rep" ]] && $NCU -i "$OUT/$n.ncu-rep" --csv --page raw --print-units base > "$OUT/$n.csv" 2>>"$OUT/$n.log"
  echo "  rc=$rc report=$([[ -f $OUT/$n.ncu-rep ]] && echo yes || echo NO) $(grep -c 'LaunchFailed\|==ERROR==' "$OUT/$n.log") error lines"
}
# (a) node mode: every kernel node as its own result, base vs none
ncu_run node_base base node 400
ncu_run node_none none node 400
# (b) graph mode: whole graph as one workload result
ncu_run graph_none none graph "$ITERS"
ncu_run graph_base base graph "$ITERS"
# (b2) graph mode through an NVTX range (only informative if the plain graph run failed, run anyway: cheap)
echo "== ncu graph_nvtx $(date -u +%T)"
if [[ -n "$NCU" ]]; then
  n=graph_nvtx
  clocklog $n timeout 900 $NCU --target-processes all --clock-control none --cache-control all --graph-profiling graph \
      --nvtx --nvtx-include "c7_replay_0/" --launch-count 1 --metrics "$MET" -f -o "$OUT/$n" \
      python3 $D/c7_drv.py "$C" --problem "$P" --shape "$S" --iters 2 --nvtx > "$OUT/$n.log" 2>&1
  echo "  rc done, report=$([[ -f $OUT/$n.ncu-rep ]] && echo yes || echo NO)"; [[ -f "$OUT/$n.ncu-rep" ]] && $NCU -i "$OUT/$n.ncu-rep" --csv --page raw --print-units base > "$OUT/$n.csv" 2>>"$OUT/$n.log"
fi
python3 $D/c7_sum.py "$OUT" --iters "$ITERS" > "$OUT/summary.txt" 2>&1; echo "c7_sum rc=$?"
cat "$OUT/summary.txt"
echo "C7 DONE $(date -u +%FT%TZ)"
