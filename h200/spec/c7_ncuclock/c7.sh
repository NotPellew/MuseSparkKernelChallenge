#!/usr/bin/env bash
# C7: ncu clock check + in-context graph profiling test. See README.md. One exclusive GPU job, ~6-10 min on the H200.
#   bash h200/spec/c7_ncuclock/c7.sh [CAND] [PROBLEM] [SHAPE]     env: OUT=... REPS=200 ITERS=3
# Never exits early on a failed ncu step: failures are the result (recorded in summary.txt).
# Rev 2 (T3, 2026-10-30, KernelLab 30p row 6 / 30r nits): the inner timeouts sum to 20 min (the queue line allows 25 m), the clock
# steps (node base / none) run right after the event-timing baseline, summary.txt is rewritten after EVERY step (a kill
# keeps what ran), and a trap kills the nvidia-smi logger on any exit. The worker's `timeout -s TERM -k 10` signals the
# whole process group. Queue it LAST in a window: a killed --clock-control base run may leave clocks locked.
set -uo pipefail
cd "$(dirname "$0")/../../.."
D=h200/spec/c7_ncuclock
C=${1:-problems/decode_layer/stack/cand_stack8d.py}
P=${2:-muse_decode_layer}
S=${3:-"batch 1, ctx 80000, layer sliding, page 1, dist soft"}
OUT=${OUT:-h200/results/c7_ncu_clock}
REPS=${REPS:-200}; ITERS=${ITERS:-3}
mkdir -p "$OUT"
LOGGER=""; CHILD=""
summ() { python3 $D/c7_sum.py "$OUT" --iters "$ITERS" > "$OUT/summary.txt" 2>&1; }
# Every step runs as `timeout ... CMD`, and GNU timeout makes its OWN process group (setpgid), so the worker's outer
# `timeout -s TERM -k 10` (which signals c7.sh's group) would not reach ncu / its python target. Steps therefore run in
# the background + `wait` (a trapped TERM interrupts `wait` at once), and cleanup kills the step's whole group.
cleanup() { if [[ -n "$CHILD" ]]; then kill -TERM -- "-$CHILD" 2>/dev/null; kill -TERM "$CHILD" 2>/dev/null; fi
            [[ -n "$LOGGER" ]] && kill "$LOGGER" 2>/dev/null; kill $(jobs -p) 2>/dev/null; }
trap cleanup EXIT
trap 'echo "C7 TERM/INT at $(date -u +%T): partial summary"; cleanup; summ
      nvidia-smi --query-gpu=clocks.sm,clocks.mem,clocks_event_reasons.active --format=csv >> "$OUT/stamp.txt" 2>&1; exit 143' TERM INT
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
  LOGGER=$!
  sleep 0.5
  "$@" & CHILD=$!
  wait $CHILD; local rc=$?
  CHILD=""
  sleep 0.5; kill $LOGGER 2>/dev/null; wait $LOGGER 2>/dev/null; LOGGER=""
  return $rc
}

echo "== 1 event timing of the graph (no profiler) $(date -u +%T)"
clocklog time timeout 180 "${DRV[@]}" --reps "$REPS" > "$OUT/time.log" 2>&1; echo "rc=$?"; grep -E "C7_TIME|C7_DRV|Traceback|\[o1\]|\[path\]" "$OUT/time.log" | cut -c1-200
summ

MET="gpu__time_duration.sum,sm__cycles_elapsed.avg.per_second,sm__cycles_elapsed.avg,sm__cycles_active.avg,gpc__cycles_elapsed.max,dram__bytes_read.sum,dram__bytes_write.sum"
ncu_run() {   # ncu_run <name> <timeout s> <clock-control> <graph-profiling> <launch-count> [extra ncu args]
  local n=$1 to=$2 cc=$3 gp=$4 lc=$5; shift 5
  echo "== ncu $n (clock-control $cc, graph-profiling $gp, timeout ${to}s) $(date -u +%T)"
  [[ -n "$NCU" ]] || { echo "ncu missing"; return 3; }
  clocklog "$n" timeout -k 10 "$to" $NCU --profile-from-start off --target-processes all --clock-control "$cc" --cache-control all \
      --graph-profiling "$gp" --kernel-name-base demangled --launch-count "$lc" --metrics "$MET" "$@" -f -o "$OUT/$n" \
      "${DRV[@]}" --iters "$ITERS" > "$OUT/$n.log" 2>&1
  local rc=$?
  grep -q "ERR_NVGPUCTRPERM\|resource was unavailable" "$OUT/$n.log" && echo "  COUNTERS BLOCKED"
  [[ -f "$OUT/$n.ncu-rep" ]] && timeout 60 $NCU -i "$OUT/$n.ncu-rep" --csv --page raw --print-units base > "$OUT/$n.csv" 2>>"$OUT/$n.log"
  echo "  rc=$rc report=$([[ -f $OUT/$n.ncu-rep ]] && echo yes || echo NO) $(grep -c 'LaunchFailed\|==ERROR==' "$OUT/$n.log") error lines"
  summ
}
# (a) the clock check first: node mode, every kernel node as its own result, base vs none
ncu_run node_base 240 base node 400
ncu_run node_none 240 none node 400
# (b) graph mode: whole graph as one workload result
ncu_run graph_none 150 none graph "$ITERS"
ncu_run graph_base 150 base graph "$ITERS"

echo "== nsys graph replays (kernel durations) $(date -u +%T)"
clocklog nsys timeout -k 10 180 bash h200/nsys.sh --cand "$C" --problem "$P" --shape "$S" --iters 10 --mode graph --out "$OUT" --name c7_nsys > "$OUT/nsys.run.log" 2>&1; echo "rc=$?"
summ

# (b2) graph mode through an NVTX range (only informative if the plain graph run failed, run anyway: cheap)
echo "== ncu graph_nvtx $(date -u +%T)"
if [[ -n "$NCU" ]]; then
  n=graph_nvtx
  clocklog $n timeout -k 10 60 $NCU --target-processes all --clock-control none --cache-control all --graph-profiling graph \
      --nvtx --nvtx-include "c7_replay_0/" --launch-count 1 --metrics "$MET" -f -o "$OUT/$n" \
      python3 $D/c7_drv.py "$C" --problem "$P" --shape "$S" --iters 2 --nvtx > "$OUT/$n.log" 2>&1
  echo "  rc done, report=$([[ -f $OUT/$n.ncu-rep ]] && echo yes || echo NO)"; [[ -f "$OUT/$n.ncu-rep" ]] && timeout 60 $NCU -i "$OUT/$n.ncu-rep" --csv --page raw --print-units base > "$OUT/$n.csv" 2>>"$OUT/$n.log"
fi
summ; echo "c7_sum rc=$?"
cat "$OUT/summary.txt"
nvidia-smi --query-gpu=clocks.sm,clocks.mem,clocks_event_reasons.active --format=csv | tee -a "$OUT/stamp.txt"   # clocks after: did a base run stick?
echo "C7 DONE $(date -u +%FT%TZ)"
