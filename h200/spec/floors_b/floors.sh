#!/usr/bin/env bash
# Window B: measured floors for the timing table (build_table gap B3, dev/research/timing_table/WINDOWB_GAPS.md; T3 2026-10-31).
#   bash h200/spec/floors_b/floors.sh          -> h200/results/floors_b/    (~6-8 min; line budget 15m; inner timeouts sum 13 min)
# Three existing / tiny probes, re-run in THIS window so the floors come from the same GPU specimen and clock state:
#   bw          problems/decode_layer/rebase/lab/bw_probe.py (job 0245's probe): cold-L2 single-kernel read curve vs size
#                -> tt-stream-v1 (build_table's measured-achievable byte floor; replaces the job-0245 placeholder)
#   graphfloor  h200/spec/k-graphfloor/micro_graph_floor.py (job 0204's probe): CUDA-graph per-node launch floor, plain / PDL
#                -> tt-noop-v1 (the ONLY allowed source of a latency floor)
#   gemm        gemm_rate.py: cuBLAS BF16 GEMM rate at prefill-like sizes (FLOP-side achievable; no build_table reader yet)
# Conversion at the desk: python3 dev/research/timing_table/tools/floors_to_tt.py --dir h200/results/floors_b
# Measurement only, no okc. Every step runs even when an earlier one fails (rc recorded); exit 1 if any failed.
set -uo pipefail
cd "$(dirname "$0")/../../.."
D=h200/spec/floors_b
O=${OUT:-h200/results/floors_b}
PY=${PY:-python3}
mkdir -p "$O"
(cd $D && md5sum -c --quiet MD5SUMS) || { echo "FLOORS MD5 MISMATCH vs $D/MD5SUMS"; exit 1; }
echo "FLOORS start $(date -u +%FT%TZ)" | tee "$O/stamp.txt"
md5sum problems/decode_layer/rebase/lab/bw_probe.py h200/spec/k-graphfloor/micro_graph_floor.py | tee -a "$O/stamp.txt"
nvidia-smi --query-gpu=name,clocks.sm,clocks.mem,power.limit,clocks_event_reasons.active --format=csv,noheader | tee -a "$O/stamp.txt"
LOGGER=""; CHILD=""; FAIL=0
cleanup() { [[ -n "$CHILD" ]] && { kill -TERM -- "-$CHILD" 2>/dev/null; kill -TERM "$CHILD" 2>/dev/null; }
            [[ -n "$LOGGER" ]] && kill "$LOGGER" 2>/dev/null; }
trap cleanup EXIT
trap 'echo "FLOORS TERM/INT at $(date -u +%T)"; cleanup; exit 143' TERM INT
step() {   # step <name> <timeout-s> <cmd...>: background + wait (GNU timeout makes its own process group; c7.sh rev 2)
  local n=$1 to=$2; shift 2
  echo "== $n (timeout ${to}s) $(date -u +%T)"
  timeout -k 10 "$to" "$@" > "$O/$n.log" 2>&1 & CHILD=$!
  wait $CHILD; local rc=$?; CHILD=""
  echo "   rc=$rc"; [[ $rc == 0 ]] || { FAIL=1; tail -3 "$O/$n.log" | cut -c1-200 | sed 's/^/   | /'; }
  return $rc
}
nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,clocks_event_reasons.active,power.draw,utilization.gpu --format=csv,noheader -lms 100 > "$O/smi.csv" 2>&1 &
LOGGER=$!
step bw 300 $PY problems/decode_layer/rebase/lab/bw_probe.py \
  && cp problems/decode_layer/rebase/lab/results/fusion/bw_probe.json "$O/bw_probe.json"
step graphfloor 300 $PY h200/spec/k-graphfloor/micro_graph_floor.py --budget-s 240 --out "$O/graphfloor"   # own budget < the step timeout, so graph_floor.json is always written (KernelLab 31d)
step gemm 180 $PY $D/gemm_rate.py --out "$O/gemm_rate.json"
echo "FLOORS DONE $(date -u +%FT%TZ) fail=$FAIL"
exit $FAIL
