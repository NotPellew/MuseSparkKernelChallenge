#!/usr/bin/env bash
# XP2 box job: does ONE shared max/rescale across TWO key tiles save consumer work? (sealed question: XP2_PREREG.md). Root runs it on the
# H200 VM, inside okc_dev, repo root. Measurement only: no okc, no candidate, no network.
#   OUT=h200/results/xp2_softmax_pair_<id> bash dev/research/h200_explore_2026-10-31/xp2_softmax_pair/xp2_job.sh
# Steps: md5 pins -> hw receipt -> build (timed MINB=2 + static MINB=1) -> WARM process (gates + numerics + short timing; throwaway, RUN_TEMPLATE 4)
# -> static report of the natural-register build -> B1 -> B2 (fresh processes, arm order rotated differently, each with its own 100 ms nvidia-smi
# log) -> nsys pass (separate process, apart from timing) -> analysis. Last line `XP2 VERDICT <NAME> ...`; exit 0 verdict, 3 INVALID / gate failure.
# Root sets/reads back the clock lock BEFORE (clock_gate.sh, supported pair); P4 validity of each timing block decides whether its numbers count.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
X=dev/research/h200_explore_2026-10-31/xp2_softmax_pair
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
OUT=${OUT:-h200/results/xp2_softmax_pair_$STAMP}
PY=${PY:-python3}
mkdir -p "$OUT"
[[ -z "$(ls -A "$OUT")" ]] || { echo "XP2 REFUSE: $OUT is not empty"; exit 3; }
(cd $X && md5sum -c --quiet MD5SUMS) || { echo "XP2 INVALID md5 mismatch vs $X/MD5SUMS"; exit 3; }
cp $X/MD5SUMS "$OUT/MD5SUMS.pinned"; md5sum $X/MD5SUMS | tee "$OUT/md5sums_md5.txt"
echo "XP2 start $(date -u +%FT%TZ) out=$OUT" | tee "$OUT/stamp.txt"
nvidia-smi -q > "$OUT/hw_receipt_nvidia_smi_q.txt" 2>&1
nvidia-smi --query-gpu=name,uuid,driver_version,pstate,clocks.sm,clocks.mem,clocks.max.sm,clocks.max.mem,power.limit,persistence_mode,clocks_event_reasons.active --format=csv | tee "$OUT/hw_receipt.csv"
LOGGER=""; CHILD=""
cleanup() { [[ -n "$CHILD" ]] && kill -TERM "$CHILD" 2>/dev/null; [[ -n "$LOGGER" ]] && kill "$LOGGER" 2>/dev/null; }
trap cleanup EXIT
smi_start() { nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,clocks_event_reasons.active,power.draw,utilization.gpu --format=csv,noheader -lms 100 > "$1" 2>&1 & LOGGER=$!; }
smi_stop()  { sleep 0.5; [[ -n "$LOGGER" ]] && kill "$LOGGER" 2>/dev/null; wait "$LOGGER" 2>/dev/null; LOGGER=""; }
step() { local n=$1 to=$2; shift 2; echo "== $n (timeout ${to}s) $(date -u +%T)"; timeout -k 10 "$to" "$@" > "$OUT/$n.log" 2>&1 & CHILD=$!; wait $CHILD; local rc=$?; CHILD=""
         echo "   rc=$rc"; tail -2 "$OUT/$n.log" | cut -c1-220 | sed 's/^/   | /'; return $rc; }
step build2 300 $PY $X/xp2_build.py "$OUT" 2 || { echo "XP2 INVALID build (MINB=2) failed"; exit 3; }
step build1 300 $PY $X/xp2_build.py "$OUT" 1 || { echo "XP2 INVALID build (MINB=1) failed"; exit 3; }
SO=$OUT/xp2_minb2.so; SO1=$OUT/xp2_minb1.so
smi_start "$OUT/smi_warm.csv"
step warm 480 $PY $X/xp2_run.py --mode warm --so "$SO" --out "$OUT"; RW=$?
smi_stop
[[ $RW == 0 ]] || { echo "XP2 INVALID warm-up/gates failed rc=$RW (see $OUT/warm.log)"; exit 3; }
step static_minb1 120 $PY $X/xp2_run.py --mode static --so "$SO1" --out "$OUT" --tag minb1 || { echo "XP2 INVALID static (MINB=1) gates failed"; exit 3; }
for B in 1 2; do
  smi_start "$OUT/smi_B$B.csv"
  step measure_B$B 480 $PY $X/xp2_run.py --mode measure --so "$SO" --out "$OUT" --block $B --reps 200; R=$?
  smi_stop
  [[ $R == 0 ]] || { echo "XP2 INVALID block $B failed rc=$R"; exit 3; }
  $PY dev/research/timing_table/tools/p4_validity.py "$OUT/smi_B$B.csv" --json "$OUT/p4_B$B.json" | tee "$OUT/p4_B$B.txt"
done
NSYS=${NSYS:-nsys}; NS=0
if command -v "$NSYS" >/dev/null 2>&1; then
  step nsys_profile 300 "$NSYS" profile -t cuda --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop \
      --force-overwrite true -o "$OUT/nsys_xp2" $PY $X/xp2_run.py --mode nsys --so "$SO" --out "$OUT" && \
  step nsys_stats 120 "$NSYS" stats --report cuda_gpu_trace --format csv --force-export true -o "$OUT/nsys" "$OUT/nsys_xp2.nsys-rep" && \
  step nsys_report 60 $PY $X/xp2_nsys_report.py "$OUT"; NS=$?
else
  echo "XP2 NSYS_MISSING: nsys not found; per-kernel pass NOT done (standing rule not met)" | tee "$OUT/nsys_missing.txt"; NS=9
fi
$PY $X/xp2_analyze.py "$OUT" | tee "$OUT/verdict_line.txt"; RA=${PIPESTATUS[0]}
echo "XP2 nsys_status=$NS (0 = per-kernel pass done and sequence-checked)" | tee -a "$OUT/verdict_line.txt"
echo "XP2 DONE $(date -u +%FT%TZ)"
exit $RA
