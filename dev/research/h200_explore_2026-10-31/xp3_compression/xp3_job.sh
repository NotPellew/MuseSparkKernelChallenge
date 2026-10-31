#!/usr/bin/env bash
# XP3 box job: granted-compressible VMM availability probe, then (only if GRANTED) an exact-BF16 cold-stream on/off test. Sealed
# question: XP3_PREREG.md. Root runs it on the H200 VM inside okc_dev, repo root, after the clock lock + clock_gate readback.
#   bash dev/research/h200_explore_2026-10-31/xp3_compression/xp3_job.sh     -> h200/results/xp3_comp_<UTC>/
# Outcomes (last line): `XP3 STOP <reason>` exit 0 (informative: unsupported / not granted / alloc refused; nothing was tested, NOT invalid),
# `XP3 VERDICT <NAME> ...` exit 0, `XP3 INVALID ...` / `XP3 VERDICT INVALID` exit 3. No reroll. No okc, no network, no candidate.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
X=dev/research/h200_explore_2026-10-31/xp3_compression
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
OUT=${OUT:-h200/results/xp3_comp_$STAMP}
PY=${PY:-python3}
mkdir -p "$OUT"
[[ -z "$(ls -A "$OUT")" ]] || { echo "XP3 REFUSE: $OUT is not empty"; exit 3; }
(cd $X && md5sum -c --quiet MD5SUMS) || { echo "XP3 INVALID md5 mismatch vs $X/MD5SUMS"; exit 3; }
cp $X/MD5SUMS "$OUT/MD5SUMS.pinned"; md5sum $X/MD5SUMS | tee "$OUT/md5sums_md5.txt"
echo "XP3 start $(date -u +%FT%TZ) out=$OUT" | tee "$OUT/stamp.txt"
nvidia-smi -q > "$OUT/hw_receipt_nvidia_smi_q.txt" 2>&1
nvidia-smi --query-gpu=name,uuid,driver_version,pstate,clocks.sm,clocks.mem,clocks.max.sm,clocks.max.mem,power.limit,persistence_mode,clocks_event_reasons.active --format=csv | tee "$OUT/hw_receipt.csv"
LOGGER=""; CHILD=""
cleanup() { [[ -n "$CHILD" ]] && kill -TERM "$CHILD" 2>/dev/null; [[ -n "$LOGGER" ]] && kill "$LOGGER" 2>/dev/null; }
trap cleanup EXIT
smi_start() { nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,clocks_event_reasons.active,power.draw,utilization.gpu --format=csv,noheader -lms 100 > "$1" 2>&1 & LOGGER=$!; }
smi_stop()  { sleep 0.5; [[ -n "$LOGGER" ]] && kill "$LOGGER" 2>/dev/null; wait "$LOGGER" 2>/dev/null; LOGGER=""; }
step() { local n=$1 to=$2; shift 2; echo "== $n (timeout ${to}s) $(date -u +%T)"; timeout -k 10 "$to" "$@" > "$OUT/$n.log" 2>&1 & CHILD=$!; wait $CHILD; local rc=$?; CHILD=""
         echo "   rc=$rc"; tail -2 "$OUT/$n.log" | cut -c1-240 | sed 's/^/   | /'; return $rc; }
step build 360 $PY $X/xp3_build.py "$OUT" || { echo "XP3 INVALID build failed"; exit 3; }
S1=$OUT/xp1.so; S3=$OUT/xp3_vmm.so
step probe 120 $PY $X/xp3_run.py --mode probe --so1 "$S1" --so3 "$S3" --out "$OUT"; RP=$?
if [[ $RP == 10 ]]; then
  R=$(grep -h "XP3 PROBE" "$OUT/probe.log" | tail -1)
  echo "XP3 ${R#XP3 PROBE } -- informative stop, no compressor was tested (see $OUT/probe.json)" | tee "$OUT/verdict_line.txt"; exit 0
fi
[[ $RP == 0 ]] || { echo "XP3 INVALID probe failed rc=$RP (infrastructure, see $OUT/probe.log)"; exit 3; }
smi_start "$OUT/smi_warm.csv"
step warm 420 $PY $X/xp3_run.py --mode warm --so1 "$S1" --so3 "$S3" --out "$OUT"; RW=$?
smi_stop
[[ $RW == 0 ]] || { echo "XP3 INVALID warm-up/gates failed rc=$RW (see $OUT/warm.log)"; exit 3; }
for B in 1 2; do
  smi_start "$OUT/smi_B$B.csv"
  step measure_B$B 420 $PY $X/xp3_run.py --mode measure --so1 "$S1" --so3 "$S3" --out "$OUT" --block $B --reps 100; R=$?
  smi_stop
  [[ $R == 0 ]] || { echo "XP3 INVALID block $B failed rc=$R"; exit 3; }
  $PY dev/research/timing_table/tools/p4_validity.py "$OUT/smi_B$B.csv" --json "$OUT/p4_B$B.json" | tee "$OUT/p4_B$B.txt"
done
NSYS=${NSYS:-nsys}; NS=0
if command -v "$NSYS" >/dev/null 2>&1; then
  step nsys_profile 300 "$NSYS" profile -t cuda --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop \
      --force-overwrite true -o "$OUT/nsys_xp3" $PY $X/xp3_run.py --mode nsys --so1 "$S1" --so3 "$S3" --out "$OUT" && \
  step nsys_stats 120 "$NSYS" stats --report cuda_gpu_trace --format csv --force-export true -o "$OUT/nsys" "$OUT/nsys_xp3.nsys-rep" && \
  step nsys_report 60 $PY $X/xp3_nsys_report.py "$OUT"; NS=$?
else
  echo "XP3 NSYS_MISSING: per-kernel pass NOT done (standing rule not met)" | tee "$OUT/nsys_missing.txt"; NS=9
fi
$PY $X/xp3_analyze.py "$OUT" | tee "$OUT/verdict_line.txt"; RA=${PIPESTATUS[0]}
echo "XP3 nsys_status=$NS (0 = done and sequence-checked)" | tee -a "$OUT/verdict_line.txt"
echo "XP3 DONE $(date -u +%FT%TZ)"
exit $RA
