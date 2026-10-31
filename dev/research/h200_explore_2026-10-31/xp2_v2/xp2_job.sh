#!/usr/bin/env bash
# XP2 v2 full box job: does ONE shared max/rescale across TWO key tiles save consumer work? (sealed question: XP2_V2_PREREG.md). Root runs it on the H200 VM
# inside okc_dev, repo root. Measurement only: no okc, no candidate, no network.
#   XP2_MANIFEST_MD5=<md5 of MD5SUMS as reviewed> OUT=h200/results/xp2_v2_<id> bash dev/research/h200_explore_2026-10-31/xp2_v2/xp2_job.sh
# Steps: pins -> hw receipt -> build MINB=2 (timed) + MINB=1 (static) -> WARM process (gates + numerics + graph route; throwaway) -> static report -> B1 -> B2 (fresh
# processes, own 100 ms nvidia-smi log, windowed P4 after each, fail-stop) -> MANDATORY nsys pass (all 16 arms, strict trace) -> analysis.
# ONE shared deadline (XP2_TOTAL_CAP s, default 1500): every stage gets min(its cap, time left - ANALYSIS_RESERVE); a stage that cannot get MIN_STAGE s is INVALID(budget).
# Any failed/missing stage (profiler included) => nothing is analysed, JOB_STATUS says INVALID/INCOMPLETE, exit 3. Children run in their own process groups and are
# TERM-then-KILLed (and the logger stopped) on any exit path. Last line `XP2 VERDICT <NAME> ...`; exit 0 verdict, 3 INVALID / gate failure.
set -uo pipefail
set -m
cd "$(dirname "$0")/../../../.."
X=${XP2_DIR:-dev/research/h200_explore_2026-10-31/xp2_v2}
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
OUT=${OUT:-h200/results/xp2_v2_$STAMP}
PY=${PY:-python3}
NSYS=${NSYS:-nsys}
TOTAL_CAP=${XP2_TOTAL_CAP:-1500}
ANALYSIS_RESERVE=${XP2_ANALYSIS_RESERVE:-60}   # budget hooks (tests shrink them); the effective values are printed in stamp.txt
MIN_STAGE=${XP2_MIN_STAGE:-20}
EXPECT_SM=1830; EXPECT_MEM=3201          # the supported pair root locks and reads back; the analyzer pins the same numbers
START=$(date +%s); DEADLINE=$((START + TOTAL_CAP))
LOGGER=""; CHILD=""; FINISHED=""
status() { echo "$*" > "$OUT/JOB_STATUS" 2>/dev/null; }
reap() {   # TERM the child's process group, wait up to 12 s, then KILL; stop the logger
  if [[ -n "$CHILD" ]]; then
    kill -TERM -- "-$CHILD" 2>/dev/null; for _ in $(seq 1 24); do kill -0 "$CHILD" 2>/dev/null || break; sleep 0.5; done
    kill -KILL -- "-$CHILD" 2>/dev/null; wait "$CHILD" 2>/dev/null; CHILD=""
  fi
  if [[ -n "$LOGGER" ]]; then kill "$LOGGER" 2>/dev/null; wait "$LOGGER" 2>/dev/null; LOGGER=""; fi
}
on_exit() { local rc=$?; reap; if [[ -z "$FINISHED" ]]; then status "INCOMPLETE rc=$rc at $(date -u +%FT%TZ) (no verdict; treat as INVALID)"; fi; }
trap on_exit EXIT
trap 'echo "XP2 INVALID signal"; exit 143' TERM INT
invalid() { echo "XP2 INVALID $*"; status "INVALID $*"; FINISHED=1; exit 3; }
mkdir -p "$OUT"
[[ -z "$(ls -A "$OUT")" ]] || { echo "XP2 REFUSE: $OUT is not empty"; FINISHED=1; exit 3; }
[[ -n "${XP2_MANIFEST_MD5:-}" ]] || invalid "XP2_MANIFEST_MD5 not set (the manifest is not self-authenticating)"
[[ "$(md5sum "$X/MD5SUMS" | cut -d ' ' -f1)" == "$XP2_MANIFEST_MD5" ]] || invalid "manifest md5 != XP2_MANIFEST_MD5"
(cd "$X" && md5sum -c --quiet MD5SUMS) || invalid "md5 mismatch vs $X/MD5SUMS"
cp "$X/MD5SUMS" "$OUT/MD5SUMS.pinned"
echo "XP2 start $(date -u +%FT%TZ) out=$OUT total_cap=${TOTAL_CAP}s analysis_reserve=${ANALYSIS_RESERVE}s min_stage=${MIN_STAGE}s" | tee "$OUT/stamp.txt"
nvidia-smi -q > "$OUT/hw_receipt_nvidia_smi_q.txt" 2>&1
nvidia-smi --query-gpu=name,uuid,driver_version,pstate,clocks.sm,clocks.mem,clocks.max.sm,clocks.max.mem,power.limit,persistence_mode,clocks_event_reasons.active --format=csv | tee "$OUT/hw_receipt.csv"
smi_start() { nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,clocks_event_reasons.active,power.draw,utilization.gpu --format=csv,noheader -lms 100 > "$1" 2>&1 & LOGGER=$!; }
smi_stop()  { sleep 0.5; if [[ -n "$LOGGER" ]]; then kill "$LOGGER" 2>/dev/null; wait "$LOGGER" 2>/dev/null; LOGGER=""; fi; }
step() {   # step NAME CAP CMD... ; shared deadline
  local n=$1 cap=$2; shift 2
  local left=$((DEADLINE - $(date +%s) - ANALYSIS_RESERVE)) to
  to=$(( cap < left ? cap : left ))
  (( to >= MIN_STAGE )) || { echo "XP2 stage $n: only ${to}s left of the shared deadline"; return 97; }
  echo "== $n (timeout ${to}s, deadline in $((DEADLINE - $(date +%s)))s) $(date -u +%T)"
  timeout -k 10 "$to" "$@" > "$OUT/$n.log" 2>&1 & CHILD=$!
  wait "$CHILD"; local rc=$?; CHILD=""
  echo "   rc=$rc"; tail -2 "$OUT/$n.log" | cut -c1-220 | sed 's/^/   | /'; return $rc
}
step build2 90 $PY $X/xp2_build.py "$OUT" 2 || invalid "build (MINB=2) failed (see $OUT/build2.log)"
step build1 90 $PY $X/xp2_build.py "$OUT" 1 || invalid "build (MINB=1) failed (see $OUT/build1.log)"
SO=$OUT/xp2_minb2.so; SO1=$OUT/xp2_minb1.so
smi_start "$OUT/smi_warm.csv"
step warm 300 $PY $X/xp2_run.py --mode warm --so "$SO" --out "$OUT"; RW=$?
smi_stop
[[ $RW == 0 ]] || invalid "warm-up/gates failed rc=$RW (see $OUT/warm.log)"
step static_minb1 60 $PY $X/xp2_run.py --mode static --so "$SO1" --out "$OUT" --tag minb1 || invalid "static (MINB=1) gates failed"
for B in 1 2; do
  smi_start "$OUT/smi_B$B.csv"
  step measure_B$B 300 $PY $X/xp2_run.py --mode measure --so "$SO" --out "$OUT" --block $B --reps 200; R=$?
  smi_stop
  [[ $R == 0 ]] || invalid "block $B failed rc=$R (see $OUT/measure_B$B.log)"
  $PY $X/xp2_p4.py "$OUT/smi_B$B.csv" --window "$OUT/clean_window_B$B.json" --expect-sm $EXPECT_SM --expect-mem $EXPECT_MEM --json "$OUT/p4_B$B.json" | tee "$OUT/p4_B$B.txt"
  [[ ${PIPESTATUS[0]} == 0 ]] || invalid "windowed P4 not VALID for block $B (see $OUT/p4_B$B.txt); no further stage runs"
done
command -v "$NSYS" >/dev/null 2>&1 || invalid "nsys not found: the mandatory per-kernel pass cannot run"
step nsys_profile 120 "$NSYS" profile -t cuda --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop \
    --force-overwrite true -o "$OUT/nsys_xp2" $PY $X/xp2_run.py --mode nsys --so "$SO" --out "$OUT" || invalid "nsys profile failed (mandatory)"
step nsys_stats 45 "$NSYS" stats --report cuda_gpu_trace --format csv --force-export true -o "$OUT/nsys" "$OUT/nsys_xp2.nsys-rep" || invalid "nsys stats failed (mandatory)"
step nsys_report 30 $PY $X/xp2_nsys_report.py "$OUT" || invalid "nsys report/sequence check failed (mandatory)"
$PY $X/xp2_analyze.py "$OUT" | tee "$OUT/verdict_line.txt"; RA=${PIPESTATUS[0]}
echo "XP2 elapsed $(( $(date +%s) - START ))s of ${TOTAL_CAP}s" | tee -a "$OUT/verdict_line.txt"
status "COMPLETE rc=$RA $(tail -2 "$OUT/verdict_line.txt" | head -1 | cut -c1-200)"
FINISHED=1
echo "XP2 DONE $(date -u +%FT%TZ)"
exit $RA
