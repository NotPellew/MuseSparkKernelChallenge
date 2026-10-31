#!/usr/bin/env bash
# XP2 v2 WARM-ONLY job (the short diagnostic): one MINB=2 build + one warm process (gates, all numerics, captured-graph route, throwaway short timing).
# No MINB=1 build, no measure/nsys/P4/analysis, no scientific verdict. Same shared-deadline / process-group / pin discipline as xp2_job.sh.
#   XP2_MANIFEST_MD5=<md5 of MD5SUMS as reviewed> OUT=h200/results/xp2_v2_warm_<id> bash dev/research/h200_explore_2026-10-31/xp2_v2/xp2_warm.sh
set -uo pipefail
set -m
cd "$(dirname "$0")/../../../.."
X=${XP2_DIR:-dev/research/h200_explore_2026-10-31/xp2_v2}
OUT=${OUT:?OUT required}
PY=${PY:-python3}
TOTAL_CAP=${XP2_TOTAL_CAP:-660}
START=$(date +%s); DEADLINE=$((START + TOTAL_CAP)); CHILD=""; FINISHED=""
status() { echo "$*" > "$OUT/JOB_STATUS" 2>/dev/null; }
reap() { if [[ -n "$CHILD" ]]; then kill -TERM -- "-$CHILD" 2>/dev/null; for _ in $(seq 1 24); do kill -0 "$CHILD" 2>/dev/null || break; sleep 0.5; done
         kill -KILL -- "-$CHILD" 2>/dev/null; wait "$CHILD" 2>/dev/null; CHILD=""; fi; }
on_exit() { local rc=$?; reap; [[ -n "$FINISHED" ]] || status "INCOMPLETE rc=$rc at $(date -u +%FT%TZ)"; }
trap on_exit EXIT
trap 'echo "XP2_WARM INVALID signal"; exit 143' TERM INT
fail() { echo "XP2_WARM INVALID $*"; status "INVALID $*"; FINISHED=1; exit 3; }
[[ ! -e "$OUT" ]] || { echo "XP2_WARM REFUSE: $OUT exists"; FINISHED=1; exit 3; }
mkdir -p "$OUT" || fail mkdir
[[ -n "${XP2_MANIFEST_MD5:-}" ]] || fail "XP2_MANIFEST_MD5 not set"
[[ "$(md5sum "$X/MD5SUMS" | cut -d ' ' -f1)" == "$XP2_MANIFEST_MD5" ]] || fail "manifest pin"
(cd "$X" && md5sum -c --quiet MD5SUMS) || fail "package pins"
cp "$X/MD5SUMS" "$OUT/MD5SUMS.pinned"
step() { local n=$1 cap=$2; shift 2; local left=$((DEADLINE - $(date +%s))) to; to=$(( cap < left ? cap : left )); (( to >= 20 )) || return 97
         timeout -k 10 "$to" "$@" > "$OUT/$n.log" 2>&1 & CHILD=$!; wait "$CHILD"; local rc=$?; CHILD=""; tail -2 "$OUT/$n.log" | cut -c1-200; return $rc; }
step build2 120 $PY $X/xp2_build.py "$OUT" 2 || fail "build2; see log"
step warm 480 $PY $X/xp2_run.py --mode warm --so "$OUT/xp2_minb2.so" --out "$OUT" || fail "warm; see log (classify: compile/import/runtime error vs numerical screen)"
[[ "$(md5sum "$X/MD5SUMS" | cut -d ' ' -f1)" == "$XP2_MANIFEST_MD5" ]] || fail "post-warm manifest pin"
(cd "$X" && md5sum -c --quiet MD5SUMS) || fail "post-warm pins"
status "COMPLETE warm-only PASS"; FINISHED=1
echo "XP2_WARM PASS numerical-screen + graph-route only; no timing or scientific verdict"
