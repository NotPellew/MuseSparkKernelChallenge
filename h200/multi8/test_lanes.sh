#!/usr/bin/env bash
# Local test of the multi-GPU lanes of h200/remote_dev.sh: OKC_DEV_LOCAL=1, a stand-in `docker` on PATH and a fake
# GPU count in the state dir - the same way the FIFO queue was tested before. Nothing touches a real GPU.
#
# usage: bash h200/multi8/test_lanes.sh            (exit 0 = every case passed)
#   case 1  N=1 (the default): strict FIFO, one job at a time, no CUDA_VISIBLE_DEVICES, no gpu column in `jobs`
#   case 2  N=8: eight `--gpu any` jobs run at once, one per lane, all lanes distinct
#   case 3  N=8: `--gpu 3` waits for lane 3 and never overlaps another job on lane 3
#   case 4  N=8: `--gpu all` waits for the node to drain and blocks the jobs behind it (head-of-line)
#   case 5  N=8: `--gpu 0-1` takes two lanes at once; `--gpu 9` is refused
#   case 6  N=8: `jobs` shows the lane each job ran on, `status` lists the lanes
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(dirname "$(dirname "$HERE")")"
DEV="$REPO/h200/remote_dev.sh"
TMP="${TMPDIR:-/tmp}/okc_lanes_test.$$"
STATE="$TMP/state" LEDGER="$TMP/ledger" FAKE="$TMP/bin"
mkdir -p "$STATE/jobs" "$LEDGER.d" "$FAKE"
FAILS=0 PASSES=0
cleanup() {
  local p="$STATE/jobs/worker.pid"
  [[ -s "$p" ]] && kill -TERM "$(cat "$p")" 2>/dev/null
  sleep 0.3
  [[ -s "$p" ]] && kill -KILL "$(cat "$p")" 2>/dev/null
  rm -rf "$TMP"
}
trap cleanup EXIT

ok()   { PASSES=$((PASSES + 1)); printf '  PASS  %s\n' "$1"; }
bad()  { FAILS=$((FAILS + 1)); printf '  FAIL  %s\n' "$1"; }
check(){ if eval "$2"; then ok "$1"; else bad "$1${3:+ ($3)}"; fi; }

# --- the stand-in docker: info/inspect/exec/stop/rm, exec runs the command here with -e env applied ---------------
cat >"$FAKE/docker" <<'EOF'
#!/usr/bin/env bash
case "${1:-}" in
  info) exit 0 ;;
  inspect)
    case "${3:-}" in
      *Running*) echo true ;;
      *State.Status*) echo "running|fake-image|2026-10-27T00:00:00Z" ;;
      *Name*) echo "/okc_dev" ;;
      *) echo "" ;;
    esac
    exit 0 ;;
  exec)
    shift
    while [[ $# -gt 0 ]]; do
      case "$1" in
        -w) shift 2 ;;
        -e) export "$2" 2>/dev/null || true; shift 2 ;;
        -*) shift ;;
        *) break ;;
      esac
    done
    shift || true          # the container name
    exec "$@" ;;
  *) exit 0 ;;
esac
EOF
chmod +x "$FAKE/docker"

# --- a job: append "start/end <name> <gpu> <ms>" to the ledger, sleep, append the end ------------------------------
cat >"$TMP/probe.sh" <<'EOF'
#!/usr/bin/env bash
name="$1" secs="$2" g="${CUDA_VISIBLE_DEVICES:-none}"
printf 'start %s %s %s\n' "$name" "$g" "$(date +%s%3N)" >>"$OKC_TEST_LEDGER"
sleep "$secs"
printf 'end %s %s %s\n' "$name" "$g" "$(date +%s%3N)" >>"$OKC_TEST_LEDGER"
EOF
chmod +x "$TMP/probe.sh"

dev() {  # run remote_dev.sh against the stand-in VM
  OKC_DEV_LOCAL=1 OKC_DEV_STATE="$STATE" OKC_DEV_REPO="$REPO" PATH="$FAKE:$PATH" \
  OKC_TEST_LEDGER="$LEDGER" bash "$DEV" "$@"
}
freeze() {  # stop the worker so a batch can be queued before anything starts (as an agent would queue a sweep)
  local p="$STATE/jobs/worker.pid"
  [[ -s "$p" ]] || { echo "freeze: no worker" >&2; return 1; }
  kill -STOP "$(cat "$p")" 2>/dev/null
}
thaw() {
  local p="$STATE/jobs/worker.pid"
  [[ -s "$p" ]] && kill -CONT "$(cat "$p")" 2>/dev/null
  return 0
}
reset() {  # $1 = lane count ("" = single-GPU default)
  local p="$STATE/jobs/worker.pid" pid i
  if [[ -s "$p" ]]; then
    pid="$(cat "$p" 2>/dev/null)"
    kill -TERM "$pid" 2>/dev/null
    for ((i = 0; i < 60; i++)); do kill -0 "$pid" 2>/dev/null || break; sleep 0.05; done
    kill -KILL "$pid" 2>/dev/null
  fi
  rm -rf "$STATE"; mkdir -p "$STATE/jobs"
  [[ -n "${1:-}" ]] && printf '%s\n' "$1" >"$STATE/gpus"
  : >"$LEDGER"
}
q() {  # q NAME SPEC SECONDS [extra queue args...] -> job id
  local name="$1" spec="$2" secs="$3"; shift 3
  local -a a=(queue --label "$name")
  [[ -n "$spec" ]] && a+=(--gpu "$spec")
  a+=("$@" -- "$TMP/probe.sh" "$name" "$secs")
  dev "${a[@]}" 2>/dev/null
}
waitall() {  # wait for every job of the current state to finish (or 60 s)
  local i d st
  for ((i = 0; i < 600; i++)); do
    st=0
    for d in "$STATE"/jobs/[0-9][0-9][0-9][0-9]-*; do
      case "$(cat "$d/state" 2>/dev/null)" in queued|running) st=1 ;; esac
    done
    (( st == 0 )) && return 0
    sleep 0.1
  done
  return 1
}
# Concurrency is read from the ledger's *append order*, never from its timestamps: `date` is CLOCK_REALTIME and a
# clock step between two probes once made serial jobs look overlapped. O_APPEND writes are ordered, and the lane lock
# only lets the next probe start after the previous one has written its `end` line, so start/end order is the truth.
analyze() {  # prints "<max concurrent> <lanes used>"
  python3 - "$LEDGER" <<'PY'
import sys
run = mx = 0; lanes = set()
for line in open(sys.argv[1]):
    p = line.split()
    if not p: continue
    if p[0] == "start":
        lanes.add(p[2]); run += 1; mx = max(mx, run)
    elif p[0] == "end":
        run = max(0, run - 1)
print(mx, len(lanes), ",".join(sorted(lanes)))
PY
}
overlap_free() {  # 0 when two probes were ever active on the same lane at the same time
  python3 - "$LEDGER" <<'PY'
import sys, collections
active = collections.Counter(); bad = 0
for line in open(sys.argv[1]):
    p = line.split()
    if not p: continue
    if p[0] == "start":
        if active[p[2]] > 0:
            bad += 1; print(f"overlap on lane {p[2]}: start {p[1]} while {active[p[2]]} still active")
        active[p[2]] += 1
    elif p[0] == "end":
        active[p[2]] = max(0, active[p[2]] - 1)
sys.exit(1 if bad else 0)
PY
}
echo "== 1: N=1 (default) - strict FIFO, one at a time, no CUDA_VISIBLE_DEVICES"
reset ""
ids=(); for n in a b c; do ids+=("$(q "s$n" "" 0.6)"); done
J="$(dev jobs 2>/dev/null)"
waitall || bad "jobs did not finish"
read -r mx nl lanes <<<"$(analyze)"
check "3 jobs, never 2 at once" "[[ '$mx' == 1 ]]" "max concurrent $mx"
check "single lock, no lane pinning" "[[ '$lanes' == none ]]" "lanes '$lanes'"
check "jobs output has no gpu column" "! grep -q '^id .*gpu' <<<\"\$J\""
check "run order is the queue order" \
  "[[ \"\$(awk '\$1==\"start\"{print \$2}' '$LEDGER' | tr '\n' ' ')\" == 'sa sb sc ' ]]"
check "no run.lock left behind" "! flock -n '$STATE/run.lock' true 2>/dev/null || true"

echo "== 2: N=8 - eight 'any' jobs run at once, one per lane"
reset 8
q "p0" any 1.2 >/dev/null          # starts the worker
waitall
freeze
for n in 0 1 2 3 4 5 6 7; do q "p$n" any 1.2 >/dev/null; done
thaw
waitall || bad "jobs did not finish"
read -r mx nl lanes <<<"$(analyze)"
check "all 8 ran at once" "[[ '$mx' == 8 ]]" "max concurrent $mx"
check "8 distinct lanes" "[[ '$lanes' == '0,1,2,3,4,5,6,7' ]]" "lanes '$lanes'"
check "no two jobs on one lane" "overlap_free"

echo "== 3: N=8 - a job pinned to lane 3 waits for it and stays alone on it"
reset 8
q "warm" any 0.2 >/dev/null
waitall
freeze
q "a0" any 1.0 >/dev/null; q "a1" any 1.0 >/dev/null; q "a2" any 1.0 >/dev/null; q "a3" any 1.0 >/dev/null
q "pin3" 3 0.8 >/dev/null
q "other3" 3 0.8 >/dev/null
q "anyX" any 0.8 >/dev/null
thaw
waitall || bad "jobs did not finish"
read -r mx nl lanes <<<"$(analyze)"
check "both lane-3 jobs ran on lane 3" \
  "[[ \"\$(awk '\$1==\"start\" && (\$2==\"pin3\"||\$2==\"other3\") {print \$3}' '$LEDGER' | sort -u | tr '\n' ' ')\" == '3 ' ]]"
check "no overlap on lane 3" "overlap_free"
check "pinned jobs serialised in queue order (they are alone on 3)" \
  "[[ \"\$(awk '\$1==\"start\" && (\$2==\"pin3\"||\$2==\"other3\") {print \$2}' '$LEDGER' | tr '\n' ' ')\" == 'pin3 other3 ' ]]"

echo "== 4: N=8 - '--gpu all' drains the node and blocks what is behind it"
reset 8
q "warm" any 0.2 >/dev/null
waitall
freeze
q "b0" any 1.0 >/dev/null; q "b1" any 1.0 >/dev/null
q "whole" all 0.8 >/dev/null
q "after" any 0.4 >/dev/null
thaw
waitall || bad "jobs did not finish"
check "the whole-node job held all 8 lanes" \
  "[[ \"\$(awk '\$1==\"start\" && \$2==\"whole\" {print \$3}' '$LEDGER')\" == '0,1,2,3,4,5,6,7' ]]"
check "no job overlaps the whole-node job" \
  "python3 - '$LEDGER' <<'PY'
import sys
TOL_MS = 80          # the fork/exec + ledger write of a job that starts right after the release is not an overlap
ev=[l.split() for l in open(sys.argv[1]) if l.strip()]
span={}
for p in ev:
    if p[1]=='whole':
        span.setdefault(p[0], int(p[3]))
if 'start' not in span or 'end' not in span: sys.exit(1)
ws, we = span['start'], span['end']
bad=[]
for p in ev:
    if p[1]=='whole' or p[0]!='start': continue
    s0=int(p[3]); e0=min(we, int(next((q[3] for q in ev if q[0]=='end' and q[1]==p[1] and int(q[3])>=s0), we)))
    if s0 < we - TOL_MS and e0 > ws + TOL_MS: bad.append((p[1], s0-ws, e0-ws))
if bad: print('    overlapping:', bad, 'whole', ws, we, file=sys.stderr)
sys.exit(0 if not bad else 1)
PY"

echo "== 5: N=8 - a two-lane job takes 0 and 1; an out-of-range lane is refused"
reset 8
q "warm" any 0.2 >/dev/null
waitall
freeze
q "r0" 0 0.8 >/dev/null
q "pair" 0-1 0.6 >/dev/null
q "r7" 7 0.6 >/dev/null
thaw
waitall || bad "jobs did not finish"
check "the pair saw lanes 0 and 1" \
  "[[ \"\$(awk '\$1==\"start\" && \$2==\"pair\" {print \$3}' '$LEDGER')\" == '0,1' ]]"
check "lane 7 job ran" "grep -q 'start r7 7' '$LEDGER'"
check "run --gpu 9 is refused" \
  "! OKC_DEV_LOCAL=1 OKC_DEV_STATE='$STATE' OKC_DEV_REPO='$REPO' PATH='$FAKE:$PATH' bash '$DEV' run --gpu 9 -- true >/dev/null 2>&1"

echo "== 6: N=8 - jobs shows the lane, status lists the lanes"
reset 8
q "warm" any 0.2 >/dev/null
waitall
freeze
q "shown" 5 3.0 >/dev/null
thaw
for i in $(seq 1 50); do grep -q 'gpu 5: *HELD' <<<"$(dev status 2>/dev/null)" && break; sleep 0.1; done
J="$(dev jobs 2>/dev/null)"
S="$(dev status 2>/dev/null)"
check "jobs has a gpu column" "grep -q '^id .*gpu' <<<\"\$J\""
check "the lane shows in jobs" "awk '/shown/{print \$4}' <<<\"\$J\" | grep -qx 5"
check "status lists gpu lanes" "grep -q 'gpu lanes:  8' <<<\"\$S\""
check "status shows the held lane" "grep -qE 'gpu 5: +HELD' <<<\"\$S\""
waitall
reset ""
check "single-GPU jobs output unchanged" \
  "bash '$DEV' jobs >/dev/null 2>&1; J1=\$(OKC_DEV_LOCAL=1 OKC_DEV_STATE='$STATE' OKC_DEV_REPO='$REPO' PATH='$FAKE:$PATH' bash '$DEV' jobs 2>/dev/null); grep -q '^id *state *lane *duration' <<<\"\$J1\" && ! grep -q '^id .*gpu' <<<\"\$J1\""

echo "== 7: N=8 - 'run' in a lane (any / specific / all) and N=1 unchanged"
reset 8
q "warm" any 0.2 >/dev/null
waitall
freeze
v="$(dev run --gpu any -- bash -c 'echo $CUDA_VISIBLE_DEVICES' 2>/dev/null)"
check "run --gpu any pins one lane" "[[ '$v' =~ ^[0-7]\$ ]]" "got '$v'"
check "run released the lane" "flock -n '$STATE/run-gpu$v.lock' true"
v="$(dev run --gpu 2 -- bash -c 'echo $CUDA_VISIBLE_DEVICES' 2>/dev/null)"
check "run --gpu 2 pins lane 2" "[[ '$v' == 2 ]]" "got '$v'"
v="$(dev run --gpu all -- bash -c 'echo $CUDA_VISIBLE_DEVICES' 2>/dev/null)"
check "run --gpu all sees the whole node" "[[ '$v' == '0,1,2,3,4,5,6,7' ]]" "got '$v'"
thaw
reset ""
v="$(dev run -- bash -c 'echo ${CUDA_VISIBLE_DEVICES:-unset}' 2>/dev/null)"
check "run with N=1 sets no CUDA_VISIBLE_DEVICES" "[[ '$v' == unset ]]" "got '$v'"
check "run with N=1 still uses the single lock" "flock -n '$STATE/run.lock' true"

echo
echo "passed $PASSES, failed $FAILS"
[[ $FAILS == 0 ]]