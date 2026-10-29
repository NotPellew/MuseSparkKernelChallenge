#!/usr/bin/env bash
# clock_gate.sh - read back the H200 clock lock after `remote_dev.sh up` and FAIL if it did not take.
# Written by KernelLab (2026-10-29) as a new file for T3 review; T3 review fixes 2026-10-29 (below); `up` calls it.
#
# Why: `up` runs `nvidia-smi -lgc 1980,1980` / `-lmc 3201,3201` and only greps their output for "not". A lock that
#      silently did not hold (driver reset, another tenant, MIG, a later -rgc) leaves timings drifting while the
#      state file still says "clock_lock". This gate reads the clocks back from the driver instead.
#
# Usage (on the VM, host side, where nvidia-smi works):
#   bash h200/clock_gate.sh [--state DIR] [--container NAME] [--docker "sudo -n docker"] [--sm 1980] [--mem 3201]
#                          [--tol 15] [--samples 5] [--warn-only]
# Exit: 0 PASS, 3 FAIL (clock not locked / wrong), 2 cannot read (nvidia-smi missing or errors).
#       --warn-only turns 3 into 0 but still prints VERDICT: FAIL (for a first rollout).
# Output: human lines + one final "CLOCK_GATE PASS|FAIL|UNREADABLE ..." line; appends the same line to
#         $STATE/clock_gate.log and writes it to $STATE/clock_gate (status reads it back).
#
# Readback method:
#   1) idle: N samples of clocks.sm / clocks.mem / pstate / clocks_event_reasons.active, 0.2 s apart.
#      An idle read on target is a PASS. An idle read BELOW target is not a failure by itself: on 2026-10-27 the
#      lock was applied ("gpuClkMin 1980, gpuClkMax 1980") and the idle H200 still read 1830 MHz, P0, GpuIdle
#      (h200/results/rental_mirror/20261027_083818). So a low idle read goes on to step 2.
#   2) only if the idle read is off target AND --container is given: a judge-like load inside the container, a
#      memory-bound read loop over a 1 GiB buffer (like the judge's cold-L2 flush and our decode kernels), sampled
#      from the host once the load reports "ready". The loaded clock must read --sm +- tol; a power/thermal cap
#      (event reasons SW/HW power or thermal slowdown) also FAILs, because timings would not be judge-comparable.
#   SM PASS needs every judged sample within tol of --sm. MEM PASS needs every sample within tol of --mem.
# T3 review fixes (2026-10-29), re-reviewed by KernelLab (zw: accepted; its fix A, the bounded load, is in):
#   - the loaded samples wait for the load's "ready" line (torch import + CUDA init inside the container take
#     seconds, so fixed-delay samples could all land before the load ran);
#   - the load is memory-bound, not a sustained 8192^3 bf16 GEMM: that is about the most power-hungry load an H200
#     runs and can trip SwPowerCap even when the lock holds for our memory-bound kernels (CLAIMED, not measured);
#   - zero parsed samples is a FAIL, never a PASS; an unparsable first read is UNREADABLE.
# The caller must make sure no timing job runs during the loaded readback (`up` holds the run lock for it).
# EDIT ONLY BY WRITING A NEW FILE AND mv-ING IT.
set -uo pipefail

SM=1980 MEM=3201 TOL=15 N=5 STATE="${HOME}/okc_dev" CONTAINER="" DOCKER_STR="" WARN_ONLY=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --state) STATE="$2"; shift 2 ;;
    --container) CONTAINER="$2"; shift 2 ;;
    --docker) DOCKER_STR="$2"; shift 2 ;;
    --sm) SM="$2"; shift 2 ;;
    --mem) MEM="$2"; shift 2 ;;
    --tol) TOL="$2"; shift 2 ;;
    --samples) N="$2"; shift 2 ;;
    --warn-only) WARN_ONLY=1; shift ;;
    -h|--help) sed -n '2,36p' "$0"; exit 0 ;;
    *) echo "clock_gate: unknown arg $1" >&2; exit 2 ;;
  esac
done
for v in SM MEM TOL N; do [[ "${!v}" =~ ^[0-9]+$ ]] || { echo "clock_gate: --${v,,} needs a whole number" >&2; exit 2; }; done
(( N >= 1 )) || { echo "clock_gate: --samples needs at least 1" >&2; exit 2; }
mkdir -p "$STATE" 2>/dev/null || true

finish() {  # $1 verdict, $2 detail, $3 exit code
  local line="CLOCK_GATE $1 $(date -u +%FT%TZ) $(hostname) target sm=${SM} mem=${MEM} tol=${TOL}: $2"
  echo "$line"
  echo "$line" >>"$STATE/clock_gate.log" 2>/dev/null || true
  echo "$line" >"$STATE/clock_gate" 2>/dev/null || true
  echo "VERDICT: $1"
  exit "$3"
}

command -v nvidia-smi >/dev/null 2>&1 || finish UNREADABLE "no nvidia-smi on this host" 2

# clocks_event_reasons is the new name, clocks_throttle_reasons the old one; take whichever the driver knows
REASON_FIELD=clocks_event_reasons.active
nvidia-smi --query-gpu=$REASON_FIELD --format=csv,noheader >/dev/null 2>&1 || REASON_FIELD=clocks_throttle_reasons.active
FIELDS="index,clocks.sm,clocks.mem,pstate,${REASON_FIELD}"

sample() {  # prints "idx sm mem pstate reasons" per GPU, numbers only for sm/mem
  nvidia-smi --query-gpu="$FIELDS" --format=csv,noheader,nounits 2>/dev/null \
    | awk -F', *' '{printf "%s %s %s %s %s\n", $1, $2, $3, $4, $5}'
}

# reason bits (NVML clocksEventReason order) that mean the GPU is held below the lock: power or thermal.
#   0x1 GpuIdle and 0x2 ApplicationsClocksSetting are expected and fine;
#   0x4 SwPowerCap, 0x8 HwSlowdown, 0x20 SwThermalSlowdown, 0x40 HwThermalSlowdown, 0x80 HwPowerBrakeSlowdown are not.
BAD_MASK=$(( 0x4 | 0x8 | 0x20 | 0x40 | 0x80 ))

judge() {  # $1 label; reads samples on stdin; sets BAD (count) and LAST (text). Zero parsed samples count as bad.
  local label="$1" idx sm mem ps rs bad=0 n=0 mn=999999 mx=0 rbad=""
  while read -r idx sm mem ps rs; do
    [[ "$sm" =~ ^[0-9]+$ && "$mem" =~ ^[0-9]+$ ]] || { bad=$((bad+1)); rbad+=" gpu${idx}:unparsed[$sm/$mem]"; continue; }
    n=$((n+1)); (( sm < mn )) && mn=$sm; (( sm > mx )) && mx=$sm
    if (( sm < SM - TOL || sm > SM + TOL )); then bad=$((bad+1)); rbad+=" gpu${idx}:sm=${sm}"; fi
    if (( mem < MEM - TOL || mem > MEM + TOL )); then bad=$((bad+1)); rbad+=" gpu${idx}:mem=${mem}"; fi
    if [[ "$rs" =~ ^0x[0-9a-fA-F]+$ ]] && (( rs & BAD_MASK )); then bad=$((bad+1)); rbad+=" gpu${idx}:reasons=${rs}"; fi
  done
  if (( n == 0 )); then bad=$((bad+1)); rbad+=" no parsed samples"; mn=0; fi
  BAD=$bad
  LAST="${label}: ${n} reads, sm ${mn}-${mx} MHz${rbad:+, off:${rbad}}"
  echo "  $LAST"
}

echo "clock_gate: target SM ${SM} MHz, mem ${MEM} MHz (+-${TOL}), ${N} idle samples, reasons via ${REASON_FIELD}"
first="$(sample)"
# nvidia-smi can print its errors on stdout ("No devices were found"): only a numeric SM field counts as a read
awk 'NR == 1 && $2 ~ /^[0-9]+$/ {ok = 1} END {exit !ok}' <<<"$first" \
  || finish UNREADABLE "nvidia-smi --query-gpu gave no clock read: $(head -c 200 <<<"$first" | tr '\n' ' ')" 2
echo "  first read: $(tr '\n' ';' <<<"$first")"

IDLE=""
for ((i=0; i<N; i++)); do IDLE+="$(sample)"$'\n'; sleep 0.2; done
judge idle < <(grep -v '^$' <<<"$IDLE")
IDLE_BAD=$BAD IDLE_TXT=$LAST

if (( IDLE_BAD == 0 )); then
  finish PASS "$IDLE_TXT" 0
fi

# idle read missed: either the lock did not take, or (as on 2026-10-27) the idle H200 sits below the locked clock.
# A loaded readback settles it when the container is available.
if [[ -n "$CONTAINER" ]]; then
  DOCKER=(); if [[ -n "$DOCKER_STR" ]]; then read -ra DOCKER <<<"$DOCKER_STR"; else DOCKER=(docker); fi
  SPIN=$(( 3 + N ))   # seconds of load after "ready": covers the settle + N samples with margin
  out="$(mktemp "${TMPDIR:-/tmp}/clock_gate_load.XXXXXX")"
  echo "  idle read off target; loaded readback inside $CONTAINER (memory-bound 1 GiB read loop, ${SPIN} s after ready)"
  # bounded (KernelLab zw A): a hung CUDA init must not hold `up` and its run lock. The inner timeout kills python
  # INSIDE the container (killing the docker exec client alone would leave it running); the outer one frees the client.
  LOAD_TMO=$(( 95 + SPIN ))
  timeout -k 5 $(( LOAD_TMO + 10 )) "${DOCKER[@]}" exec "$CONTAINER" timeout -k 5 "$LOAD_TMO" python3 -c '
import sys, time, torch
x = torch.ones(1024, 256 * 1024, dtype=torch.float32, device="cuda")   # 1 GiB, read-only from here on
s = torch.empty(256 * 1024, dtype=torch.float32, device="cuda")       # the judge flush pattern: sum(dim=0, out=)
torch.sum(x, dim=0, out=s); torch.cuda.synchronize()
print("ready", flush=True)
end = time.time() + float(sys.argv[1])
while time.time() < end:
    for _ in range(16): torch.sum(x, dim=0, out=s)
    torch.cuda.synchronize()
print("done", flush=True)
' "$SPIN" >"$out" 2>&1 &
  spin=$!
  # wait for the load to run: torch import + CUDA context inside the container take seconds (up to 90 s here)
  for ((w=0; w<180; w++)); do grep -q '^ready' "$out" && break; kill -0 "$spin" 2>/dev/null || break; sleep 0.5; done
  LOAD=""
  if grep -q '^ready' "$out"; then
    sleep 0.5   # let the clock settle under the load
    for ((i=0; i<N; i++)); do LOAD+="$(sample)"$'\n'; sleep 0.25; done
  fi
  wait "$spin"; src=$?
  judge loaded < <(grep -v '^$' <<<"$LOAD")
  grep -q '^ready' "$out" || LAST+=" (the load never reported ready: $(tail -c 200 "$out" | tr '\n' ' '))"
  (( src == 0 )) || LAST+=" (load rc=${src})"
  rm -f "$out"
  if (( BAD == 0 && src == 0 )); then finish PASS "idle off (${IDLE_TXT#idle: }) but ${LAST}" 0; fi
  detail="$IDLE_TXT; $LAST"
else
  detail="$IDLE_TXT (no --container for a loaded readback)"
fi

if (( WARN_ONLY )); then finish FAIL "$detail [--warn-only: not blocking]" 0; fi
finish FAIL "$detail" 3
