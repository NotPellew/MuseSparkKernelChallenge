#!/usr/bin/env bash
# Local dry run of the M0b qualification batch (round 2) on this PC (RTX 5070 Ti, sm_120) so the box run cannot die on a path,
# mount, permission or import error: the EXACT launcher (run_m0_qual.sh) in --local mode, same judge image, same mounts,
# same stage commands, with the WGS kernel stubbed (it is sm_90a-only) and reduced sizes. Then it checks that every
# stage left its JSON with a verdict, the nsys report and stats exist, the P4 logs parse, and the summary ran.
#   OKC_SKIP_STALE_LOCK_CLEANUP=1 OKC_MEM=4G dev/gpurun bash serving/m0_20261103/box/local_preflight.sh
# Numbers from this run are plumbing only (labelled local=1 everywhere), never evidence.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
avail=$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)
((avail >= 10)) || { echo "LOCAL_PREFLIGHT refused: MemAvailable ${avail} GiB < 10"; exit 2; }
LOG="$(mktemp /tmp/m0qual_local_XXXXXX.log)"
M0_BOX_LOCAL=1 bash serving/m0_20261103/box/run_m0_qual.sh --local 2>&1 | tee "$LOG"
rc=${PIPESTATUS[0]}
RESULTS="$(grep -o 'results=[^ ]*' "$LOG" | tail -1 | cut -d= -f2)"
bad=0
note() { echo "  $1"; [[ "$2" == ok ]] || bad=1; }
echo "LOCAL_PREFLIGHT checks (launcher exit $rc, results $RESULTS):"
[[ -n "$RESULTS" && -d "$RESULTS" ]] || { echo "  no results directory"; exit 1; }
for st in 01_build:build 02_numerics:numerics 03_soak:soak 04_timing:timing 04b_nsys:nsys 05_controls:controls 06_startup:startup; do
  d="${st%%:*}" n="${st##*:}"
  j="$RESULTS/$d/run/stage_$n.json"
  if [[ -f "$j" ]]; then
    v=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1])).get('verdict'))" "$j")
    [[ "$v" == PASS || "$v" == REPORT ]] && note "$d: verdict $v" ok || note "$d: verdict $v" bad
  else
    note "$d: missing $j" bad
  fi
  c="$RESULTS/$d/clk_$n.csv"
  [[ -s "$c" ]] && note "$d: P4 log $(wc -l < "$c") lines" ok || note "$d: P4 log missing" bad
done
[[ -f "$RESULTS/04b_nsys/m0qual.nsys-rep" ]] && note "nsys report present" ok || note "nsys report missing" bad
ls "$RESULTS"/04b_nsys/stats*cuda_gpu_kern_sum*.csv >/dev/null 2>&1 && note "nsys kernel stats present" ok || note "nsys kernel stats missing" bad
[[ -f "$RESULTS/SUMMARY.json" && -f "$RESULTS/REPORT.md" ]] && note "summary written" ok || note "summary missing" bad
owner=$(find "$RESULTS" ! -user "$(id -u)" | head -3)
[[ -z "$owner" ]] && note "every result file owned by $(id -un)" ok || note "foreign-owned files: $owner" bad
((rc == 0)) && note "launcher exit 0" ok || note "launcher exit $rc" bad
echo "LOCAL_PREFLIGHT $([[ $bad == 0 ]] && echo OK || echo BAD) ($RESULTS)"
exit "$bad"
