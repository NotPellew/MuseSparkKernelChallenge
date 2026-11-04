#!/usr/bin/env bash
# Local dry run of the M0b qualification batch (round 3) on this PC (RTX 5070 Ti, sm_120), so the box run cannot die on a
# path, mount, permission or import error: the EXACT launcher (run_m0_qual.sh) in --local mode, same judge image, same
# mounts, same stage commands, with the WGS kernel stubbed (it is sm_90a-only) and reduced sizes.
#   run A: every stage; each must leave a JSON verdict (PASS / REPORT), a P4 log, the nsys report and stats, a summary
#          with QUALIFICATION PASS, host-owned files and launcher exit 0;
#   run B: the same launcher with --inject-fail numerics --stages 2,3,6: numerics must FAIL with exit 1, soak and startup
#          must be skipped (strict chain), the summary must say QUALIFICATION FAIL, and the launcher must exit nonzero.
#   OKC_SKIP_STALE_LOCK_CLEANUP=1 OKC_MEM=4G dev/gpurun bash serving/m0_20261103/box/local_preflight.sh
# Numbers from this run are plumbing only (labelled local=1 everywhere), never evidence.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
avail=$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)
((avail >= 10)) || { echo "LOCAL_PREFLIGHT refused: MemAvailable ${avail} GiB < 10"; exit 2; }
bad=0
note() { echo "  $1"; [[ "$2" == ok ]] || bad=1; }

LOG_A="$(mktemp /tmp/m0qual_local_A_XXXXXX.log)"
M0_BOX_LOCAL=1 bash serving/m0_20261103/box/run_m0_qual.sh --local 2>&1 | tee "$LOG_A"
rc_a=${PIPESTATUS[0]}
A="$(grep -o 'results=[^ ]*' "$LOG_A" | tail -1 | cut -d= -f2)"
echo "LOCAL_PREFLIGHT run A checks (launcher exit $rc_a, results $A):"
if [[ -n "$A" && -d "$A" ]]; then
  for st in 01_build:build 02_numerics:numerics 03_soak:soak 04_timing:timing 04b_nsys:nsys 05_controls:controls 06_startup:startup; do
    d="${st%%:*}" n="${st##*:}"
    j="$A/$d/run/stage_$n.json"
    if [[ -f "$j" ]]; then
      v=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1])).get('verdict'))" "$j")
      [[ "$v" == PASS || "$v" == REPORT ]] && note "$d: verdict $v, exit $(cat "$A/$d/exitcode")" ok || note "$d: verdict $v" bad
    else
      note "$d: missing $j" bad
    fi
    c="$A/$d/clk_$n.csv"
    [[ -s "$c" ]] && note "$d: P4 log $(wc -l < "$c") lines" ok || note "$d: P4 log missing" bad
  done
  [[ -s "$A/04b_nsys/m0qual.nsys-rep" ]] && note "nsys report present" ok || note "nsys report missing" bad
  ls "$A"/04b_nsys/stats*cuda_gpu_kern_sum*.csv >/dev/null 2>&1 && note "nsys kernel stats present" ok || note "nsys kernel stats missing" bad
  python3 -c "import json,sys; d=json.load(open(sys.argv[1])); sys.exit(0 if 'mandatory_soak_complete' in d else 1)" \
    "$A/03_soak/run/stage_soak.json" 2>/dev/null && note "soak records mandatory_soak_complete" ok || note "soak lacks mandatory_soak_complete" bad
  [[ -f "$A/02_numerics/run/numerics_rows.pt" ]] && note "numerics raw per-row / per-expert file present" ok || note "numerics_rows.pt missing" bad
  [[ -f "$A/SUMMARY.json" && -f "$A/REPORT.md" ]] && note "summary written" ok || note "summary missing" bad
  grep -q "QUALIFICATION PASS" "$A/summary.log" && note "summary: QUALIFICATION PASS" ok || note "summary: no QUALIFICATION PASS" bad
  owner=$(find "$A" ! -user "$(id -u)" | head -3)
  [[ -z "$owner" ]] && note "every result file owned by $(id -un)" ok || note "foreign-owned files: $owner" bad
else
  note "no results directory" bad
fi
((rc_a == 0)) && note "launcher exit 0" ok || note "launcher exit $rc_a" bad

LOG_B="$(mktemp /tmp/m0qual_local_B_XXXXXX.log)"
M0_BOX_LOCAL=1 bash serving/m0_20261103/box/run_m0_qual.sh --local --inject-fail numerics --stages 2,3,6 2>&1 | tee "$LOG_B"
rc_b=${PIPESTATUS[0]}
B="$(grep -o 'results=[^ ]*' "$LOG_B" | tail -1 | cut -d= -f2)"
echo "LOCAL_PREFLIGHT run B checks (injected numerics FAIL; launcher exit $rc_b, results $B):"
if [[ -n "$B" && -d "$B" ]]; then
  v=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1])).get('verdict'))" "$B/02_numerics/run/stage_numerics.json" 2>/dev/null)
  [[ "$v" == FAIL && "$(cat "$B/02_numerics/exitcode" 2>/dev/null)" == 1 ]] && note "numerics FAIL with exit 1" ok \
    || note "numerics verdict $v exit $(cat "$B/02_numerics/exitcode" 2>/dev/null)" bad
  [[ -f "$B/03_soak.skipped" && ! -d "$B/03_soak" ]] && note "soak skipped by the chain" ok || note "soak not skipped" bad
  [[ -f "$B/06_startup.skipped" && ! -d "$B/06_startup" ]] && note "startup skipped by the chain" ok || note "startup not skipped" bad
  grep -q "QUALIFICATION FAIL" "$B/summary.log" && note "summary: QUALIFICATION FAIL" ok || note "summary did not FAIL" bad
else
  note "no results directory for run B" bad
fi
((rc_b != 0)) && note "launcher exit $rc_b (nonzero)" ok || note "launcher exit 0 after a FAIL" bad
echo "LOCAL_PREFLIGHT $([[ $bad == 0 ]] && echo OK || echo BAD) (A: $A, B: $B)"
exit "$bad"
