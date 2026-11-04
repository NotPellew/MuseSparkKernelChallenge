#!/usr/bin/env bash
# Local dry run of the M0b qualification batch (round 3) on this PC (RTX 5070 Ti, sm_120), so the box run cannot die on a
# path, mount, permission or import error: the EXACT launcher (run_m0_qual.sh) in --local mode, same judge image, same
# mounts, same stage commands, with the WGS kernel stubbed (it is sm_90a-only) and reduced sizes.
#   run A: every stage; each must leave a JSON verdict (PASS / REPORT), a P4 log, the nsys report and stats, a summary
#          with QUALIFICATION PASS, host-owned files and launcher exit 0; plus the report-only realscan (stage 7) on a
#          tiny fake checkpoint (3 layers, 4 experts, random bytes) built in the judge image, so its code path runs;
#   run B: the same launcher with --inject-fail numerics --stages 2,3,6: numerics must FAIL with exit 1, soak and startup
#          must be skipped (strict chain), the summary must say QUALIFICATION FAIL, and the launcher must exit nonzero.
#   run D (round 8): --inject-fail timing --stages 4,5,6: timing must FAIL with exit 1 while nsys, controls and startup
#          still run (a performance stage skips nothing), the summary must say QUALIFICATION FAIL, the launcher exit nonzero.
#   run C (first): a 30-build superset of the box's twelve stage-1 builds (round 13), {M0, M0b, M0c, M0d, M0d with
#          OKC_DET=0} x {SC6, plain, LUT} x {Arm A on, off}, compiled as FULL host + device builds through each module's own
#          _ext with the box's names, flags and arch (sm_90a); all 30 must build (tests/box_build_matrix.sh). Device-only
#          compiles missed the round-4 LUT failure.
#          M0_MATRIX_KEEP=DIR (a new directory) keeps the matrix JSON and the 12 full build logs there (round 6, R5-N2).
#   M0_PREFLIGHT_SKIP_MATRIX=1 (round 11) skips run C when the matrix inputs are unchanged (receipt: tests/out/r11_*).
#   M0_MATRIX_KEEP=serving/m0_20261103/tests/out/build_matrix_rN OKC_SKIP_STALE_LOCK_CLEANUP=1 OKC_GPU_STALL_S=0 \
#     OKC_GPU_MAX_S=5400 OKC_MEM=4G dev/gpurun bash serving/m0_20261103/box/local_preflight.sh
# (the matrix and the stage builds compile inside docker, where gpurun's stall watchdog cannot see their CPU: it is
# off for this job; the 90-minute hard cap stays)
# Round 6 / 7 add to run A: every candidate (M0c) numerics case carries the box's independent-reference identity, which
# must be exactly 1 (the ref_* models equal the module oracle bit for bit); the timing stage read NVML clocks every round
# and recorded the expected SM clock (timing_rounds.csv, clock_rule).
# Numbers from this run are plumbing only (labelled local=1 everywhere), never evidence.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
avail=$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)
((avail >= 10)) || { echo "LOCAL_PREFLIGHT refused: MemAvailable ${avail} GiB < 10"; exit 2; }
bad=0
note() { echo "  $1"; [[ "$2" == ok ]] || bad=1; }

if [[ "${M0_PREFLIGHT_SKIP_MATRIX:-0}" == 1 ]]; then   # round 11: run C only when the build-matrix inputs changed
  MATRIX="skipped"
  echo "LOCAL_PREFLIGHT run C SKIPPED (M0_PREFLIGHT_SKIP_MATRIX=1: the build-matrix inputs are unchanged since its last receipt)"
else
  MATRIX="$(mktemp -d /tmp/m0qual_buildmatrix_XXXXXX)"
  OKC_NOLOCK=1 bash serving/m0_20261103/tests/box_build_matrix.sh "$MATRIX" 2>&1 | tee "$MATRIX/run.log"
  rc_c=${PIPESTATUS[0]}
  echo "LOCAL_PREFLIGHT run C checks (box build matrix, exit $rc_c, logs $MATRIX):"
  n_ok=$(python3 -c "import json,sys; print(sum(1 for r in json.load(open(sys.argv[1])) if r['ok']))" "$MATRIX/build_matrix.json" 2>/dev/null || echo 0)
  ((rc_c == 0 && n_ok == 30)) && note "all 30 matrix builds compile (full host + device, sm_90a; a superset of the box's 12; round 13: + M0d at OKC_DET=1 and =0)" ok \
    || note "box build matrix: $n_ok/30 built" bad
  if [[ -n "${M0_MATRIX_KEEP:-}" ]]; then
    if mkdir "$M0_MATRIX_KEEP" 2>/dev/null && cp "$MATRIX"/build_matrix.json "$MATRIX"/*.log "$M0_MATRIX_KEEP"/; then
      note "matrix receipts kept in $M0_MATRIX_KEEP ($(ls "$M0_MATRIX_KEEP" | wc -l) files)" ok
    else
      note "could not keep the matrix receipts in $M0_MATRIX_KEEP (must be a new directory)" bad
    fi
  fi
fi

CKPT="$(mktemp -d /tmp/m0qual_fakeckpt_XXXXXX)"
docker run --rm --pull=never --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$CKPT:/ckpt" lmsysorg/sglang:dev-muse-spark-open python3 -c '
import json, torch
from safetensors.torch import save_file
g = torch.Generator().manual_seed(3)
wm, t = {}, {}
for li in (2, 31, 59):
    p = f"model.layers.{li}.mlp."
    t[p + "pre_expert_norm.weight"] = (torch.randn(4096, generator=g) * 0.1).to(torch.bfloat16)
    t[p + "experts.gate_up_proj"] = torch.randint(0, 256, (4, 8192, 2048), generator=g, dtype=torch.uint8)
    t[p + "experts.gate_up_proj_weight_scale"] = torch.randint(0x30, 0x60, (4, 8192, 256), generator=g, dtype=torch.uint8).view(torch.float8_e4m3fn)
save_file(t, "/ckpt/model-00001.safetensors")
json.dump({"weight_map": {k: "model-00001.safetensors" for k in t}}, open("/ckpt/model.safetensors.index.json", "w"))
json.dump({"rms_norm_eps": 1e-6}, open("/ckpt/config.json", "w"))
print("fake checkpoint written")' 2>&1 | tail -1
LOG_A="$(mktemp /tmp/m0qual_local_A_XXXXXX.log)"
M0_BOX_LOCAL=1 bash serving/m0_20261103/box/run_m0_qual.sh --local --real-ckpt "$CKPT" 2>&1 | tee "$LOG_A"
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
  # round 9: the nsys content check (the stock range holds Marlin, the stub candidate's range no Marlin) and the timing evidence
  nc=$(python3 -c "
import json, sys
d = json.load(open(sys.argv[1]))
print(int(d.get('ok') is True and not d.get('problems')), len(d.get('ranges', {})), '; '.join(f'{k}: {v[\"kernel_instances\"]:.0f} x {v[\"kernel\"]}' for k, v in d.get('ranges', {}).items()))
" "$A/04b_nsys/nsys_check.json" 2>/dev/null || echo "0 0 -")
  read -r ncok ncn ncrest <<< "$nc"
  ((ncok == 1 && ncn == 9)) && note "nsys content check OK on all $ncn planned ranges (T8 x 9 arms; round 13: + the M0c control)" ok \
    || note "nsys content check: $nc" bad
  grep -q "\[m0qual\] mode: local plumbing" "$LOG_A" && grep -q "QUALIFICATION PASS (LOCAL PLUMBING ONLY" "$A/summary.log" \
    && note "mode follows the hardware: local plumbing on this card, labelled in the summary (round 10)" ok \
    || note "local plumbing mode or its summary label missing" bad
  rd=$(python3 -c "
import json, sys
d = json.load(open(sys.argv[1]))
a = d['small_t_gate']['arms']
print(int(all(len((a.get(k) or {}).get('norms', {}).get('err', [])) == 28 for k in ('m0d', 'm0d_on', 'm0d_swapped', 'm0d_off', 'm0d_aa'))
          and len(d['small_t_gate']['stock']['norms_vs_oracle']['err']) == 28), len(a))
" "$A/04_timing/run/stage_timing.json" 2>/dev/null || echo "0 0")
  [[ "$rd" == 1* ]] && note "small-T records carry 28 per-row norms for every candidate configuration and stock (round 10)" ok \
    || note "small-T per-row norms missing ($rd)" bad
  te=$(python3 -c "
import json, sys
d = json.load(open(sys.argv[1]))
ev, g = d.get('timing_evidence') or {}, d.get('small_t_gate') or {}
sh = d.get('shapes') or []
ratios = [s['T'] for s in sh if ((s.get('all_rounds') or {}).get('paired_ratio') or {}).get('m0d/stock', {}).get('median', 0) > 0]
pool = (g.get('arms') or {}).get('m0d') or {}
st = g.get('stock') or {}
ok = not ev.get('problems') and ev.get('required_T') and sorted(ratios) == sorted(ev['required_T']) and pool.get('rows') == 28 and st.get('rows') == 28
print(int(bool(ok)), 'all-round m0d/stock ratios at T', ratios, '(a consumer card has no clean rounds) | small-T pool m0d', pool.get('rows'), 'rows; stock pooled vs oracle %.2e bit %.4f' % (st.get('vs_oracle', -1), st.get('vs_oracle_bit', -1)))
" "$A/04_timing/run/stage_timing.json" 2>/dev/null || echo "0 unreadable")
  [[ "$te" == 1* ]] && note "timing evidence: ${te#1 }" ok || note "timing evidence: $te" bad
  mp=$(python3 -c "
import json, sys
d = json.load(open(sys.argv[1]))
pairs = ('m0d/stock', 'm0d_aa/m0d', 'm0d_on/m0d', 'm0d_swapped/m0d', 'm0d_off/m0d', 'm0d/m0c')
arms = ('stock', 'm0d', 'm0d_on', 'm0d_swapped', 'm0d_off', 'm0d_aa', 'm0c')
sh = d.get('shapes') or []
ok = bool(sh) and all(all(((s.get('all_rounds') or {}).get('paired_ratio') or {}).get(k, {}).get('median', 0) > 0 for k in pairs)
                      and all(((s.get('all_rounds') or {}).get('median_ns') or {}).get(a, 0) > 0 for a in arms) for s in sh)
print(int(ok), len(sh))
" "$A/04_timing/run/stage_timing.json" 2>/dev/null || echo "0 0")
  [[ "$mp" == 1* ]] && note "every mandatory arm's median and every mandatory pair's ratio at every timed T (round 11; round 13: + the M0c control and m0d/m0c)" ok \
    || note "mandatory arm / pair timing evidence missing ($mp)" bad
  ch=$(python3 -c "
import json, sys
d = json.load(open(sys.argv[1]))
c = d.get('chains') or []
kinds = sorted((x.get('T'), x.get('kind')) for x in c)
want = [(t, k) for t in (1, 8, 32, 256) for k in ('raw', 'residual')]
sc = (d.get('stock_chains') or {}).get('chains') or []
ok = kinds == want and all(x.get('pass') and (x.get('exact') or {}).get('pass') is True and (x.get('exact') or {}).get('final_identical') is True
     and 'rule_a' in x and 'rule_b' in x and x.get('synced', 0) >= 2 and x.get('queued', 0) >= 1 for x in c) \
     and sorted((x.get('T'), x.get('kind')) for x in sc) == want and not (d.get('stock_chains') or {}).get('error')
print(int(ok), len(c), len(sc), ' '.join(f\"T{x.get('T')}/{x.get('kind')}:exact{int(bool(x['exact'].get('pass')))}/A{x['rule_a'].get('max_ratio', -1):.2g}/B{x['rule_b'].get('max', -1):.2g}\" for x in c))
" "$A/06_startup/run/stage_startup.json" 2>/dev/null || echo "0 0 -")
  [[ "$ch" == 1* ]] && note "startup chains (round 13): raw + residual at T1 / T8 / T32 / T256, bit-exact gated (rules A / B and 8 stock chains reported): ${ch#1 }" ok \
    || note "startup chain records: $ch" bad
  sm=$(python3 -c "
import json, sys
d = json.load(open(sys.argv[1]))
p = [r.get('small_t') or {} for r in d.get('prepares', [])]
ran = [s for s in p if s.get('ran')]
print(len(p), len(ran), ran[0].get('pooled_rows') if ran else '-')
" "$A/02_numerics/run/stage_numerics.json" 2>/dev/null || echo "0 0 -")
  read -r smn smr smrows <<< "$sm"
  ((smn > 0 && smr > 0)) && note "numerics prepares record the module's small-T margins (report only): $smr of $smn ran the small-T sweep ($smrows pooled rows locally)" ok \
    || note "small-T margin records missing ($sm)" bad
  python3 -c "import json,sys; d=json.load(open(sys.argv[1])); sys.exit(0 if 'mandatory_soak_complete' in d else 1)" \
    "$A/03_soak/run/stage_soak.json" 2>/dev/null && note "soak records mandatory_soak_complete" ok || note "soak lacks mandatory_soak_complete" bad
  sk=$(python3 -c "
import json, sys
d = json.load(open(sys.argv[1]))
runs = d.get('runs') or []
sd = d.get('stock_determinism') or {}
ok = bool(runs) and all(r.get('bit_exact_rule') is True and r.get('synced_bits_differ') == 0 and r.get('queued_bits_differ') == 0 for r in runs) \
     and all('bits_differ' in p for p in d.get('prefill') or []) and 'bits_differ' in (d.get('mixed') or {}) \
     and len(sd.get('runs') or []) == len({r['T'] for r in runs}) and not sd.get('error')
print(int(ok), len(runs), len(sd.get('runs') or []), ' '.join(f\"T{r['T']}:{int(r['bit_repeatable'])}\" for r in sd.get('runs') or []))
" "$A/03_soak/run/stage_soak.json" 2>/dev/null || echo "0 0 0 -")
  [[ "$sk" == 1* ]] && note "soak (round 13): bit-exact rule recorded (synced / queued / mixed / prefill), stock determinism reported per T: ${sk#1 }" ok \
    || note "soak bit-exact / stock-determinism records: $sk" bad
  pk=$(python3 -c "
import json, sys
d = json.load(open(sys.argv[1]))
g = [c for c in d['cases'] if c['variant'] == 'm0d' and 'm0c_bits_identical' in c]
print(int(bool(g)), len(g), sum(1 for c in g if c['m0c_bits_identical']))
" "$A/02_numerics/run/stage_numerics.json" 2>/dev/null || echo "0 0 0")
  [[ "$pk" == 1* ]] && note "numerics (round 13, report only): M0d vs the M0c control recorded on identical inputs (cases, bit-identical): ${pk#1 }" ok \
    || note "numerics M0d vs M0c peer records missing ($pk)" bad
  [[ -f "$A/02_numerics/run/numerics_rows.pt" ]] && note "numerics raw per-row / per-expert file present" ok || note "numerics_rows.pt missing" bad
  r7=$(python3 -c "
import json, sys
d = json.load(open(sys.argv[1]))
g = [c for c in d['cases'] if c['variant'] == d['rules']['candidate']]
ok = bool(g) and all(c.get('indep_bit_equal') == 1.0 for c in g)
print(f'{len(g)} {int(ok)} {d[\"rules\"][\"candidate\"]}')
" "$A/02_numerics/run/stage_numerics.json" 2>/dev/null || echo "0 0 -")
  read -r r7n r7ok r7cand <<< "$r7"
  ((r7ok == 1)) && note "numerics: the independent reference equals the $r7cand module oracle bit for bit on all $r7n candidate cases" ok \
    || note "numerics: independent-reference identity missing or broken ($r7)" bad
  python3 -c "import json,sys; d=json.load(open(sys.argv[1])); cr=d.get('clock_rule') or {}; sys.exit(0 if cr.get('reads', 0) > 0 and 'expected_sm_mhz' in cr else 1)" \
    "$A/04_timing/run/stage_timing.json" 2>/dev/null && [[ $(wc -l < "$A/04_timing/run/timing_rounds.csv") -gt 1 ]] \
    && note "timing read NVML clocks every round (clock rule: $(python3 -c "import json,sys; d=json.load(open(sys.argv[1])); cr=d['clock_rule']; print(cr['verdict'], 'expected', cr['expected_sm_mhz'], 'MHz', d['gpu_clock_info'].get('expected_source'), '| observed modal', cr['observed_modal_sm_mhz'], 'MHz, off-clock', cr['off_clock_reads'], '/', cr['reads'])" "$A/04_timing/run/stage_timing.json"); local: reported only)" ok \
    || note "timing has no per-round NVML clock reads or no expected clock" bad
  python3 -c "import json,sys; d=json.load(open(sys.argv[1])); acc=[a for a in d.get('accumulators', []) if 'abs' in a]; sys.exit(0 if d.get('present') and len(d.get('layers', [])) == 3 and len(acc) == 12 else 1)" \
    "$A/07_realscan/run/stage_realscan.json" 2>/dev/null && note "realscan (report only) read 3 fake layers and 12 expert accumulators" ok \
    || note "realscan did not read the fake checkpoint" bad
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
LOG_D="$(mktemp /tmp/m0qual_local_D_XXXXXX.log)"
M0_BOX_LOCAL=1 bash serving/m0_20261103/box/run_m0_qual.sh --local --inject-fail timing,nsyscheck --stages 4,5,6 2>&1 | tee "$LOG_D"
rc_d=${PIPESTATUS[0]}
D="$(grep -o 'results=[^ ]*' "$LOG_D" | tail -1 | cut -d= -f2)"
echo "LOCAL_PREFLIGHT run D checks (injected timing FAIL and nsys content-check FAIL; launcher exit $rc_d, results $D):"
if [[ -n "$D" && -d "$D" ]]; then
  v=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1])).get('verdict'))" "$D/04_timing/run/stage_timing.json" 2>/dev/null)
  [[ "$v" == FAIL && "$(cat "$D/04_timing/exitcode" 2>/dev/null)" == 1 ]] && note "timing FAIL with exit 1" ok \
    || note "timing verdict $v exit $(cat "$D/04_timing/exitcode" 2>/dev/null)" bad
  for st in 04b_nsys:nsys:REPORT 05_controls:controls:PASS 06_startup:startup:PASS; do
    d="${st%%:*}"; rest="${st#*:}"; n="${rest%%:*}"; want="${rest##*:}"
    v=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1])).get('verdict'))" "$D/$d/run/stage_$n.json" 2>/dev/null)
    [[ ! -f "$D/$d.skipped" && "$v" == "$want" ]] && note "$d ran after the timing FAIL: verdict $v" ok || note "$d: skipped or verdict $v" bad
  done
  grep -q "stage nsys: NOT OK (REPORT, content NOT OK (injected" "$LOG_D" && note "launcher judged nsys NOT OK from its content check (round 9)" ok \
    || note "launcher did not judge the failed nsys content check" bad
  grep -q "M0QUAL problem: nsys: NOT OK" "$D/summary.log" && note "summary: nsys NOT OK (it reads the launcher's content check)" ok \
    || note "summary did not flag the nsys content check" bad
  grep -q "QUALIFICATION FAIL" "$D/summary.log" && note "summary: QUALIFICATION FAIL" ok || note "summary did not FAIL" bad
else
  note "no results directory for run D" bad
fi
((rc_d != 0)) && note "launcher exit $rc_d (nonzero)" ok || note "launcher exit 0 after a timing FAIL" bad
rm -rf "$CKPT"
echo "LOCAL_PREFLIGHT $([[ $bad == 0 ]] && echo OK || echo BAD) (A: $A, B: $B, D: $D$([[ "$MATRIX" == skipped ]] && echo ', C: skipped'))"
exit "$bad"
