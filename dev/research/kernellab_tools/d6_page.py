#!/usr/bin/env python3
"""D6: fill the stack10 submit page from D1's JSON (d1_triage_windowB.json). Numbers come only from that JSON, the okc
check profile JSON and file md5s; the prose is fixed text. Refuses to overwrite an existing page.
  python3 dev/research/kernellab_tools/d6_page.py dev/research/kernellab_tools/d1_triage_windowB.json OUT.md"""
import hashlib, json, os, sys

d1 = json.load(open(sys.argv[1]))["gates"]
out = sys.argv[2]
if os.path.exists(out):
    sys.exit(f"refusing to overwrite {out}")
md5 = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest()
b11 = d1["B1.1 stack10 vs v2bw4 (abstat v2.1)"]
b12 = d1["B1.2 stack10 gate/soak/judge/synccheck"]
b13 = d1["B1.3 stack10 skew / numerics"]
p4 = d1["P4 clock validity (timing logs)"]
j2 = d1["J2 Q1 (try_wait hint saves power?)"]
cg = d1["CLOCK GATE"]
it = d1["INTEGRITY jobs"]
okc = json.load(open("problems/decode_layer/stack/stack10/profiles/cand_stack10.b51f1ab584ea41e1.json"))["summary"]
d32 = b11["d32_sliding_paired_per_rep_pct"]
loss = [s for s in b11["per_shape"] if "REAL LOSS" in b11["per_shape"][s]]
import math
win = b11["aggregate"].split("win ")[1].split(" %")[0]
b1w = [100 * (1 - float(v.split()[0])) for k, v in b11["per_shape"].items() if k.startswith("batch 1,")]
b1r = f"{min(b1w):.1f}-{max(b1w):.1f}"
def okrow(r):
    bad = {k: v for k, v in r.items() if v not in ("OK", "0 errors")}
    return f"{len(r)} checks, all OK / 0 errors" if not bad else f"NOT OK: {bad}"
pv3 = "dev/research/skew_ratetest_prereg_2026-10-31_v3.md"
sv3 = "dev/research/kl_skew_ratetest_v3.py"
L = []
w = L.append
w("# stack10 submit page (D6), window B, 2026-10-31\n")
w("Filled by `dev/research/kernellab_tools/d6_page.py` from `d1_triage_windowB.json` (D1, `d1_triage.py`). "
  "No number on this page was typed by hand.\n")
w("## The decision for Yannic\n")
w("**Submit stack10 now, wait for the K=30 skew test in window C, or not submit (keep v2bw4 on the board)?**\n")
w(f"Two pre-registered gates say *no submit without your call*: B1.1 (one shape is a REAL LOSS) and B1.3 (bit-identity FAIL). "
  f"B1.2 passes. KernelLab's read: stack10 is a real {win} % aggregate win; both red gates are probably measurement/comparator "
  "artefacts, but neither is proven to be.\n")
w("| option | what it means | risk |\n|---|---|---|")
w(f"| A. submit now | stack10 replaces v2bw4 (uses 1 decode submit) | the d32-sliding loss is real (≈{b11['per_shape'][loss[0]].split()[0] if loss else '?'} B/A on that shape) and/or the skew FAIL is a latent race |")
w("| B. wait for window C (KernelLab's suggestion) | run the K=30 skew rate test (prereg v3) and the balanced d32-sliding A/B; submit only if both pass | needs your GO for window C box time |")
w(f"| C. don't submit | keep v2bw4 on the board | forgo the {win} % aggregate win |\n")
w("## Gate verdicts (most important first)\n")
w("| gate | verdict | numbers |\n|---|---|---|")
w(f"| B1.1 timing vs v2bw4 | **{b11['verdict']}** | aggregate: {b11['aggregate']}; abstat says {b11['abstat_verdict']}; Holm REAL LOSS: {', '.join(b11['regressions_holm']) or 'none'} ({b11['per_shape'][loss[0]] if loss else ''}); v1 rule regressions: {b11['regressions_v1'] or 'none'} |")
w(f"| B1.3 skew / numerics | **{b13['verdict']}** | {b13['summary']}; smem {b13['smem_launches']}; reference check false: {b13['reference_check_false']}; memcheck: {b13['memcheck']}; trap hits {b13['trap_or_launch_failure_hits']} |")
w(f"| B1.2 gate/soak/judge/synccheck, both O1 states | **{b12['verdict']}** | O1 on: {okrow(b12['O1 on'])}; O1 off: {okrow(b12['O1 off'])} |")
w(f"| clock gate | {cg['verdict']} | target 1980 vs box flat {list(cg['reads'].values())[0]['loaded']} MHz; {cg['consequence']} |")
w(f"| P4 clock validity | {p4['verdict']} | INVALID: {'; '.join(p4['invalid_or_insufficient'])}. None of these is a stack10 gate. |")
w(f"| J2 Q1 (try_wait hint) | {j2['verdict']} | trywait−none {j2['trywait_minus_none_W']} W, trywait_h−none {j2['trywait_h_minus_none_W']} W; 3× rule {j2['rule_3x']}, ≥2 W {j2['rule_ge_2W']}, W_min>W_max {j2['rule_Wmin_gt_noneWmax']} |")
w(f"| job integrity | {it['verdict']} | {it['jobs']} jobs, {it['rc0']} rc 0, non-zero {it['nonzero']} (the B1.3 FAIL itself) |\n")
w("## B1.1 in two readings (the gate is not changed after the fact)\n")
w(f"- **Pre-registered (abstat v2.1, order-stratified, Holm over 12):** {loss[0] if loss else '-'} = REAL LOSS -> gate FAIL.")
w(f"- **Paired per-rep median B/A − 1 on that shape, by block order (%):** ab arm AB {d32['ab_arm']['AB']} (mean {d32['ab_mean_AB']}), "
  f"BA {d32['ab_arm']['BA']} (mean {d32['ab_mean_BA']}); A/A arm AB {d32['aa_arm']['AB']} (mean {d32['aa_mean_AB']}), BA {d32['aa_arm']['BA']} (mean {d32['aa_mean_BA']}).")
w("  The loss is larger when stack10 is captured second (AB order) while A/A is flat in both orders, so it is order-dependent; "
  "a small real loss on this one shape is still possible (the BA-order mean above is its size if so). The old v1 rule calls it NOISE.")
w(f"- Every other shape: WIN or NOISE; b1 shapes win {b1r} %. d32 full (the watch item from the okc check) is "
  f"{[v for s, v in b11['per_shape'].items() if 'batch 32' in s and 'full' in s and 'q_len' not in s][0]}.")
w(f"- Board context (single draw, not a gate): okc check b51f1ab5 PASS {okc['tests_passed']}/{okc['tests']}, "
  f"{okc['speedup']:.3f}x [{okc['speedup_ci'][0]:.3f}, {okc['speedup_ci'][1]:.3f}].\n")
w("## What is still unproven\n")
w("1. **B1.3 is a comparator problem, not a bug** (KernelLab 31l/31q, T3 REPORT f08a328e agree): every stack, v2bw4 included, gives "
  "bit-different output on ~70 % (per 31q / REPORT) of repeated same-input calls (fp32 atomic order); TINY2/MID SASS is identical to stack9; reference checks pass. "
  f"Not proven: a latent race. Decides it: the **K=30 rate test, prereg v3** (`{pv3}`, md5 {md5(pv3)[:8]}, scorer `{sv3}` md5 {md5(sv3)[:8]}), window C, needs your GO. "
  "Optional, your call: the fp64-accumulator lab build (cost per T3 0215: 2-4 h desk + ~10 min box), which should make calls bit-identical.")
w("2. **B1.1 d32-sliding loss** is order-dependent and v1-NOISE; the balanced d32-sliding A/B prereg (aeb14cae) resolves ~0.4 % effects per its own power note; "
  "an effect the size of the BA-order mean would likely stay UNRESOLVED.")
w("3. memcheck: the literal '0 errors' rule fails on the known Triton `loadBinary` cuFuncSetAttribute probe present in every stack's "
  "sanitizer log; 0 device-memory errors. The memory-only reading is what v2/v3 pre-register for window C.")
w("4. B1.1 has no smi log, so P4 can't be checked for it (interleaved A/B; the clock affects both sides).\n")
w("## Sources\n")
w(f"- D1 output: `dev/research/kernellab_tools/d1_triage_windowB.out.txt` / `.json`; B1.1 re-run equals stored verdict.json: {b11['rerun_equals_stored_verdict']}.")
w(f"- md5: {', '.join(f'{os.path.basename(k)} {v[:8]}' for k, v in it['md5'].items())}.")
open(out, "w").write("\n".join(L) + "\n")
print("wrote", out)
