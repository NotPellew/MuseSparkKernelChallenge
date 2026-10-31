#!/usr/bin/env python3
"""D1 window-B gate triage (KernelLab, 2026-10-31). Reads RAW window-B result files, prints one verdict per
pre-registered gate (windowB_spec_2026-10-31.md, windowB_results_plan_merged_2026-10-31.md D1). Every number printed is
read or computed here; nothing is typed in. Gates are applied as pre-registered, never changed after the fact.

  python3 dev/research/kernellab_tools/d1_triage.py [--json OUT]       (run from the repo root)

Sources: h200/results/{s10v_def_ab, s10_on_gate, s10_off_gate, s10_skew, windowB_2026-10-31, windowB2_2026-10-31,
power_cap_b, ft1, ft2, floors_b}. B1.1 re-runs merge_ab.py + abstat.py v2.1 on the raw blocks and asserts the result
equals the stored verdict.json. P4 re-runs the frozen p4_validity.py. FT-1 gates are the ONE derived input (T3's
builder gates.json / gates_implied_basis.json); they are labelled as such.
"""
import argparse, glob, hashlib, json, math, os, re, statistics as st, subprocess, sys, tempfile

R = "h200/results"
OUT = {"tool": "d1_triage.py", "gates": {}}


def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()


def rd(p):
    return open(p, errors="replace").read()


def gate(name, verdict, **kw):
    OUT["gates"][name] = dict(verdict=verdict, **kw)
    print(f"\n## {name}: {verdict}")
    for k, v in kw.items():
        print(f"  {k}: {v}")


# ---------------------------------------------------------------- integrity: job rc + tool md5s
rcs = re.findall(r"job (\S+) rc=(\d+)", rd(f"{R}/windowB_2026-10-31/watch_combined.log"))
bad = [(j, int(r)) for j, r in rcs if r != "0"]
tools = {p: md5(p) for p in ["dev/tools/abstat.py", "problems/decode_layer/rebase/lab/merge_ab.py",
                              "dev/research/timing_table/tools/p4_validity.py",
                              "problems/decode_layer/stack/stack10/cand_stack10.py",
                              "problems/decode_layer/np2rr_v2b/cand_v2bw4.py"]}
gate("INTEGRITY jobs", "OK" if len(rcs) == 39 and len(bad) <= 1 else "CHECK",
     jobs=len(rcs), rc0=sum(r == "0" for _, r in rcs), nonzero=bad, md5=tools)

# ---------------------------------------------------------------- clock gate per group
cg = {}
for f in [f"{R}/windowB_2026-10-31/clock_gate.txt", f"{R}/windowB2_2026-10-31/clock_gate.txt"]:
    for line in rd(f).splitlines():
        m = re.search(r"(CLOCK_GATE \w+).*target sm=(\d+).*idle: \d+ reads, sm (\d+)-(\d+) MHz.*loaded: \d+ reads, sm (\d+)-(\d+)", line)
        if m:
            cg[f.split("/")[2] + " " + line[:25]] = dict(result=m.group(1), target=int(m.group(2)),
                                                         idle=f"{m.group(3)}-{m.group(4)}", loaded=f"{m.group(5)}-{m.group(6)}")
gate("CLOCK GATE", "FAIL (all reads)" if all("FAIL" in v["result"] for v in cg.values()) else "MIXED", reads=cg,
     consequence="part 2 ran ungated; P4 per-job validity decides timing (pre-registered 31h)")

# ---------------------------------------------------------------- B1.1
d = f"{R}/s10v_def_ab"
with tempfile.TemporaryDirectory() as td:
    ab = subprocess.run([sys.executable, "problems/decode_layer/rebase/lab/merge_ab.py", f"{d}/ab", f"{d}/aa"],
                        check=True, capture_output=True, text=True).stdout
    open(f"{td}/ab.json", "w").write(ab)
    subprocess.run([sys.executable, "dev/tools/abstat.py", f"{td}/ab.json", "--json", f"{td}/v.json"],
                   check=True, capture_output=True, text=True)
    v = json.load(open(f"{td}/v.json"))
stored = json.load(open(f"{d}/verdict.json"))
same = all(abs(v[k] - stored[k]) < 1e-12 for k in ("geo", "geo_corr")) and v["regressions"] == stored["regressions"] \
    and v["verdict"] == stored["verdict"]
metas = [json.load(open(f))["_meta"] for f in sorted(glob.glob(f"{d}/ab/block_*.json"))]
lo, hi = v["ci_corr"]
agg_ok = hi < 0.99          # win must clear the 1 % decode band at the CI end nearest 1
per = {}
for s, x in v["shapes"].items():
    per[s] = f"{x['ratio_corr']:.4f} [{x['ci_corr'][0]:.4f}, {x['ci_corr'][1]:.4f}] p={x['p']:.2g} {x['verdict']} (v1 {x['verdict_v1']})"
d32s = [s for s in v["shapes"] if "batch 32" in s and "sliding" in s and "q_len" not in s][0]


def by_order(sub):
    res = {}
    for f in sorted(glob.glob(f"{d}/{sub}/block_*.json"), key=lambda f: int(re.search(r"(\d+)\.json", f).group(1))):
        b = json.load(open(f))
        a, bb = b[d32s]["A"], b[d32s]["B"]
        r = st.median(bb[i] / a[i] for i in range(min(len(a), len(bb)))) - 1
        res.setdefault(b["_meta"]["order"], []).append(100 * r)
    return res


ab_o, aa_o = by_order("ab"), by_order("aa")
gate("B1.1 stack10 vs v2bw4 (abstat v2.1)",
     "FAIL (gate: per-shape REAL LOSS -> no submit, Yannic decides)" if v["regressions"] else
     ("PASS" if agg_ok else "FAIL (aggregate CI)"),
     A=metas[0]["A"], B=metas[0]["B"], blocks=len(metas), reps=metas[0].get("reps"),
     rerun_equals_stored_verdict=same,
     aggregate=f"geo {v['geo']:.4f}, A/A-corrected {v['geo_corr']:.5f} [{lo:.5f}, {hi:.5f}] p={v['p_corr']:.2g} "
               f"-> win {100 * (1 - v['geo_corr']):.2f} %, CI end {100 * (1 - hi):.2f} % {'>' if agg_ok else '<='} 1 % band: "
               f"{'PASS' if agg_ok else 'FAIL'}; A/A geo {v['aa']['geo']:.5f}",
     abstat_verdict=v["verdict"], regressions_holm=v["regressions"], regressions_v1=v["regressions_v1"],
     per_shape=per,
     d32_sliding_paired_per_rep_pct={"ab_arm": {k: [round(x, 2) for x in xs] for k, xs in ab_o.items()},
                                     "aa_arm": {k: [round(x, 2) for x in xs] for k, xs in aa_o.items()},
                                     "ab_mean_AB": round(st.mean(ab_o["AB"]), 2), "ab_mean_BA": round(st.mean(ab_o["BA"]), 2),
                                     "aa_mean_AB": round(st.mean(aa_o["AB"]), 2), "aa_mean_BA": round(st.mean(aa_o["BA"]), 2)},
     note="P4 not evaluable for this job (no smi log in s10v_def_ab); interleaved A/B, so the clock enters both sides")

# ---------------------------------------------------------------- B1.2
b12 = {}
need = {"gate.log": "GATE ALL OK", "soak.log": "SOAK ALL OK", "soak_change.log": "CHANGE SOAK ALL OK",
        "judge_b2b.log": "JUDGE SOAK b2b ALL OK", "judge_sync.log": "JUDGE SOAK sync ALL OK",
        "b2b_v1f.log": "JUDGE SOAK b2b ALL OK"}
ok12 = True
for st_ in ("on", "off"):
    dd = f"{R}/s10_{st_}_gate"
    row = {}
    for f, pat in need.items():
        t = rd(f"{dd}/{f}") if os.path.exists(f"{dd}/{f}") else ""
        row[f] = "OK" if pat in t else "MISSING"
        ok12 &= pat in t
    for f in sorted(glob.glob(f"{dd}/san_sync_*.log")):
        m = re.findall(r"ERROR SUMMARY: (\d+) error", rd(f))
        row[os.path.basename(f)] = f"{m[-1] if m else '?'} errors"
        ok12 &= bool(m) and m[-1] == "0"
    b12[f"O1 {st_}"] = row
gate("B1.2 stack10 gate/soak/judge/synccheck", "PASS" if ok12 else "FAIL", **b12)

# ---------------------------------------------------------------- B1.3
sk = f"{R}/s10_skew"
sm = [int(x) for x in re.findall(r"\((?:TINY2|MID)\): .*?shared memory (\d+) B", rd(f"{sk}/smem.log"))]
cmp_ = rd(f"{sk}/cases_compare.log")
fails, case = [], None
for line in cmp_.splitlines():
    if line.startswith("==="):
        case = line.split(":")[0][4:]
    elif line.strip().startswith("FAIL"):
        kind = "output bits" if "outputs differ" in line else "router row (ids+weight bits)"
        fails.append(f"{case}: {line.strip()[4:].strip().split(':')[0]} [{kind}]")
summ = re.search(r"SKEW10 SUMMARY: (.*)", cmp_)
mc = rd(f"{sk}/san_memcheck.log")
mce = re.findall(r"ERROR SUMMARY: (\d+) error", mc)
mc_kind = sorted(set(re.findall(r"Program hit (\S+).*?on CUDA API call to (\w+)", mc)))
# known Triton 3.8.0 loadBinary probe (cuFuncSetAttribute INVALID_VALUE, host frame loadBinary in cuda_utils): whitelisted
# by T3 0215 / KernelLab 31q; anything else is a real error
blocks_ = re.split(r"(?m)^========= Program hit ", mc)[1:]
api_known = sum(1 for b_ in blocks_ if b_.startswith("CUDA_ERROR_INVALID_VALUE") and "cuFuncSetAttribute" in b_.split("\n")[0]
                and "loadBinary" in b_ and "cuda_utils" in b_)
api_other = len(blocks_) - api_known
mem_access = len(re.findall(r"Invalid (?:__global__|__shared__|__local__)", mc))
traps = sum(len(re.findall(r"__trap|unspecified launch failure|illegal instruction", rd(f)))
            for f in glob.glob(f"{sk}/*.log"))
chk_false = len(re.findall(r"chk False", cmp_))
smem_ok = sm and all(x == 147328 for x in sm)
gate("B1.3 stack10 skew / numerics",
     "STOP (smem)" if not smem_ok else ("FAIL (pre-registered bit-identity rule)" if fails else "PASS"),
     smem_launches=f"{len(sm)} TINY2/MID launches, values {sorted(set(sm))} (want 147328): {'OK' if smem_ok else 'STOP'}",
     summary=summ.group(1) if summ else "missing", fail_lines=fails,
     reference_check_false=chk_false,
     memcheck=f"ERROR SUMMARY {mce} (literal pre-reg '0 errors': {'PASS' if mce == ['0'] else 'FAIL'}); "
              f"API-call errors {mc_kind}, of which known Triton loadBinary probe {api_known}, other {api_other}; "
              f"device memory errors {mem_access} -> memory-only reading: {'PASS' if mem_access == 0 and api_other == 0 else 'FAIL'}",
     trap_or_launch_failure_hits=traps,
     reading="KernelLab: bit-identity comparator vs fp32-atomic-order nondeterminism; K=30 rate test (prereg v3) decides")

# ---------------------------------------------------------------- P4
pj = os.path.join(tempfile.gettempdir(), "d1_p4.json")
subprocess.run([sys.executable, "dev/research/timing_table/tools/p4_validity.py", f"{R}/ft1", f"{R}/ft2", f"{R}/floors_b",
                "--json", pj], capture_output=True, text=True)
p4 = json.load(open(pj))["logs"]
cnt = {}
for l in p4:
    cnt[l["verdict"]] = cnt.get(l["verdict"], 0) + 1
gate("P4 clock validity (timing logs)", f"{cnt}",
     invalid_or_insufficient=[f"{l['file']}: {l['verdict']} {l['reason']}" for l in p4 if l["verdict"] != "VALID"])

# ---------------------------------------------------------------- J2 Q1
w = json.load(open(f"{R}/power_cap_b/waitbench_h200.json"))["summary"]
tw, th, no = w["trywait"], w["trywait_h"], w["none"]
d_tw, d_th = tw["W_med"] - no["W_med"], th["W_med"] - no["W_med"]
c1, c2, c3 = d_tw >= 3 * d_th, d_tw >= 2.0, tw["W_min"] > no["W_max"]
gate("J2 Q1 (try_wait hint saves power?)", "POSITIVE" if (c1 and c2 and c3) else "NOT POSITIVE (lead closed)",
     trywait_minus_none_W=round(d_tw, 3), trywait_h_minus_none_W=round(d_th, 3),
     rule_3x=c1, rule_ge_2W=c2, rule_Wmin_gt_noneWmax=f"{c3} ({tw['W_min']:.2f} > {no['W_max']:.2f})")

# ---------------------------------------------------------------- FT-1 (derived input)
gp = "dev/research/windowB_results_2026-10-31"
g = json.load(open(f"{gp}/gates.json"))
gi = json.load(open(f"{gp}/gates_implied_basis.json"))
tab = {}
for r in g:
    t = r["table"].split("__")[0]
    e = tab.setdefault(t, {"rows": 0, "floor_sum FAIL": 0, "nsys SPLIT DISTORTED": 0})
    e["rows"] += 1
    e["floor_sum FAIL"] += r["gate_floor_sum"] != "PASS"
    e["nsys SPLIT DISTORTED"] += r["gate_nsys_vs_p1"] != "OK"
imp = {"rows": len(gi), "FAIL": sum(x["gate"] != "PASS" for x in gi)}
gate("FT-1 floor-sum / nsys-vs-P1 (from builder gates.json, DERIVED not raw)",
     "floor-sum PASS on implied basis" if imp["FAIL"] == 0 else "floor-sum FAIL", per_table=tab, implied_basis=imp,
     note="no stack10 submit consequence; describes the floors tables only")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    a = ap.parse_args()
    if a.json:
        json.dump(OUT, open(a.json, "w"), indent=1, default=str)
