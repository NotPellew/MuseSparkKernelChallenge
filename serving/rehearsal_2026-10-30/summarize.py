#!/usr/bin/env python3
"""Summarize rehearsal arms into report.md + summary.json and DECIDE the pre-registered rules (README.md section 4).

  python3 summarize.py <dir> --mode shard62 [--cand ourswgs] [--portcheck .../port_check.json]
  python3 summarize.py <dir> --mode det [--cand ourswgs]

Exit codes: 0 = every required input present and valid and every rule of the mode decided (whatever the verdicts);
1 = the summary is not valid: a required arm / rung / turn / repeat / pass / trace / port-check result is missing or
rejected (stored ok false, fallback layers, wrong fast-layer count, failed trace analysis) or a rule came out INVALID;
4 = valid summary, but a correctness gate failed (D2 FAIL: TTFT > 2x stock; D5 FAIL: fallback != image).
Rules, exactly as pre-registered (README section 4); the candidate is `--cand` (ourswgs: the port's default layout):
  clock  every timed arm's median SM clock >= 1700 MHz, else D1 / D2 / D3 / D6 are INVALID
  D1     cand/stock step-time ratio at c=16 and c=32: both <= 0.90 GO; either >= 0.97 NO-GO; else SMALL
  D2     cand/stock turn-0 TTFT ratio per rung: all <= 1.5 PASS; any > 2.0 FAIL; else RISK
  D3     DERIVED node cost = first-layer build + 62 x median per-layer prepare: > 600 s RISK, else OK
  D4     cand-vs-stock identical-turn fraction against stock's own repeat (shard62) / image across restarts (det)
  D5     (det) stock-vs-image identical fraction >= image's own self-agreement: PASS, else FAIL
  D6     non-forward overhead = unprofiled step - GPU busy per step; stock c=16 overhead >= 30 %: PROMOTE-OVERHEAD,
         else MOE-FIRST; plus DERIVED Amdahl bound 1 / (1 - s * (1 - 1/r)) with s = stock MoE share, r = kernel ratio
  D7     cand self-agreement (repeat / passes / restarts) lower than stock's (image's in det): NONDETERMINISM-CONFIRMED,
         else NOT-WORSE
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import analyze_trace  # noqa: E402

CLOCK_MIN_MEDIAN = 1700  # MHz
REAL_LAYERS = 62
MIN_STEPS = 5
SHARD = {"rungs": [1, 4, 16, 32], "turns": 3, "repeat": [16], "profiles": [1, 16, 32], "passes": 1}
DET = {"rungs": [4, 16], "turns": 2, "repeat": [], "profiles": [], "passes": 2}
INVALID = "INVALID"


def med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def load_arms(d):
    arms = {}
    for p in sorted(glob.glob(os.path.join(d, "*", "result.json"))):
        r = json.load(open(p))
        r["dir"] = os.path.dirname(p)
        arms[os.path.basename(r["dir"])] = r
    return arms


def clock(arm_dir):
    sm = []
    path = os.path.join(arm_dir, "smi.csv")
    if os.path.exists(path):
        for row in csv.reader(open(path)):
            try:
                sm.append(float(row[1]))
            except (ValueError, IndexError):
                pass
    return {"sm_median": med(sm), "sm_min": min(sm) if sm else None, "samples": len(sm)}


def passes_of(rungs):
    """[(pass index, c) -> rung] in run order (a rung list repeated per pass)."""
    seen, out = {}, {}
    for r in rungs:
        k = seen.get(r["c"], 0)
        seen[r["c"]] = k + 1
        out[(k, r["c"])] = r
    return out


def rung_stats(rung):
    steps, tt0, ttl = [], [], []
    for t in rung["turns"]:
        if not t["profiled"]:
            steps += [(o["wall"] - o["ttft"]) / max(1, o["verify_ct"] or 1) for o in t["outs"]]
        (tt0 if t["turn"] == 0 else ttl).extend(o["ttft"] for o in t["outs"])
    tps = [len(t["outs"]) * 220 / t["wall"] for t in rung["turns"]]
    return {"c": rung["c"], "step_ms": 1e3 * med(steps) if steps else None, "ttft0_ms": 1e3 * med(tt0) if tt0 else None,
            "ttft_later_ms": 1e3 * med(ttl) if ttl else None, "tok_s": med(tps),
            "accept": med([o["accept_len"] for t in rung["turns"] for o in t["outs"]])}


def agreement(ra, rb):
    """Turn t of a conversation is comparable only while every earlier turn matched (prompts embed outputs)."""
    same = comp = 0
    first = []
    for i in range(min(len(ra["turns"][0]["outs"]), len(rb["turns"][0]["outs"]))):
        for ta, tb in zip(ra["turns"], rb["turns"]):
            a, b = ta["outs"][i]["ids"], tb["outs"][i]["ids"]
            comp += 1
            if a == b:
                same += 1
                continue
            first.append(next((j for j in range(min(len(a), len(b))) if a[j] != b[j]), min(len(a), len(b))))
            break
    return {"identical": same, "compared": comp, "first_div_min": min(first) if first else None,
            "first_div_median": med(first)}


def pool(pairs):
    """Aggregate agreement over several rung pairs."""
    gs = [agreement(a, b) for a, b in pairs]
    same, comp = sum(g["identical"] for g in gs), sum(g["compared"] for g in gs)
    firsts = [g["first_div_min"] for g in gs if g["first_div_min"] is not None]
    return {"identical": same, "compared": comp, "frac": same / comp if comp else None,
            "first_div_min": min(firsts) if firsts else None, "n_pairs": len(gs)}


def fmt(x, f="{:.2f}"):
    return "-" if x is None else f.format(x)


def check_arm(name, r, spec, *, fast_expected):
    """Reasons a required arm is rejected (re-checked here, independent of the stored ok)."""
    errs = []
    if not r.get("ok") or r.get("rc") not in (0, None) or r.get("error"):
        errs.append(f"{name}: stored ok={r.get('ok')} rc={r.get('rc')} error={r.get('error')}")
    nf, nb = r.get("n_fast", 0), r.get("n_fallback", 0)
    if fast_expected:
        exp = r.get("expected_layers")
        if exp is None or nf != exp:
            errs.append(f"{name}: fast path on {nf} of {exp} layers")
        if nb:
            errs.append(f"{name}: {nb} fallback layer(s)")
        if r.get("fast_layouts") != ["wgs"] and name.split(".")[0] == "ourswgs":
            errs.append(f"{name}: fast layouts {r.get('fast_layouts')}")
    elif nf or nb:
        errs.append(f"{name}: stock-type arm has fast {nf} / fallback {nb}")
    ps = passes_of(r.get("rungs", []))
    for k in range(spec["passes"]):
        for c in spec["rungs"]:
            rr = ps.get((k, c))
            if rr is None:
                errs.append(f"{name}: missing rung c={c} pass {k}")
            elif len(rr["turns"]) != spec["turns"] or any(len(t["outs"]) != c or any(o["n"] != 220 for o in t["outs"])
                                                          for t in rr["turns"]):
                errs.append(f"{name}: incomplete rung c={c} pass {k}")
    if sorted(x["c"] for x in r.get("repeat", [])) != sorted(spec["repeat"]):
        errs.append(f"{name}: repeat rungs {[x['c'] for x in r.get('repeat', [])]} != {spec['repeat']}")
    return errs


def profile(r, name, c):
    pid = f"{name}_p0_c{c}"
    files = (r.get("traces") or {}).get(pid) or []
    if len(files) != 1:
        return None, f"{name}: {len(files)} traces for c={c} (want 1)"
    try:
        s = analyze_trace.analyze(files[0])
    except BaseException as exc:  # noqa: BLE001
        return None, f"{name}: trace c={c} analysis failed: {exc}"
    if s["steps"] < MIN_STEPS:
        return None, f"{name}: trace c={c} has {s['steps']} steps"
    return s, None


def d1(r16, r32):
    if r16 is None or r32 is None:
        return INVALID
    if r16 <= 0.90 and r32 <= 0.90:
        return "GO"
    if r16 >= 0.97 or r32 >= 0.97:
        return "NO-GO"
    return "SMALL"


def d2(ratios):
    if not ratios or any(x is None for x in ratios):
        return INVALID
    if any(x > 2.0 for x in ratios):
        return "FAIL"
    return "PASS" if all(x <= 1.5 for x in ratios) else "RISK"


def d3(build_s, total_s, layers=REAL_LAYERS):
    if not build_s or len(build_s) != len(total_s):
        return INVALID, None
    per = med([t - b for b, t in zip(build_s, total_s)])
    cost = build_s[0] + layers * per
    return ("RISK" if cost > 600 else "OK"), cost


def d4(self_frac, cand_frac):
    if self_frac is None or cand_frac is None:
        return INVALID
    if self_frac == 1.0:
        return "MATCH" if cand_frac == 1.0 else "TOLERANCE-DECIDES"
    return "STOCK-NONDETERMINISTIC/" + ("OK-RELATIVE" if cand_frac >= self_frac else "BELOW-STOCK")


def d5(stock_vs_image, image_self):
    if stock_vs_image is None or image_self is None:
        return INVALID
    return "PASS" if stock_vs_image >= image_self else "FAIL"


def d6(overhead_share):
    if overhead_share is None:
        return INVALID
    return "PROMOTE-OVERHEAD" if overhead_share >= 0.30 else "MOE-FIRST"


def d7(cand_self, ref_self):
    if cand_self is None or ref_self is None:
        return INVALID
    return "NONDETERMINISM-CONFIRMED" if cand_self < ref_self else "NOT-WORSE"


def amdahl(share, r):
    if share is None or not r:
        return None
    return 1.0 / (1.0 - share * (1.0 - 1.0 / r))


def summarize_shard62(arms, cand, portcheck, errs, D, lines):
    for need in ("stock", cand):
        if need not in arms:
            errs.append(f"missing arm {need}")
    if portcheck is None or not os.path.exists(portcheck):
        errs.append(f"missing port-check result {portcheck}")
    else:
        pc = json.load(open(portcheck))
        rows = [x for x in pc.get("results", []) if "marlin_T" in x]
        if pc.get("bad", 1) != 0 or not pc.get("h200"):
            errs.append(f"port check bad={pc.get('bad')} h200={pc.get('h200')}")
        if len(rows) < 8 or any("marlin_error" in x for x in pc.get("results", [])):
            errs.append(f"port check: {len(rows)} Marlin comparison rows (want 8), errors present")
    if errs:
        return
    st, ca = arms["stock"], arms[cand]
    for n, r, fast in (("stock", st, False), (cand, ca, True)):
        errs += check_arm(n, r, SHARD, fast_expected=fast)
    if errs:
        return
    ck = {n: clock(arms[n]["dir"]) for n in ("stock", cand)}
    clock_ok = all((v["sm_median"] or 0) >= CLOCK_MIN_MEDIAN for v in ck.values())
    D["clock"] = {"verdict": "PASS" if clock_ok else "FAIL", **{n: v for n, v in ck.items()}}
    S = {n: {x["c"]: rung_stats(x) for x in arms[n]["rungs"]} for n in ("stock", cand)}
    ratio = {c: (S[cand][c]["step_ms"] / S["stock"][c]["step_ms"]) if S["stock"][c]["step_ms"] else None for c in SHARD["rungs"]}
    tratio = {c: (S[cand][c]["ttft0_ms"] / S["stock"][c]["ttft0_ms"]) if S["stock"][c]["ttft0_ms"] else None for c in SHARD["rungs"]}
    D["D1"] = {"verdict": d1(ratio[16], ratio[32]) if clock_ok else INVALID, "step_ratio": ratio}
    D["D2"] = {"verdict": d2(list(tratio.values())) if clock_ok else INVALID, "ttft0_ratio": tratio}
    v3, cost = d3(ca.get("fast_build_s", []), ca.get("fast_total_s", []))
    D["D3"] = {"verdict": v3 if clock_ok else INVALID, "node_cost_s_derived": cost,
               "startup_s": {n: arms[n].get("startup_s") for n in ("stock", cand)},
               "startup_phases": {n: arms[n].get("startup_phases") for n in ("stock", cand)},
               "prewarm_s": {n: arms[n].get("prewarm_s") for n in ("stock", cand)},
               "copies_gib_per_layer": med(ca.get("fast_copies_gib", []))}
    stock_self = pool([(st["rungs"][[x["c"] for x in st["rungs"]].index(16)], st["repeat"][0])])
    cand_self = pool([(ca["rungs"][[x["c"] for x in ca["rungs"]].index(16)], ca["repeat"][0])])
    cvs = pool([(passes_of(ca["rungs"])[(0, c)], passes_of(st["rungs"])[(0, c)]) for c in SHARD["rungs"]])
    D["D4"] = {"verdict": d4(stock_self["frac"], cvs["frac"]), "stock_self": stock_self, "cand_vs_stock": cvs}
    D["D7"] = {"verdict": d7(cand_self["frac"], stock_self["frac"]), "cand_self": cand_self, "stock_self": stock_self}
    prof = {}
    for n in ("stock", cand):
        for c in SHARD["profiles"]:
            s, e = profile(arms[n], n, c)
            if e:
                errs.append(e)
            prof[(n, c)] = s
    for (n, c), s in prof.items():
        if s is not None:
            stp = S[n][c]["step_ms"]
            s["non_forward_ms"] = stp - s["busy_us_median"] / 1e3 if stp else None
            s["non_forward_share"] = s["non_forward_ms"] / stp if stp else None
            s["moe_share_unprofiled"] = s["bucket_us_median"]["moe"] / 1e3 / stp if stp else None
    p16 = prof.get(("stock", 16))
    bound = {}
    for c in (16, 32):
        ps, pc_ = prof.get(("stock", c)), prof.get((cand, c))
        if ps and pc_ and pc_["bucket_us_median"]["moe"] > 0:
            r = ps["bucket_us_median"]["moe"] / pc_["bucket_us_median"]["moe"]
            bound[c] = {"stock_moe_share": ps["moe_share_unprofiled"], "kernel_ratio": r,
                        "max_gain_derived": amdahl(ps["moe_share_unprofiled"], r)}
    D["D6"] = {"verdict": d6(p16["non_forward_share"] if p16 else None) if clock_ok and not any("trace" in e for e in errs) else INVALID,
               "stock_c16_non_forward_share": p16["non_forward_share"] if p16 else None, "amdahl": bound,
               "profiles": {f"{n}.c{c}": s for (n, c), s in prof.items()}}
    lines += ["## Per rung (unprofiled turns; MEASURED)", "", "| c | stock step ms | cand step ms | ratio | stock TTFT0 ms | cand TTFT0 ms | ratio | accept |",
              "|---|---|---|---|---|---|---|---|"]
    for c in SHARD["rungs"]:
        a, b = S["stock"][c], S[cand][c]
        lines.append(f"| {c} | {a['step_ms']:.2f} | {b['step_ms']:.2f} | {ratio[c]:.3f} | {a['ttft0_ms']:.0f} | {b['ttft0_ms']:.0f} | {tratio[c]:.2f} | {b['accept']} |")
    ph = ["shard_read_s", "weight_load_s", "fast_moe_prepare_s", "draft_load_s", "prefill_capture_s", "verify_capture_s", "draft_capture_s"]
    lines += ["", "## Startup (s; informational, D3 uses the port's own build / prepare; shard_read depends on the page cache,"
              " see prewarm)", "", "| arm | prewarm | healthy after | " + " | ".join(ph) + " |", "|---|---|---|" + "---|" * len(ph)]
    for n in ("stock", cand):
        p_ = arms[n].get("startup_phases") or {}
        lines.append(f"| {n} | {fmt(arms[n].get('prewarm_s'), '{:.0f}')} | {fmt(arms[n].get('startup_s'), '{:.0f}')} | "
                     + " | ".join(fmt(p_.get(k), "{:.1f}") for k in ph) + " |")
    keys = ["moe", "attention", "lm_head", "target_gemm", "target_other", "drafter", "select", "accept", "memcpy", "unattributed", "idle"]
    lines += ["", "## Step split (torch profiler; heuristic buckets, audit top kernels in summary.json)", "",
              "| arm c | " + " | ".join(keys) + " | non-forward (unprofiled step - busy) |", "|---|" + "---|" * (len(keys) + 1)]
    for (n, c), s in prof.items():
        if s:
            lines.append(f"| {n} c={c} | " + " | ".join(f"{100 * s['bucket_share'][k]:.1f}%" for k in keys)
                         + f" | {s['non_forward_ms']:.2f} ms ({100 * s['non_forward_share']:.0f} %) |")


def summarize_det(arms, cand, errs, D, lines):
    names = [f"{a}.{s}" for a in ("image", "stock", cand) for s in ("s0", "s1")]
    for n in names:
        if n not in arms:
            errs.append(f"missing arm {n}")
    if errs:
        return
    for n in names:
        errs += check_arm(n, arms[n], DET, fast_expected=n.startswith(cand))
    if errs:
        return
    P = {n: passes_of(arms[n]["rungs"]) for n in names}

    def self_pairs(a):
        out = [(P[f"{a}.{s}"][(0, c)], P[f"{a}.{s}"][(1, c)]) for s in ("s0", "s1") for c in DET["rungs"]]
        out += [(P[f"{a}.s0"][(k, c)], P[f"{a}.s1"][(k, c)]) for k in (0, 1) for c in DET["rungs"]]
        return out

    def cross(a, b):
        return [(P[f"{a}.{s}"][(k, c)], P[f"{b}.{t}"][(k, c)]) for s in ("s0", "s1") for t in ("s0", "s1")
                for k in (0, 1) for c in DET["rungs"]]
    img_self, cand_self = pool(self_pairs("image")), pool(self_pairs(cand))
    stock_img, cand_img = pool(cross("stock", "image")), pool(cross(cand, "image"))
    D["D4"] = {"verdict": d4(img_self["frac"], cand_img["frac"]), "image_self": img_self, "cand_vs_image": cand_img}
    D["D5"] = {"verdict": d5(stock_img["frac"], img_self["frac"]), "stock_vs_image": stock_img, "image_self": img_self}
    D["D7"] = {"verdict": d7(cand_self["frac"], img_self["frac"]), "cand_self": cand_self, "image_self": img_self}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--mode", required=True, choices=("shard62", "det"))
    ap.add_argument("--cand", default="ourswgs")
    ap.add_argument("--portcheck", default=None)
    a = ap.parse_args(argv)
    arms = load_arms(a.dir) if os.path.isdir(a.dir) else {}
    errs, D = [], {}
    lines = [f"# Serving rehearsal summary ({a.mode}): {a.dir}", "",
             f"Candidate arm: {a.cand}. MEASURED unless marked DERIVED. Rules: README.md section 4 (decided below).", ""]
    if a.mode == "shard62":
        summarize_shard62(arms, a.cand, a.portcheck, errs, D, lines)
        rules = ["clock", "D1", "D2", "D3", "D4", "D6", "D7"]
    else:
        summarize_det(arms, a.cand, errs, D, lines)
        rules = ["D4", "D5", "D7"]
    for k in rules:
        D.setdefault(k, {"verdict": INVALID})
    lines += ["", "## Decisions", "", "| rule | verdict |", "|---|---|"]
    lines += [f"| {k} | {D[k]['verdict']} |" for k in rules]
    if errs:
        lines += ["", "## Summary INVALID: rejected / missing inputs", ""] + [f"- {e}" for e in errs]
    # a clock FAIL already turns D1 / D2 / D3 / D6 INVALID
    invalid = bool(errs) or any(D[k]["verdict"] == INVALID for k in rules) or D.get("clock", {}).get("verdict") == "FAIL"
    gate_fail = any(D.get(k, {}).get("verdict") == "FAIL" for k in ("D2", "D5"))
    rc = 1 if invalid else 4 if gate_fail else 0
    lines += ["", f"SUMMARY_RC {rc} ({'INVALID' if rc == 1 else 'GATE FAILED' if rc == 4 else 'VALID'})"]
    os.makedirs(a.dir, exist_ok=True)
    with open(os.path.join(a.dir, f"report_{a.mode}.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    with open(os.path.join(a.dir, f"summary_{a.mode}.json"), "w") as fh:
        json.dump({"rc": rc, "errors": errs, "decisions": D}, fh, indent=1, default=str)
    print("\n".join(lines))
    return rc


if __name__ == "__main__":
    sys.exit(main())
