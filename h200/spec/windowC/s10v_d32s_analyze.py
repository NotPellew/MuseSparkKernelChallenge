#!/usr/bin/env python3
"""Pre-registered reading of the balanced d32-sliding A/B (window C optional group wc-s10v-d32s-bal). Rules: h200/spec/windowC/s10v_d32s_README.md.

  python3 s10v_d32s_analyze.py OUT_DIR [--json OUT.json]        # OUT_DIR holds ab/block_<i>.json and aa/block_<i>.json (ab_block_d32s.py output)
  python3 s10v_d32s_analyze.py --selftest                        # synthetic blocks: each verdict, INVALID cases, and a SIMULATED power / false-alarm table

Per block: r = median over reps of (B/A) for the one shape (the number ab_block.py prints as "B/A"); B = stack10, A = the board file v2bw4 (arm "ab"), or the
renamed copy of A as B (arm "aa", the A/A control). Per arm x order (AB = A captured/timed first, BA = B first): mean of r over that order's blocks and its
two-sided 95 % t interval (df = n - 1). Order effect D = mean(AB blocks) - mean(BA blocks), Welch t interval (df floored to an integer).
Signatures (all 95 % intervals, fixed in the README before any run):
  S_STACK10  arm ab: the lower bound of the mean ratio is > 1.0 in BOTH orders, AND the A/A arm's pooled interval contains 1.0 (a clean control;
             an A/A that is itself above 1.0 cannot say "the candidate": that reads as position state)      (stack10 ITSELF is slower at d32 sliding)
  S_POS      arm aa: D_aa's interval excludes 0 and has the sign of D_ab                                      (POSITION-dependent state: the order effect also shows in the A/A)
Verdict: S_STACK10 only -> STACK10 | S_POS only -> POSITION | both -> MIXED | neither -> NO_EFFECT if the pooled ab interval contains 1.0, WIN if it is
entirely below 1.0, UNRESOLVED if it is entirely above 1.0 (neither signature explains it).
INVALID: not 4 or more blocks of each order in each arm, unequal AB / BA counts, a block missing the shape, "ok" false in any block, or a non-finite ratio.
Last stdout line: "S10VD32S VERDICT <...>". Exit 0 for every verdict (a reading is a result), 3 INVALID, 2 unreadable.
Written 2026-10-31 by the window-C builder (Sonnet 5.5). The selftest's power table is SIMULATED with an ASSUMED block sd.
"""
import argparse
import glob
import json
import math
import os
import random
import re
import statistics as st
import sys

# two-sided 95 % Student t critical values, df 1..30 (standard table); df > 30 -> 1.96 + small correction is not needed here (n is small by design)
T975 = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086,
        2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042]
MIN_PER_ORDER = 4
SHAPE = "batch 32, ctx 80000, layer sliding, page 1, spread agentic, dist soft"


def tcrit(df):
    df = max(1, int(math.floor(df)))
    return T975[df - 1] if df <= 30 else 1.96


def mean_ci(v):
    n = len(v)
    m = st.fmean(v)
    if n < 2:
        return m, float("nan"), float("nan")
    h = tcrit(n - 1) * st.stdev(v) / math.sqrt(n)
    return m, m - h, m + h


def diff_ci(a, b):
    """mean(a) - mean(b), Welch standard error and Welch-Satterthwaite df (floored)."""
    va, vb = st.variance(a) / len(a), st.variance(b) / len(b)
    d = st.fmean(a) - st.fmean(b)
    se = math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1)) if (va + vb) > 0 else len(a) + len(b) - 2
    h = tcrit(df) * se
    return d, d - h, d + h, df


def load_arm(d):
    """-> list of (order, ratio, ok) per block; raises ValueError on a block without the shape."""
    def idx(f):
        m = re.search(r"block_(\d+)\.json$", f)
        return int(m.group(1)) if m else 10 ** 9
    rows = []
    for f in sorted(glob.glob(os.path.join(d, "block_*.json")), key=idx):
        b = json.load(open(f))
        meta = b.get("_meta") or {}
        if SHAPE not in b:
            raise ValueError(f"{f}: shape missing (keys {[k for k in b if not k.startswith('_')]})")
        v = b[SHAPE]
        r = st.median(y / x for x, y in zip(v["A"], v["B"]))
        rows.append((meta.get("order"), r, bool(v.get("ok", True)), os.path.basename(f)))
    return rows


def analyse(ab_rows, aa_rows):
    invalid = []
    arms = {}
    for name, rows in (("ab", ab_rows), ("aa", aa_rows)):
        by = {"AB": [r for o, r, ok, _ in rows if o == "AB"], "BA": [r for o, r, ok, _ in rows if o == "BA"]}
        if any(o not in ("AB", "BA") for o, *_ in rows):
            invalid.append(f"{name}: a block without a recorded order")
        if len(by["AB"]) != len(by["BA"]):
            invalid.append(f"{name}: unequal AB / BA counts {len(by['AB'])} / {len(by['BA'])}")
        if min(len(by["AB"]), len(by["BA"])) < MIN_PER_ORDER:
            invalid.append(f"{name}: fewer than {MIN_PER_ORDER} blocks per order ({len(by['AB'])} AB, {len(by['BA'])} BA)")
        if any(not ok for _, _, ok, _ in rows):
            invalid.append(f"{name}: a block failed the reference check (ok false): {[f for _, _, ok, f in rows if not ok]}")
        if any(not math.isfinite(r) for _, r, _, _ in rows):
            invalid.append(f"{name}: non-finite ratio")
        arms[name] = by
    out = {"invalid": invalid}
    if invalid:
        out["verdict"] = "INVALID"
        return out
    res = {}
    for name, by in arms.items():
        cell = {o: mean_ci(by[o]) for o in ("AB", "BA")}
        d = diff_ci(by["AB"], by["BA"])
        pooled = mean_ci(by["AB"] + by["BA"])
        res[name] = {"n": {o: len(by[o]) for o in by}, "mean_ci": cell, "D": d[:3], "D_df": d[3], "pooled": pooled, "blocks": by}
    ab, aa = res["ab"], res["aa"]
    s_stack10 = ab["mean_ci"]["AB"][1] > 1.0 and ab["mean_ci"]["BA"][1] > 1.0 and aa["pooled"][1] <= 1.0 <= aa["pooled"][2]
    dlo, dhi = aa["D"][1], aa["D"][2]
    sign_ab = math.copysign(1.0, ab["D"][0])
    s_pos = (dlo > 0 or dhi < 0) and math.copysign(1.0, aa["D"][0]) == sign_ab
    plo, phi = ab["pooled"][1], ab["pooled"][2]
    if s_stack10 and s_pos:
        v = "MIXED"
    elif s_stack10:
        v = "STACK10"
    elif s_pos:
        v = "POSITION"
    elif plo > 1.0:
        v = "UNRESOLVED"
    elif phi < 1.0:
        v = "WIN"
    else:
        v = "NO_EFFECT"
    out.update(verdict=v, s_stack10=s_stack10, s_pos=s_pos, arms=res)
    return out


def pct(x):
    return f"{(x - 1) * 100:+.3f}%"


def report(r):
    if r["verdict"] == "INVALID":
        for m in r["invalid"]:
            print("  INVALID", m)
        return
    for name in ("ab", "aa"):
        a = r["arms"][name]
        for o in ("AB", "BA"):
            m, lo, hi = a["mean_ci"][o]
            print(f"  {name} {o} n={a['n'][o]}  mean B/A {pct(m)}  95% CI [{pct(lo)}, {pct(hi)}]   blocks " + " ".join(f"{(x - 1) * 100:+.2f}" for x in a["blocks"][o]))
        d, lo, hi = a["D"]
        m, plo, phi = a["pooled"]
        print(f"  {name} order effect D = mean(AB) - mean(BA) = {(d) * 100:+.3f} pt  95% CI [{lo * 100:+.3f}, {hi * 100:+.3f}] (Welch df {a['D_df']:.1f});"
              f" pooled {pct(m)} [{pct(plo)}, {pct(phi)}]")
    print(f"  signature S_STACK10 (ab: both orders' lower bound > 1.0, A/A pooled interval contains 1.0): {r['s_stack10']};  S_POS (aa: order effect excludes 0, sign of ab's): {r['s_pos']}")


def selftest():
    ok = True

    def blocks(eff_ab, eff_ba, sd, n, rng):   # n blocks per order; ratios
        return [("AB", 1 + eff_ab + rng.gauss(0, sd), True, f"b{i}") for i in range(n)] + [("BA", 1 + eff_ba + rng.gauss(0, sd), True, f"b{i}") for i in range(n)]

    def chk(name, got, want):
        nonlocal ok
        good = got == want
        ok &= good
        print(f"  {'ok  ' if good else 'FAIL'} {name}: {got} (want {want})")
    rng = random.Random(1)
    sd = 0.002
    chk("stack10 slower by 0.5 % in both orders, A/A clean", analyse(blocks(0.005, 0.005, sd, 6, rng), blocks(0, 0, sd, 6, rng))["verdict"], "STACK10")
    chk("order effect only (AB +0.6 %, BA 0) in ab AND aa", analyse(blocks(0.006, 0.0, sd, 6, rng), blocks(0.006, 0.0, sd, 6, rng))["verdict"], "POSITION")
    chk("nothing", analyse(blocks(0, 0, sd, 6, rng), blocks(0, 0, sd, 6, rng))["verdict"], "NO_EFFECT")
    chk("both: stack10 +0.5 % both orders and an order effect (+0.5 pt AB) that also shows in A/A",
        analyse(blocks(0.010, 0.005, sd, 6, rng), blocks(0.005, 0.0, sd, 6, rng))["verdict"], "MIXED")
    chk("stack10 faster by 0.8 % in both orders", analyse(blocks(-0.008, -0.008, sd, 6, rng), blocks(0, 0, sd, 6, rng))["verdict"], "WIN")
    chk("unequal counts", analyse(blocks(0, 0, sd, 6, rng)[:-1], blocks(0, 0, sd, 6, rng))["verdict"], "INVALID")
    chk("only 3 blocks per order", analyse(blocks(0, 0, sd, 3, rng), blocks(0, 0, sd, 3, rng))["verdict"], "INVALID")
    bad = blocks(0, 0, sd, 6, rng)
    bad[2] = (bad[2][0], bad[2][1], False, "b2")
    chk("a block with ok=false", analyse(bad, blocks(0, 0, sd, 6, rng))["verdict"], "INVALID")
    # SIMULATED operating characteristics (block sd ASSUMED 0.20 %, window B's d32 sliding blocks MEASURED about 0.2-0.3 %), 12 blocks per arm
    N = 2000
    print("  SIMULATED operating characteristics (sd 0.20 % per block, 6 AB + 6 BA per arm, 2000 runs per row):")
    for label, e_ab, e_ba, e_aa_ab, e_aa_ba in (
            ("null (nothing anywhere)", 0, 0, 0, 0),
            ("stack10 +0.4 % both orders, A/A clean", 0.004, 0.004, 0, 0),
            ("stack10 +0.2 % both orders, A/A clean", 0.002, 0.002, 0, 0),
            ("order effect: AB +0.64 %, BA +0.18 % (window B's d32 numbers) in ab and aa", 0.0064, 0.0018, 0.0064, 0.0018)):
        cnt = {}
        for _ in range(N):
            v = analyse(blocks(e_ab, e_ba, 0.002, 6, rng), blocks(e_aa_ab, e_aa_ba, 0.002, 6, rng))["verdict"]
            cnt[v] = cnt.get(v, 0) + 1
        print(f"      {label:78s} " + " ".join(f"{k} {100 * c / N:.1f}%" for k, c in sorted(cnt.items(), key=lambda kv: -kv[1])))
    print("SELFTEST", "OK" if ok else "FAILED")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", nargs="?")
    ap.add_argument("--json", default=None)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(selftest())
    if not a.dir:
        ap.error("OUT_DIR required")
    try:
        ab, aa = load_arm(os.path.join(a.dir, "ab")), load_arm(os.path.join(a.dir, "aa"))
    except (OSError, ValueError, KeyError) as e:
        print(f"S10VD32S UNREADABLE {e}")
        sys.exit(2)
    r = analyse(ab, aa)
    report(r)
    if a.json:
        json.dump(r, open(a.json, "w"), indent=1, default=str)
    print(f"S10VD32S VERDICT {r['verdict']} blocks ab={len(ab)} aa={len(aa)}")
    sys.exit(3 if r["verdict"] == "INVALID" else 0)


if __name__ == "__main__":
    main()
