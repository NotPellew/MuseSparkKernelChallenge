#!/usr/bin/env python3
"""KernelLab, 2026-10-31 v3 (T3 review rulings on v2, prereg skew_ratetest_prereg_2026-10-31_v3.md; v2 = A/A + overdispersion): scorer for the PRE-REGISTERED stack10-vs-old skew rate test (rule: skew_ratetest_prereg_2026-10-31.md).
  .venv-judge/bin/python dev/research/kl_skew_ratetest_v3.py PT_DIR [--k 30] [--descriptive]
PT_DIR holds <side>__<case>.pt (skew harness, eager calls used; graph calls reported only).
NEW = s10on+s10off+s10def pooled, OLD = s9on+s9off+s8d+s8doff pooled, per case. Per case:
  T1 no new frequent router row: every router row (rids+rwts bytes) seen in >= 10 % of NEW calls also occurs in OLD
     (not "modal NEW == modal OLD": S8 is ~50/50 bimodal on the 10-30 data, so a modal comparison would flip by chance)
  T2 rate of calls whose router row != OLD's modal. Instances differ beyond binomial (A/A evidence), so:
     phi = max(1, Pearson chi2/(k-1)) over the 5 OLD-type instances (4 OLD + A/A side s9onB), z-test NEW vs OLD pooled
     with variance x phi. v3: ONE-SIDED in effect: FAIL if rate NEW > rate OLD AND p < 0.01 AND (rate NEW - rate OLD) > |rate AA - rate OLD|,
     where p = two-sided p_phi (z), or, if pooled expected alt count in NEW or OLD < 5, max(p_phi, Fisher on phi-deflated counts).
     p < 0.01 with NEW > OLD but gap <= AA gap prints 'PASS-AA' (passes only by the A/A clause; flagged in the last line).
     NEW far BELOW OLD is printed as 'NEW-LOWER' (descriptive, never FAIL). Plain Fisher printed for reference.
  T4 modal-row calls only: rel-L2 of (hidden, stream) to the per-case mean of ALL modal-row calls (NEW+OLD, fp64);
     Mann-Whitney U two-sided (normal approx, tie-corrected); FAIL if p < 0.01 AND median NEW > median OLD
Validity: every side x case file present, no error/trap, exactly --k eager calls (unless --descriptive). Any miss = INVALID (no salvage).
The harness reference check (T3: every call, alternate rows included) is read from the run's compare log, not here.
Exit 0 PASS, 1 FAIL, 3 INVALID. Last line: "RATETEST <PASS|FAIL|INVALID|DESCRIPTIVE> ...".
"""
import argparse, collections, math, os, sys
import torch

NEW = ["s10on", "s10off", "s10def"]; OLD = ["s9on", "s9off", "s8d", "s8doff"]; AA = "s9onB"  # A/A: renamed copy of s9on, own instance; NOT pooled into OLD
CASES = ["S8", "S9", "U9", "S16", "U16", "S16F"]; ALPHA = 0.01

def fisher_two_sided(a, b, c, d):  # [[a,b],[c,d]], sum of tables with p <= p_obs
    r1, r2, c1, n = a + b, c + d, a + c, a + b + c + d
    def p(x): return math.comb(r1, x) * math.comb(r2, c1 - x) / math.comb(n, c1)
    po = p(a); lo, hi = max(0, c1 - r2), min(r1, c1)
    return min(1.0, sum(p(x) for x in range(lo, hi + 1) if p(x) <= po * (1 + 1e-9)))

def mwu_p(x, y):
    n1, n2 = len(x), len(y)
    if n1 == 0 or n2 == 0: return float("nan")
    allv = sorted([(v, 0) for v in x] + [(v, 1) for v in y]); ranks = [0.0] * len(allv); i = 0; ties = 0.0
    while i < len(allv):
        j = i
        while j + 1 < len(allv) and allv[j + 1][0] == allv[i][0]: j += 1
        for k in range(i, j + 1): ranks[k] = (i + j) / 2 + 1
        t = j - i + 1; ties += t ** 3 - t; i = j + 1
    r1 = sum(r for r, (_, g) in zip(ranks, allv) if g == 0); u = r1 - n1 * (n1 + 1) / 2; n = n1 + n2
    var = n1 * n2 / 12 * ((n + 1) - ties / (n * (n - 1)))
    if var <= 0: return 1.0
    z = (abs(u - n1 * n2 / 2) - 0.5) / math.sqrt(var)
    return math.erfc(max(z, 0) / math.sqrt(2))

def med(v): v = sorted(v); return float("nan") if not v else (v[len(v) // 2] if len(v) % 2 else (v[len(v) // 2 - 1] + v[len(v) // 2]) / 2)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("pt_dir"); ap.add_argument("--k", type=int, default=30)
    ap.add_argument("--descriptive", action="store_true", help="any K; verdict is DESCRIPTIVE only (e.g. the 10-30 window B data)")
    a = ap.parse_args(); invalid = []; fails = []; aa_flags = []
    for cs in CASES:
        calls = {}
        for s in NEW + OLD + [AA]:
            f = os.path.join(a.pt_dir, f"{s}__{cs}.pt")
            try: d = torch.load(f, map_location="cpu", weights_only=False)
            except Exception as e: invalid.append(f"{s}/{cs}: unreadable ({e.__class__.__name__})"); continue
            if d.get("error") or d.get("trap"): invalid.append(f"{s}/{cs}: error={d.get('error')} trap={d.get('trap')}")
            if not a.descriptive and len(d["eager"]) != a.k: invalid.append(f"{s}/{cs}: {len(d['eager'])} eager calls != K {a.k}")
            calls[s] = d["eager"]
        if not all(s in calls for s in NEW + OLD + [AA]): continue
        row = lambda c: c["rids"].contiguous().numpy().tobytes() + c["rwts"].contiguous().view(torch.int32).numpy().tobytes()
        rn = [row(c) for s in NEW for c in calls[s]]; ro = [row(c) for s in OLD for c in calls[s]]
        mo = collections.Counter(ro).most_common(1)[0][0]; sro = set(ro)
        newfreq = [r for r, n in collections.Counter(rn).items() if n >= 0.10 * len(rn) and r not in sro]
        an, ao = sum(r != mo for r in rn), sum(r != mo for r in ro)
        p2 = fisher_two_sided(an, len(rn) - an, ao, len(ro) - ao)
        inst = [[row(c) != mo for c in calls[s]] for s in OLD + [AA]]
        ks = [sum(v) for v in inst]; ns = [len(v) for v in inst]; pb = sum(ks) / sum(ns)
        chi = 0.0 if pb in (0, 1) else sum((k - n * pb) ** 2 / (n * pb * (1 - pb)) for k, n in zip(ks, ns))
        phi = max(1.0, chi / (len(inst) - 1))
        raa = [row(c) for c in calls[AA]]; aa_alt = sum(r != mo for r in raa)
        pn, po_, pa = an / len(rn), ao / len(ro), aa_alt / len(raa); pp = (an + ao) / (len(rn) + len(ro))
        se = math.sqrt(phi * pp * (1 - pp) * (1 / len(rn) + 1 / len(ro))) if 0 < pp < 1 else 0.0
        pphi = 1.0 if se == 0 else math.erfc(abs(pn - po_) / se / math.sqrt(2))
        small = min(pp * len(rn), pp * len(ro)) < 5
        if small:  # normal approx rough: also phi-deflated exact test (effective n = n/phi), take the larger p
            ne, oe = max(1, round(len(rn) / phi)), max(1, round(len(ro) / phi))
            ae, be = min(ne, round(an / phi)), min(oe, round(ao / phi))
            pdef = fisher_two_sided(ae, ne - ae, be, oe - be); pv = max(pphi, pdef)
        else: pdef = float('nan'); pv = pphi
        aa_gap = abs(pa - po_); paa = fisher_two_sided(aa_alt, len(raa) - aa_alt, ao, len(ro) - ao)
        modal = [(g, c) for g, ss in (("n", NEW), ("o", OLD)) for s in ss for c in calls[s] if row(c) == mo]
        vec = lambda c: torch.cat([c["hidden"].double().flatten(), c["stream"].double().flatten()])
        ctr = torch.stack([vec(c) for _, c in modal]).mean(0); cn = ctr.norm().item() or 1.0
        dist = [(g, (vec(c) - ctr).norm().item() / cn) for g, c in modal]
        dn = [x for g, x in dist if g == "n"]; do = [x for g, x in dist if g == "o"]; p4 = mwu_p(dn, do)
        t1 = not newfreq; t2 = not (pn > po_ and pv < ALPHA and pn - po_ > aa_gap)
        t2_note = 'PASS-AA' if (pn > po_ and pv < ALPHA and pn - po_ <= aa_gap) else ('NEW-LOWER' if (pn < po_ and pv < ALPHA) else '')
        t4 = not (p4 < ALPHA and med(dn) > med(do))
        if t2_note == 'PASS-AA': aa_flags.append(cs)
        print(f"{cs:5s} T1 new_frequent_rows={len(newfreq)}  T2 alt-row NEW {an}/{len(rn)} OLD {ao}/{len(ro)} fisher={p2:.3g} phi={phi:.2f} p_phi={pphi:.3g}{(' small-n p_defl=' + format(pdef, '.3g')) if small else ''} AA {aa_alt}/{len(raa)} (AA-vs-OLD fisher {paa:.3g}) {'ok' if t2 else 'FAIL'}{(' ' + t2_note) if t2_note else ''}"
              f"  T4 med relL2 NEW {med(dn):.3g} OLD {med(do):.3g} (n {len(dn)}/{len(do)}) p={p4:.3g} {'ok' if t4 else 'FAIL'}")
        for t, nm in ((t1, "T1"), (t2, "T2"), (t4, "T4")):
            if not t: fails.append(f"{cs} {nm}")
    for m in invalid: print("  INVALID", m)
    if a.descriptive: print(f"RATETEST DESCRIPTIVE would-fail={fails or 'none'} pass-aa={aa_flags or 'none'} invalid={len(invalid)}"); return 0
    if invalid: print(f"RATETEST INVALID ({len(invalid)} problems)"); return 3
    print(f"RATETEST {'FAIL ' + ','.join(fails) if fails else 'PASS'} K={a.k}{(' T2-PASS-AA=' + ','.join(aa_flags)) if aa_flags else ''}"); return 1 if fails else 0

if __name__ == "__main__":
    sys.exit(main())
