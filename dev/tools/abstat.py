#!/usr/bin/env python3
"""abstat v2.1 (KernelLab 2026-10-28, from v2): adds a PAIRED per-shape test when A/B block i and A/A block i ran with
the same capture/timing order (harness diag 0469: the side cloned+captured second is ~1-1.3 % slower at b1; with
ab_block_v2's alternated capture that becomes a +/-1.2 % per-block ORDER swing that is shared by AB_i and AA_i).

v2.1 DEFAULT rule (--test strat), per shape, when every block records its order (_meta.order) and each order has
  >= 2 blocks on both sides: d = mean over orders k of [mean log(B/A) in A/B blocks of order k - same in A/A blocks
  of order k]; Welch-Satterthwaite over the 4 cells. This cancels the order swing like pairing does, and does not
  need block idx matching (a dropped block just shrinks a cell). abstat_v2_1_pairtest.py (SIMULATED): strat and
  paired are equal within Monte-Carlo noise; both beat Welch clearly when a swing exists (10+10 blocks, 1.2 % b1
  win: ~19/30 vs 0/30) and are roughly even with Welch when there is none.
--test paired, per shape: pairs = blocks with the same _meta.idx in A/B and A/A AND the same _meta.order;
  d_i = log(median B/A in AB_i) - log(median B/A in AA_i); one-sample t on d (df = n_pairs - 1), Holm as in v2.
  Used when n_pairs >= 3 and every A/B and A/A block has a recorded idx + order (merge_ab_v2.py writes them),
  or with --assume-paired (pairs by list position, for old merge_ab.py files whose run scripts are known to run
  AA_i right before AB_i with the same order; lab/ab_base.sh and ab_np2b.sh do).
  Otherwise: the v2 Welch rule below, unchanged. A paired A/A-corrected AGGREGATE is printed (info), as in v2.
  The aggregate VERDICT is still the v1 rule.

--- v2 text follows ---
abstat v2: a drop-in for dev/tools/abstat.py. Its only change is the PER-SHAPE verdict, which now uses each
shape's own A/A control.

Why (dev/research/GROKBOT_answer_2026-10-28f.md, MEASURED on jobs 0417 / 0428 / np2b_targeted): the decode A/B
harness has a systematic per-shape A/A offset. b1 full A/A is 1.0080 / 1.0091 / 1.0088, and b32 sliding is
0.997-0.999. It reproduces across jobs; the likely cause is that clone + graph capture always run A first
(ab_block.py:81, ESTIMATED). v1 compared every shape against ONE aggregate A/A band, so these harness offsets
showed up as per-shape "REAL LOSS".

Per-shape rule v2 (the logic of problems/decode_layer/rebase/lab/pershape_aa.py, generalised and Holm-corrected):
  per block and shape: x = log(median_i(B_i / A_i))       (same block statistic as v1)
  d = mean(x over A/B blocks) - mean(x over A/A blocks)    -> corrected ratio exp(d)
  Welch SE = sqrt(var_ab / n_ab + var_aa / n_aa); Welch-Satterthwaite df; two-sided t p-value
  REAL WIN / LOSS  if p survives Holm-Bonferroni over all shapes (family-wise 5 %); the sign of d gives the direction
  NOISE            otherwise
  A shape with no A/A data (or < 2 A/A blocks) falls back to the v1 rule (one-sample t + aggregate A/A band).
The AGGREGATE verdict is unchanged from v1 (geomean over blocks, CI wider of bootstrap/t, |effect| > A/A band).
An A/A-corrected aggregate (Welch on the per-block weighted geomeans) is printed for information only.

Same input JSON, CLI and result keys as v1. "ratio" / "ci" stay the RAW B/A, as in v1, for compatibility; new keys:
ratio_corr, ci_corr, aa_ratio, n_aa, df, p (now the Welch p), verdict_v1 (what v1 would have said).

usage: python3 dev/tools/abstat.py result.json [--boot 5000] [--json out.json] [--assume-paired] [--no-pair]   (v2.1, installed 2026-10-28 from KernelLab's dev/research/abstat_v2_1.py)
       python3 dev/tools/abstat.py --selftest      (alias --self-test)
"""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics as st
import sys


def _block_ratios(block: dict) -> dict:
    out = {}
    for shape, ab in block.items():
        if shape.startswith("_"):
            continue
        a, b = ab["A"], ab["B"]
        n = min(len(a), len(b))
        if n == 0:
            continue
        out[shape] = st.median(b[i] / a[i] for i in range(n))
    return out


def _geo(ratios: dict, weights: dict) -> float:
    ws = sum(weights.get(s, 1.0) for s in ratios)
    return math.exp(sum(weights.get(s, 1.0) * math.log(r) for s, r in ratios.items()) / ws)


_T975 = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57, 6: 2.45, 7: 2.36, 8: 2.31, 9: 2.26, 10: 2.23, 15: 2.13, 20: 2.09}


def _betacf(a: float, b: float, x: float) -> float:
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d; d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1.0 + aa / c if abs(c) > 1e-300 else 1.0 + aa / 1e-300
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d; d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1.0 + aa / c if abs(c) > 1e-300 else 1.0 + aa / 1e-300
        de = d * c
        h *= de
        if abs(de - 1.0) < 1e-12:
            break
    return h


def _betai(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbt = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x)
    if x < (a + 1.0) / (a + b + 2.0):
        return math.exp(lbt) * _betacf(a, b, x) / a
    return 1.0 - math.exp(lbt) * _betacf(b, a, 1.0 - x) / b


def _t_sf2(t: float, df: float) -> float:
    """Two-sided p-value P(|T| >= |t|); df may be fractional (Welch)."""
    if df <= 0:
        return 1.0
    return _betai(df / 2.0, 0.5, df / (df + t * t))


def _t_ppf(q: float, df: float) -> float:
    tail = 2.0 * (1.0 - q)
    lo, hi = 0.0, 1e4
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if _t_sf2(mid, df) > tail:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _holm(pvals: dict, alpha: float = 0.05) -> dict:
    order = sorted(pvals, key=lambda k: pvals[k])
    m, sig, stop = len(order), {}, False
    for i, k in enumerate(order):
        if not stop and pvals[k] <= alpha / (m - i):
            sig[k] = True
        else:
            stop = True
            sig[k] = False
    return sig


def _ci(vals: list, boot: int, rng: random.Random, stat=st.median) -> tuple:
    if len(vals) < 2:
        return (vals[0], vals[0]) if vals else (float("nan"), float("nan"))
    bs = sorted(stat([rng.choice(vals) for _ in vals]) for _ in range(boot))
    lo, hi = bs[int(0.025 * boot)], bs[int(0.975 * boot) - 1]
    if stat is st.mean:
        df = len(vals) - 1
        t = _T975.get(df) or _T975[max(k for k in _T975 if k <= df)]
        m, h = st.mean(vals), t * st.stdev(vals) / math.sqrt(len(vals))
        lo, hi = min(lo, m - h), max(hi, m + h)
    return lo, hi


def _welch(x: list, a: list) -> tuple:
    """(d, se, df, p) for mean(x) - mean(a). Zero-variance guarded."""
    d = st.mean(x) - st.mean(a)
    vx, va = st.variance(x) / len(x), st.variance(a) / len(a)
    se2 = vx + va
    if se2 <= 0:
        return d, 0.0, float(len(x) + len(a) - 2), (0.0 if d != 0 else 1.0)
    df = se2 ** 2 / ((vx ** 2 / (len(x) - 1) if vx else 0.0) + (va ** 2 / (len(a) - 1) if va else 0.0))
    se = math.sqrt(se2)
    return d, se, df, _t_sf2(d / se, df)


def _paired_t(d: list) -> tuple:
    """(mean, se, df, p) of a one-sample t on paired log differences."""
    m, n = st.mean(d), len(d)
    sd = st.stdev(d) if n >= 2 else 0.0
    if sd == 0:
        return m, 0.0, float(n - 1), (0.0 if m != 0 else 1.0)
    se = sd / math.sqrt(n)
    return m, se, float(n - 1), _t_sf2(m / se, n - 1)


def _pairs(ab_raw: list, aa_raw: list, assume: bool):
    """List of (i_ab, i_aa) or None (-> Welch). Pair by _meta idx + same order; or by position with assume."""
    metas_ab = [b.get("_meta") for b in ab_raw]
    metas_aa = [b.get("_meta") for b in aa_raw]
    have = all(m and m.get("idx") is not None and m.get("order") for m in metas_ab + metas_aa)
    if have:
        by = {m["idx"]: j for j, m in enumerate(metas_aa)}
        pr = [(i, by[m["idx"]]) for i, m in enumerate(metas_ab)
              if m["idx"] in by and metas_aa[by[m["idx"]]]["order"] == m["order"]]
        return pr, "meta idx+order"
    if assume and len(ab_raw) == len(aa_raw):
        return [(i, i) for i in range(len(ab_raw))], "assumed by position"
    return None, "no order/idx recorded" if not assume else "counts differ"


def _strat(cells: list) -> tuple:
    """Order-stratified difference. cells = [(x_ab_order_k, x_aa_order_k), ...] for each order k present in BOTH.
    d = mean_k(mean(x_ab_k) - mean(x_aa_k)); var = sum_k (var_ab_k/n + var_aa_k/n) / K^2; Welch-Satterthwaite df."""
    K = len(cells)
    d = st.mean(st.mean(x) - st.mean(a) for x, a in cells)
    comps = []
    for x, a in cells:
        for v in (x, a):
            comps.append((st.variance(v) / len(v) / K ** 2, len(v) - 1))
    se2 = sum(c for c, _ in comps)
    if se2 <= 0:
        return d, 0.0, float(sum(n for _, n in comps)), (0.0 if d != 0 else 1.0)
    df = se2 ** 2 / sum(c ** 2 / n for c, n in comps if c)
    se = math.sqrt(se2)
    return d, se, df, _t_sf2(d / se, df)


INSUF = "INSUFFICIENT (need >= 3 independent blocks)"


def _attach_meta(doc: dict) -> dict:
    """merge_ab.py (2026-10-28) writes block identity as PARALLEL lists `blocks_meta` / `aa.blocks_meta`. Attach them
    as each block's `_meta` (on copies) so the pairing / stratification below sees them. Blocks keep any _meta."""
    if "blocks_meta" not in doc and not (doc.get("aa") or {}).get("blocks_meta"):
        return doc
    out = dict(doc)
    def att(blocks, metas):
        if not metas or len(metas) != len(blocks):
            return blocks
        return [dict(b, _meta=b.get("_meta") or m) for b, m in zip(blocks, metas)]
    out["blocks"] = att(doc["blocks"], doc.get("blocks_meta"))
    if doc.get("aa"):
        out["aa"] = dict(doc["aa"], blocks=att(doc["aa"]["blocks"], doc["aa"].get("blocks_meta")))
    return out


def analyse(doc: dict, boot: int = 5000, seed: int = 1, assume_paired: bool = False, no_pair: bool = False,
            test: str = "strat") -> dict:
    doc = _attach_meta(doc)
    rng = random.Random(seed)
    w = doc.get("weights", {})
    blocks = [_block_ratios(b) for b in doc["blocks"]]
    shapes = sorted(set().union(*blocks)) if blocks else []
    geos = [_geo(b, w) for b in blocks if b]
    res = {"n_blocks": len(geos), "geo_blocks": geos, "abstat_version": "2.1"}
    res["geo"] = math.exp(st.mean(math.log(g) for g in geos)) if geos else float("nan")
    lg = [math.log(g) for g in geos]
    lo, hi = _ci(lg, boot, rng, stat=st.mean)
    res["ci"] = (math.exp(lo), math.exp(hi))
    aa_band, aa_blocks = 0.0, []
    if doc.get("aa"):
        aa_blocks = [_block_ratios(b) for b in doc["aa"]["blocks"]]
        aa = analyse_v1_aggregate(aa_blocks, w, boot, seed + 1)
        res["aa"] = aa
        aa_band = max(abs(1 - aa["ci"][0]), abs(aa["ci"][1] - 1), abs(1 - aa["geo"]))
        aa_geos = [math.log(g) for g in aa["geo_blocks"]]
        if len(lg) >= 2 and len(aa_geos) >= 2:
            d, se, df, p = _welch(lg, aa_geos)
            t = _t_ppf(0.975, df) if se else 0.0
            res["geo_corr"] = math.exp(d)
            res["ci_corr"] = (math.exp(d - t * se), math.exp(d + t * se))
            res["p_corr"] = p
    pairs, why = (None, "disabled (--no-pair)") if (no_pair or not doc.get("aa")) else \
        _pairs(doc["blocks"], doc["aa"]["blocks"], assume_paired)
    res["pairing"] = {"pairs": pairs, "how": why}
    if pairs and len(pairs) >= 2:
        dg = [math.log(_geo(blocks[i], w)) - math.log(_geo(aa_blocks[j], w)) for i, j in pairs
              if blocks[i] and aa_blocks[j]]
        if len(dg) >= 2:
            m, se, df, p = _paired_t(dg)
            t = _t_ppf(0.975, df) if se else 0.0
            res["geo_paired"] = math.exp(m)
            res["ci_paired"] = (math.exp(m - t * se), math.exp(m + t * se))
            res["p_paired"] = p
            res["n_pairs"] = len(dg)
    res["aa_band"] = aa_band

    def verdict(g, ci, n):
        if n < 3:
            return INSUF
        eff = abs(1 - g)
        if ci[1] < 1 and eff > aa_band:
            return "REAL WIN"
        if ci[0] > 1 and eff > aa_band:
            return "REAL LOSS"
        return "NOISE"

    res["verdict"] = verdict(res["geo"], res["ci"], res["n_blocks"])

    per, p_v1, p_v2 = {}, {}, {}
    ord_ab, ord_aa, order_ok = {}, {}, False
    if doc.get("aa"):
        ma = [b.get("_meta") or {} for b in doc["blocks"]]
        mb = [b.get("_meta") or {} for b in doc["aa"]["blocks"]]
        order_ok = all(m.get("order") for m in ma + mb) and not no_pair
        if order_ok:
            for i, m in enumerate(ma):
                ord_ab.setdefault(m["order"], []).append(i)
            for j, m in enumerate(mb):
                ord_aa.setdefault(m["order"], []).append(j)
    for s in shapes:
        l2 = [math.log(b[s]) for b in blocks if s in b]
        la = [math.log(b[s]) for b in aa_blocks if s in b]
        a_, b_ = _ci(l2, boot, rng, stat=st.mean)
        g, n = math.exp(st.mean(l2)), len(l2)
        if n >= 2:
            sd, m = st.stdev(l2), st.mean(l2)
            p_v1[s] = (0.0 if m != 0 else 1.0) if sd == 0 else _t_sf2(m / (sd / math.sqrt(n)), n - 1)
        else:
            p_v1[s] = 1.0
        v = {"ratio": g, "ci": (math.exp(a_), math.exp(b_)), "n": n, "n_aa": len(la), "p_v1": p_v1[s]}
        dp = ([math.log(blocks[i][s]) - math.log(aa_blocks[j][s]) for i, j in pairs
               if s in blocks[i] and s in aa_blocks[j]] if pairs else [])
        cells = []
        if order_ok and test == "strat":
            for o in sorted(set(ord_ab) & set(ord_aa)):
                x = [math.log(blocks[i][s]) for i in ord_ab[o] if s in blocks[i]]
                a = [math.log(aa_blocks[j][s]) for j in ord_aa[o] if s in aa_blocks[j]]
                if len(x) >= 2 and len(a) >= 2:
                    cells.append((x, a))
        if len(cells) >= 2:
            d, se, df, p = _strat(cells)
            t = _t_ppf(0.975, df) if se else 0.0
            v.update(aa_ratio=math.exp(st.mean(la)), ratio_corr=math.exp(d), df=df, p=p,
                     mode="paired: order-stratified per-shape A/A",
                     ci_corr=(math.exp(d - t * se), math.exp(d + t * se)))
            lo_c, hi_c = v["ci_corr"]
            v["verdict_raw"] = "REAL WIN" if hi_c < 1 else "REAL LOSS" if lo_c > 1 else "NOISE"
        elif len(dp) >= 3 and test != "strat-only":
            d, se, df, p = _paired_t(dp)
            t = _t_ppf(0.975, df) if se else 0.0
            v.update(aa_ratio=math.exp(st.mean(la)), ratio_corr=math.exp(d), df=df, p=p, mode="paired per-shape A/A",
                     n_pairs=len(dp), ci_corr=(math.exp(d - t * se), math.exp(d + t * se)))
            if len(l2) >= 2 and len(la) >= 2:
                v["p_welch"] = _welch(l2, la)[3]
            lo_c, hi_c = v["ci_corr"]
            v["verdict_raw"] = "REAL WIN" if hi_c < 1 else "REAL LOSS" if lo_c > 1 else "NOISE"
        elif n >= 2 and len(la) >= 2:
            d, se, df, p = _welch(l2, la)
            t = _t_ppf(0.975, df) if se else 0.0
            v.update(aa_ratio=math.exp(st.mean(la)), ratio_corr=math.exp(d), df=df, p=p, mode="per-shape A/A",
                     ci_corr=(math.exp(d - t * se), math.exp(d + t * se)))
            lo_c, hi_c = v["ci_corr"]
            v["verdict_raw"] = (INSUF if min(n, len(la)) < 3 else
                                "REAL WIN" if hi_c < 1 else "REAL LOSS" if lo_c > 1 else "NOISE")
        else:
            v.update(p=p_v1[s], mode="v1 fallback (no per-shape A/A)", verdict_raw=verdict(g, v["ci"], n))
        p_v2[s] = v["p"]
        per[s] = v
    sig1 = _holm(p_v1) if p_v1 else {}
    sig2 = _holm(p_v2) if p_v2 else {}
    for s, v in per.items():
        # v1 verdict, verbatim rule of dev/tools/abstat.py
        if v["n"] < 3:
            v["verdict_v1"] = INSUF
        elif sig1.get(s) and abs(1 - v["ratio"]) > aa_band:
            v["verdict_v1"] = "REAL WIN" if v["ratio"] < 1 else "REAL LOSS"
        else:
            v["verdict_v1"] = "NOISE"
        # v2
        if v["mode"].startswith("v1"):
            v["verdict"] = v["verdict_v1"]
        elif v["mode"].startswith("paired"):
            v["verdict"] = ("REAL WIN" if v["ratio_corr"] < 1 else "REAL LOSS") if sig2.get(s) else "NOISE"
        elif min(v["n"], v["n_aa"]) < 3:
            v["verdict"] = INSUF
        elif sig2.get(s):
            v["verdict"] = "REAL WIN" if v["ratio_corr"] < 1 else "REAL LOSS"
        else:
            v["verdict"] = "NOISE"
    res["shapes"] = per
    npd = sum(v["mode"].startswith("paired") for v in per.values())
    res["per_shape_rule"] = (f"v2.1: B/A vs that shape's own A/A ({(('order-stratified' if test == 'strat' else 'PAIRED by block') + ', ' + res['pairing']['how']) if npd else 'Welch, ' + res['pairing']['how']}"
                             f") on log block medians, Holm over {len(per)} shapes, family-wise 5 %")
    res["regressions"] = [s for s, v in per.items() if v["verdict"] == "REAL LOSS"]
    res["regressions_raw"] = [s for s, v in per.items() if v["verdict_raw"] == "REAL LOSS"]
    res["regressions_v1"] = [s for s, v in per.items() if v["verdict_v1"] == "REAL LOSS"]
    return res


def analyse_v1_aggregate(blocks: list, w: dict, boot: int, seed: int) -> dict:
    rng = random.Random(seed)
    geos = [_geo(b, w) for b in blocks if b]
    lg = [math.log(g) for g in geos]
    lo, hi = _ci(lg, boot, rng, stat=st.mean)
    return {"geo": math.exp(st.mean(lg)) if lg else float("nan"), "ci": (math.exp(lo), math.exp(hi)),
            "n_blocks": len(geos), "geo_blocks": geos}


def report(res: dict) -> str:
    L = [f"blocks {res['n_blocks']}  geomean B/A {res['geo']:.4f}  95% CI [{res['ci'][0]:.4f}, {res['ci'][1]:.4f}]"
         f"  A/A band ±{100 * res['aa_band']:.2f}%" + (f" (A/A geo {res['aa']['geo']:.4f}, {res['aa']['n_blocks']} blocks)" if "aa" in res else "  (no A/A control!)"),
         f"VERDICT: {res['verdict']}" + (f"  — but REAL regressions on: {', '.join(res['regressions'])}" if res["regressions"] else "")]
    if "geo_corr" in res:
        L.append(f"(info) A/A-corrected aggregate {res['geo_corr']:.4f} [{res['ci_corr'][0]:.4f}, {res['ci_corr'][1]:.4f}]"
                 f"  p={res['p_corr']:.2g}")
    if "geo_paired" in res:
        L.append(f"(info) PAIRED A/A-corrected aggregate {res['geo_paired']:.4f} [{res['ci_paired'][0]:.4f}, "
                 f"{res['ci_paired'][1]:.4f}]  p={res['p_paired']:.2g}  ({res['n_pairs']} pairs)")
    L.append(f"per shape: {res.get('per_shape_rule', '')}  (raw = uncorrected 95 %, v1 = old aggregate-band rule)")
    for s, v in res["shapes"].items():
        tail = ""
        if v.get("verdict_raw") != v["verdict"]:
            tail += f"   (raw: {v.get('verdict_raw')})"
        if v.get("verdict_v1") != v["verdict"]:
            tail += f"   (v1: {v.get('verdict_v1')})"
        if "ratio_corr" in v:
            L.append(f"  {s:<40} B/A {v['ratio']:.4f}  A/A {v['aa_ratio']:.4f}  corr {v['ratio_corr']:.4f} "
                     f"[{v['ci_corr'][0]:.4f}, {v['ci_corr'][1]:.4f}]  p={v['p']:.2g}  {v['verdict']}{tail}")
        else:
            L.append(f"  {s:<40} {v['ratio']:.4f} [{v['ci'][0]:.4f}, {v['ci'][1]:.4f}]  p={v['p']:.2g}  "
                     f"{v['verdict']} [{v['mode']}]{tail}")
    return "\n".join(L)


def _selftest() -> int:
    rng = random.Random(7)
    shapes12 = tuple(f"s{i}" for i in range(12))

    def mk(eff, nblk, reps=40, shapes=("s1", "s2", "s3"), offset=None, one=None):
        """offset: shape -> harness bias on B (present in BOTH A/A and A/B, like the measured b1-full offset).
        one: (shape, eff) real effect on one shape only."""
        offset = offset or {}
        blocks = []
        for _ in range(nblk):
            proc = rng.gauss(0, 0.01)
            blk = {}
            for s in shapes:
                base = 100 * (1 + rng.gauss(0, 0.005))
                e = eff if one is None else (one[1] if s == one[0] else 1.0)
                o = offset.get(s, 1.0) * (1 + rng.gauss(0, 0.001))
                A = [base * (1 + proc + rng.gauss(0, 0.02)) for _ in range(reps)]
                B = [base * (1 + proc + rng.gauss(0, 0.004)) * e * o * (1 + rng.gauss(0, 0.02)) for _ in range(reps)]
                blk[s] = {"A": A, "B": B}
            blocks.append(blk)
        return blocks

    ok = True
    for eff, want in ((0.985, "REAL WIN"), (1.0, "NOISE"), (1.02, "REAL LOSS")):
        r = analyse({"blocks": mk(eff, 6), "aa": {"blocks": mk(1.0, 6)}})
        print(f"aggregate effect {eff}: {r['verdict']}  geo {r['geo']:.4f}  (want {want})")
        ok &= r["verdict"] == want
    for df, want in ((5, 2.5706), (10, 2.2281), (3, 3.1824)):
        got = _t_ppf(0.975, df)
        print(f"t_975(df={df}) = {got:.4f} (want {want})")
        ok &= abs(got - want) < 2e-3
    # Welch p against a hand value: x=[1,2,3,4], a=[2,3,4,5,6] -> t=-1.5667, df=6.981 (hand: se2=0.41667+0.5, df=0.8403/0.12037)
    d, se, df, p = _welch([1, 2, 3, 4], [2, 3, 4, 5, 6])
    print(f"welch t={d/se:.4f} df={df:.3f} p={p:.4f} (want -1.5667, 6.981, ~0.16)")
    ok &= abs(d / se + 1.5667) < 1e-3 and abs(df - 6.981) < 2e-3 and 0.155 < p < 0.167

    # 1) the measured failure mode: per-shape harness offsets (+0.9 % s0, +0.7 % s1, -0.3 % s11) in A/A AND A/B,
    #    no real effect. v1 must flag (that is the bug), v2 must not.
    off = {"s0": 1.009, "s1": 1.007, "s11": 0.997}
    sims, fp1, fp2 = 30, 0, 0
    for _ in range(sims):
        r = analyse({"blocks": mk(1.0, 6, reps=40, shapes=shapes12, offset=off),
                     "aa": {"blocks": mk(1.0, 6, reps=40, shapes=shapes12, offset=off)}}, boot=300)
        fp1 += any(v["verdict_v1"].startswith("REAL") for v in r["shapes"].values())
        fp2 += any(v["verdict"].startswith("REAL") for v in r["shapes"].values())
    print(f"harness offsets, no effect, {sims} A/Bs: >=1 per-shape REAL  v1 {fp1}/{sims}  v2 {fp2}/{sims}")
    ok &= fp1 >= sims // 2 and fp2 <= 0.12 * sims

    # 2) pure null, 12 shapes, no offsets: family-wise false alarms
    fp, nsim = 0, 2 * sims
    for _ in range(nsim):
        r = analyse({"blocks": mk(1.0, 6, reps=24, shapes=shapes12), "aa": {"blocks": mk(1.0, 6, reps=24, shapes=shapes12)}},
                    boot=300)
        fp += any(v["verdict"].startswith("REAL") for v in r["shapes"].values())
    print(f"pure null, 12 shapes x {nsim}: >=1 per-shape REAL (v2) {fp}/{nsim}  (target 5 %)")
    ok &= fp <= 0.12 * nsim

    # 3) power: real 3 % loss on s0 on top of a +0.9 % harness offset -> must be caught; reported corr ~1.03
    hit, corr = 0, []
    for _ in range(20):
        r = analyse({"blocks": mk(1.0, 6, reps=24, shapes=shapes12, offset=off, one=("s0", 1.03)),
                     "aa": {"blocks": mk(1.0, 6, reps=24, shapes=shapes12, offset=off)}}, boot=300)
        hit += r["shapes"]["s0"]["verdict"] == "REAL LOSS"
        corr.append(r["shapes"]["s0"]["ratio_corr"])
    print(f"power: 3 % loss on one of 12 shapes (+harness offset) flagged {hit}/20, median corrected ratio {st.median(corr):.4f}")
    ok &= hit >= 16 and abs(st.median(corr) - 1.03) < 0.006

    # 4) power for wins (no offset), 6+6 blocks x 40 reps. Welch adds the A/A variance, so v2 has LESS power than v1
    #    per shape (the price of not trusting one aggregate band); 1.2 % is reported, 1.5 % is the pass bar.
    for eff, need in ((0.988, None), (0.985, 14)):
        hit = 0
        for _ in range(20):
            r = analyse({"blocks": mk(1.0, 6, reps=40, shapes=shapes12, one=("s5", eff)),
                         "aa": {"blocks": mk(1.0, 6, reps=40, shapes=shapes12)}}, boot=300)
            hit += r["shapes"]["s5"]["verdict"] == "REAL WIN"
        print(f"power: {100*(1-eff):.1f} % win on one of 12 shapes flagged {hit}/20" + (f" (need >= {need})" if need else " (info)"))
        if need:
            ok &= hit >= need

    # 5) no A/A -> v1 fallback, no crash; INSUFFICIENT with 2 blocks
    r = analyse({"blocks": mk(1.0, 4)})
    ok &= all(v["mode"].startswith("v1") for v in r["shapes"].values())
    r = analyse({"blocks": mk(1.0, 2), "aa": {"blocks": mk(1.0, 2)}}, boot=200)
    ok &= all(v["verdict"].startswith("INSUFFICIENT") for v in r["shapes"].values())
    print("fallback / insufficient checks done")
    print("selftest", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("json", nargs="?")
    ap.add_argument("--boot", type=int, default=5000)
    ap.add_argument("--json", dest="out")
    ap.add_argument("--selftest", "--self-test", dest="selftest", action="store_true")
    ap.add_argument("--assume-paired", action="store_true", help="pair by list position when no _meta (old merges)")
    ap.add_argument("--no-pair", action="store_true", help="force the v2 Welch rule")
    ap.add_argument("--test", choices=["strat", "paired"], default="strat",
                    help="strat (default): order-stratified Welch; paired: per-block paired t")
    a = ap.parse_args()
    if a.selftest:
        return _selftest()
    if not a.json:
        ap.error("result.json required (or --selftest)")
    res = analyse(json.load(open(a.json)), a.boot, assume_paired=a.assume_paired, no_pair=a.no_pair, test=a.test)
    print(report(res))
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
