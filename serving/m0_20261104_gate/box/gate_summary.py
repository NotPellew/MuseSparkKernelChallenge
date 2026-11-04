#!/usr/bin/env python3
"""Gate measurement summary, ROUND 3 (stdlib only): applies PREREG_v3.md's fixed rules (on top of v2 / v1) to the raw tables;
writes SUMMARY.md and summary.json next to them. It never calls an incomplete run complete, and its strongest verdict is
NARROW: every failing gate was a one-step disagreement WITH THE ORACLE and the named arithmetic-class defects separated from
noise at their achieved dose on these 21 items. Bounds here are CANDIDATES ONLY. Round 3 (Kimi's gate table, T3 decision 1):
C3's rate ratio and the K-expert / K-expert-neg relative dose bands are REPORT-ONLY; K-expert still needs a nonzero dose.

  python3 -I serving/m0_20261104_gate/box/gate_summary.py --results <dir>

Exit: 0 SUPPORTS (narrow, PREREG_v2 7); 1 DOES NOT SUPPORT (incl. not reproduced, an exact invariant broken) -> T3 stops,
goes to Yannic; 3 INCOMPLETE (no verdict); 4 the fetch failed closed (no verdict; tell T3).
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import sys
import time
from pathlib import Path

GATE = Path(__file__).resolve().parent.parent
R = 4.0                     # PREREG 5 (kept fixed in v2): the required separation factor; not re-derived
RATE_BAND = 4.0             # PREREG_v2 6 C3: the M0d / stock dominant-flip rate ratio band; REPORT-ONLY since round 3
FULL_T = (1, 2, 3, 4, 5, 6, 7, 8, 16, 17, 32, 128, 256, 385, 400)
CASES = [f"T{t}" for t in FULL_T] + ["iso32", "iso128", "iso1024"]
BATCH_CASES = ("T128", "T256", "T385", "T400", "iso128", "iso1024")
ROWS_PER_ITEM = 2 * (sum(FULL_T) + 32 + 128 + 1024)
# PREREG_v2 4 / v3 1: required arithmetic-class defects, their unit and their GATED dose rule (kind, nominal, low, high factor;
# None = > 0). K-expert / K-expert-neg: nonzero achieved dose gated; their [0.5, 2] x 3.8e-3 band is REPORT-ONLY (REPORT_BAND).
REQUIRED = {"Q-expert": ("block", ("steps", 0.465, 0.8, 1.25)), "Q-row": ("row", ("steps", 0.97, 0.8, 1.25)),
            "K-expert": ("block", ("rel", None, None, None)), "K-expert-neg": ("block", ("rel", None, None, None)),
            "K-scale16": ("block", ("rel", None, None, None)), "O-group16": ("row", ("rel", None, None, None))}
REPORT_BAND = {"K-expert": ("rel", 3.8e-3, 0.5, 2.0), "K-expert-neg": ("rel", 3.8e-3, 0.5, 2.0)}
BIAS_DENSE = ("Q-expert", "K-expert", "K-expert-neg")   # PREREG_v3 3: the dense bias-sensitive required defects
REPORT_ONLY = ("Q-expert-neg", "Q-expert-tuned", "K-scale1", "K-scale16-mid", "Q-row-tuned", "O-elem4", "Q-expert-iso32")
STATS = ("bias", "excess", "ulpmax", "batch")


def num(s):
    try:
        v = float(s)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def load(root: Path, man: Path) -> dict:
    items = json.loads((man / "items.json").read_text())["items"]
    d = {"items": items, "recs": {}, "rows": {}, "blocks": {}, "missing": []}
    for it in items:
        tag = f"L{it['layer']}.r{it['rank']}"
        try:
            d["recs"][tag] = json.loads((root / "03_measure/run/items" / f"{tag}.json").read_text())
        except Exception:  # noqa: BLE001
            d["missing"].append(f"{tag}: no item record")
            continue
        try:
            with gzip.open(root / "03_measure/run/items" / f"{tag}_rows.csv.gz", "rt") as f:
                d["rows"][tag] = list(csv.DictReader(f))
            with open(root / "03_measure/run/items" / f"{tag}_blocks.csv") as f:
                d["blocks"][tag] = list(csv.DictReader(f))
        except Exception:  # noqa: BLE001
            d["missing"].append(f"{tag}: row / block tables unreadable")
    return d


def completeness(root: Path, d: dict) -> list:
    why = list(d["missing"])
    ec = root / "03_measure/exitcode"
    if not ec.exists() or ec.read_text().strip() != "0":
        why.append(f"measure stage exit code {ec.read_text().strip() if ec.exists() else 'absent'}")
    for it in d["items"]:
        tag = f"L{it['layer']}.r{it['rank']}"
        rec = d["recs"].get(tag)
        if rec is None:
            continue
        for c in CASES + ["pooled"]:
            if not all(a in rec.get("cases", {}).get(c, {}) for a in ("m0d", "stock")):
                why.append(f"{tag}: case {c} incomplete")
        names = {x.get("defect") for x in rec.get("defects", [])}
        miss = [n for n in list(REQUIRED) + list(REPORT_ONLY) if n not in names]
        if miss:
            why.append(f"{tag}: defects missing {miss}")
        if not isinstance(rec.get("empty"), dict):
            why.append(f"{tag}: the no-local-routes check is missing")
        if len(rec.get("failing_facts", [])) != len(it["failing"]):
            why.append(f"{tag}: {len(rec.get('failing_facts', []))} cause records for {len(it['failing'])} failing instances")
        if tag in d["rows"] and len(d["rows"][tag]) != ROWS_PER_ITEM:
            why.append(f"{tag}: {len(d['rows'][tag])} row lines, {ROWS_PER_ITEM} planned")
        if tag in d["blocks"] and len(d["blocks"][tag]) != 2 * 3 * 32:
            why.append(f"{tag}: {len(d['blocks'][tag])} block lines, 192 planned")
    return why


def claims(d: dict) -> dict:
    """PREREG_v2 6: the per-instance cause test (F1 / F2 / REFUTES), stock's failures, stock's mechanism rate, the exact
    no-local-routes invariant."""
    inst, c2, empty_bad = [], [], []
    rows = {"m0d": [0, 0], "stock": [0, 0]}
    fails = {"m0d": 0, "stock": 0}
    for it in d["items"]:
        tag = f"L{it['layer']}.r{it['rank']}"
        rec = d["recs"][tag]
        for f in rec["failing_facts"]:
            inst.append({"item": tag, **f})
        e = rec["empty"]
        if not (e.get("no_local_routes") and e.get("m0d_exact_zero")):
            empty_bad.append({"item": tag, **e})
        for case, c in rec["cases"].items():
            for arm in ("m0d", "stock"):
                fails[arm] += len(c[arm]["fails"])
                if case != "pooled":
                    rows[arm][0] += c[arm]["dominant_1ulp_rows"]
                    rows[arm][1] += c[arm]["dominant_rows"]
            for g in c["stock"]["fails"]:
                c2.append({"item": tag, "case": case, **g})
    cls = {k: sum(1 for x in inst if x["class"] == k) for k in ("F1", "F2", "REFUTES", "NOT REPRODUCED")}
    n_want = sum(len(i["failing"]) for i in d["items"])
    rate = {a: (v[0] / v[1] if v[1] else None) for a, v in rows.items()}
    ratio = (rate["m0d"] / rate["stock"]) if rate["m0d"] and rate["stock"] else None
    c3 = ratio is not None and 1.0 / RATE_BAND <= ratio <= RATE_BAND
    return {"C1": {"holds": len(inst) == n_want and cls["REFUTES"] == 0 and cls["NOT REPRODUCED"] == 0, "classes": cls,
                   "dominant_flip_fits": f"{cls['F1']} of {n_want}", "instances": inst},
            "C2": {"holds": all(x["cf_passes"] for x in c2), "stock_gate_failures": c2},
            "C3": {"report_only": True, "within_band": c3, "dominant_one_step_rows": rows, "rate": rate, "m0d_over_stock": ratio},
            "EMPTY": {"holds": not empty_bad, "violations": empty_bad},
            "module_gate_failures": fails}


def noise(d: dict) -> dict:
    """PREREG 5: the worst legitimate value of each statistic per unit, over both arms, every item and case (|bias|)."""
    nz = {(u, s): 0.0 for u in ("row", "block") for s in STATS}
    for rows in d["rows"].values():
        for x in rows:
            for s in ("excess", "ulpmax"):
                v = num(x[s])
                if v is not None:
                    nz[("row", s)] = max(nz[("row", s)], v)
            b = num(x["bias"])
            if b is not None:
                nz[("row", "bias")] = max(nz[("row", "bias")], abs(b))
    bias = {"m0d": [], "stock": []}
    for blocks in d["blocks"].values():
        for x in blocks:
            if x["case"] != "iso1024":
                continue
            for s in ("excess", "ulpmax"):
                nz[("block", s)] = max(nz[("block", s)], num(x[s]) or 0.0)
            b = num(x["bias"]) or 0.0
            nz[("block", "bias")] = max(nz[("block", "bias")], abs(b))
            bias[x["arm"]].append(b)
    for rec in d["recs"].values():
        for case in BATCH_CASES:
            for arm in ("m0d", "stock"):
                v = rec["cases"][case][arm]["batch"]["rel"]
                nz[("row", "batch")] = nz[("block", "batch")] = max(nz[("row", "batch")], v)
    sysb = {a: {"blocks": len(v), "mean": (sum(v) / len(v)) if v else None, "most_negative": min(v, default=None), "most_positive": max(v, default=None),
                "positive_share": (sum(1 for b in v if b > 0) / len(v)) if v else None, "negative_share": (sum(1 for b in v if b < 0) / len(v)) if v else None}
            for a, v in bias.items()}
    return {"max": {f"{u}:{s}": v for (u, s), v in nz.items()}, "signed_block_bias": sysb}


def dose_ok(name: str, x: dict) -> bool:
    kind, nominal, lo, hi = REQUIRED[name][1]
    v = (x.get("dose") or {}).get(kind)
    if not isinstance(v, (int, float)) or not math.isfinite(v):
        return False
    if name.startswith("K-scale") and x.get("same_build") is not True:
        return False
    return v > 0 if nominal is None else lo * nominal <= v <= hi * nominal


def in_report_band(name: str, x: dict):
    if name not in REPORT_BAND:
        return None
    kind, nominal, lo, hi = REPORT_BAND[name]
    v = (x.get("dose") or {}).get(kind)
    return isinstance(v, (int, float)) and math.isfinite(v) and lo * nominal <= v <= hi * nominal


def separation(d: dict, nzmax: dict) -> dict:
    out = {}
    for name, (unit, _) in REQUIRED.items():
        inst = [x for rec in d["recs"].values() for x in rec["defects"] if x["defect"] == name]
        doses_ok = len(inst) == len(d["recs"]) and all(dose_ok(name, x) for x in inst)
        band = [in_report_band(name, x) for x in inst] if name in REPORT_BAND else None
        per = {}
        for s in STATS:
            key = "batch_rel" if s == "batch" else s
            vals = [x.get(key) for x in inst]
            vals = [abs(v) if isinstance(v, (int, float)) and math.isfinite(v) else None for v in vals]   # two-sided (PREREG_v2 5)
            dmin = min(vals) if vals and all(v is not None for v in vals) else None
            nmax = nzmax[f"{unit}:{s}"]
            ratio = (dmin / nmax if nmax > 0 else math.inf) if dmin else 0.0
            per[s] = {"weakest_defect": dmin, "worst_noise": nmax, "ratio": ratio, "separates": ratio >= R}
        out[name] = {"unit": unit, "instances": len(inst), "doses_in_band": doses_ok,
                     "dose_values": [(x.get("dose") or {}).get(REQUIRED[name][1][0]) for x in inst], "stats": per,
                     "report_only_nominal_band": None if band is None else {"in_band": sum(1 for b in band if b), "of": len(band)},
                     "caught": doses_ok and any(v["separates"] for v in per.values())}
    # PREREG_v3 3: mechanical report field: the dense bias-sensitive required defects separate on the signed-bias statistic
    # ITSELF, at their achieved (gated) doses, by the same R
    viable = all(out[n]["doses_in_band"] and out[n]["stats"]["bias"]["separates"] for n in BIAS_DENSE)
    cand = {}
    for s in STATS:
        for unit in ("row", "block"):
            caught = [out[n]["stats"][s]["weakest_defect"] for n, (u, _) in REQUIRED.items() if u == unit and out[n]["caught"] and out[n]["stats"][s]["separates"]]
            if caught:
                N, D = nzmax[f"{unit}:{s}"], min(caught)
                B = math.sqrt(N * D)
                cand[f"{unit}:{s}"] = {"candidate_bound": B, "worst_noise": N, "weakest_defect": D, "noise_side_margin": B / N if N > 0 else None,
                                       "defect_side_margin": D / B if B > 0 else None, "status": "CANDIDATE ONLY: not deployable from this batch"}
    return {"defects": out, "candidate_bounds": cand, "bias_statistic_viable": "yes" if viable else "no"}


def report_only(d: dict) -> dict:
    return {n: [{"item": f"L{rec['layer']}.r{rec['rank']}", **{k: x.get(k) for k in ("unit", "rel", "excess", "bias", "ulpmax", "batch_rel", "dose", "achieved_rel")}}
                for rec in d["recs"].values() for x in rec["defects"] if x["defect"] == n] for n in REPORT_ONLY}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--manifest-dir", default=str(GATE / "manifest"), help="another dir only in the CPU fixtures")
    a = ap.parse_args(argv)
    root = Path(a.results)
    out = {"generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "prereg": "serving/m0_20261104_gate/PREREG_v3.md"}
    try:
        fs = json.loads((root / "fetch/fetch_state.json").read_text())
    except Exception:  # noqa: BLE001
        fs = {}
    out["fetch"] = {k: fs.get(k) for k in ("status", "bytes_used", "cap_bytes", "items_done", "items_total", "abort")}
    try:
        cr = json.loads((root / "cleanup_receipt.json").read_text())
    except Exception:  # noqa: BLE001
        cr = None
    out["cleanup"] = cr
    d = load(root, Path(a.manifest_dir))
    inc = completeness(root, d) + ([] if fs else ["no fetch receipt (fetch/fetch_state.json)"])
    if (fs.get("abort") or {}).get("kind") in ("pin_mismatch", "missing_content_address", "fatal_http", "budget", "refused"):
        verdict, rc = f"FETCH FAILED CLOSED ({fs['abort'].get('kind')}): no verdict; tell T3", 4
    elif inc:
        verdict, rc = f"INCOMPLETE ({len(inc)} problems): NO VERDICT", 3
    else:
        nr = [t for t, rec in d["recs"].items() if not rec.get("reproduced")]
        out["claims"] = cl = claims(d)
        nz = noise(d)
        out["noise"] = nz
        out["separation"] = separation(d, nz["max"])
        out["report_only_defects"] = report_only(d)
        out["not_reproduced"] = nr
        caught = all(v["caught"] for v in out["separation"]["defects"].values())
        if nr:
            verdict, rc = f"DOES NOT SUPPORT THE FIX: {len(nr)} items did not reproduce the batch's gate values; go to Yannic", 1
        elif not cl["EMPTY"]["holds"]:
            verdict, rc = "DOES NOT SUPPORT THE FIX: M0d broke the exact no-local-routes invariant; go to Yannic", 1
        elif not (cl["C1"]["holds"] and cl["C2"]["holds"]):
            verdict, rc = ("DOES NOT SUPPORT THE FIX: the cause is not confirmed (a failing gate is not a one-step disagreement with the oracle, "
                           "or a stock gate failure is not); go to Yannic"), 1
        elif not caught:
            verdict, rc = ("DOES NOT SUPPORT THE FIX: a required arithmetic-class defect is not separated from legitimate noise at its achieved dose; "
                           "go to Yannic"), 1
        else:
            verdict, rc = (f"SUPPORTS (narrow, PREREG_v3 4): every failing gate was a one-step disagreement WITH THE ORACLE (dominant-element "
                           f"counterfactual {cl['C1']['dominant_flip_fits']}) and the named arithmetic-class defects separated from noise at their "
                           "achieved dose on these 21 items; candidate bounds only, NOT deployable; the held-out re-probe is the independent test"), 0
    out["verdict"], out["exit"], out["incomplete"] = verdict, rc, inc
    (root / "summary.json").write_text(json.dumps(out, indent=1, default=str))
    L = [f"# Gate measurement summary ({out['generated_utc']})", "", f"**{verdict}**", ""]
    if "separation" in out:
        sb = out["noise"]["signed_block_bias"]
        L += [f"**Bias statistic viable: {out['separation']['bias_statistic_viable']}** (PREREG_v3 3: the replacement self-test may use the "
              "signed-bias statistic only if yes)", "",
              "**Signed bias of the CLEAN arms (iso1024 blocks, grid steps):** " + "; ".join(
                  f"{a}: mean {v['mean']}, most negative {v['most_negative']}, most positive {v['most_positive']}, positive share {v['positive_share']}, "
                  f"negative share {v['negative_share']}" for a, v in sb.items()), ""]
    L += ["Rules: `serving/m0_20261104_gate/PREREG_v3.md` on top of v2 / v1 (sealed). "
         "Raw tables: `03_measure/run/items/` (per item: JSON, `_rows.csv.gz`, `_blocks.csv`).", "", f"- fetch: {out['fetch']}", f"- cleanup receipt: {cr}", ""]
    if inc:
        L += ["## Incomplete (no verdict)", ""] + [f"- {x}" for x in inc[:60]] + [""]
    if "claims" in out:
        cl = out["claims"]
        L += ["## Cause, per failing instance (PREREG_v2 6)", "", f"- classes {cl['C1']['classes']}; C1 holds: **{cl['C1']['holds']}**", "",
              "| item | case | gate | value | all one-step removed | dominant only removed | bound | share | M0d / stock dom steps | others differing | class |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        L += [f"| {x['item']} | {x['case']} | {x['gate']} | {x['value']:.4e} | {x['cf_all_one_step']:.4e} | {x['cf_dominant_only']:.4e} | {x['bound']} | "
              f"{x['share']:.3f} | {x['m0d_dom_steps']} / {x['stock_dom_steps']} | {x['others_differing']} | {x['class']} |" for x in cl["C1"]["instances"]]
        L += ["", f"- C2 every stock gate failure removed by its one-step disagreements: **{cl['C2']['holds']}** ({len(cl['C2']['stock_gate_failures'])} stock failures)",
              f"- C3 (REPORT ONLY) dominant one-step flip rate M0d / stock {cl['C3']['m0d_over_stock']} (rates {cl['C3']['rate']}; within [1/4, 4]: {cl['C3']['within_band']})",
              f"- no-local-routes exact zero (M0d): **{cl['EMPTY']['holds']}** {cl['EMPTY']['violations'][:3]}",
              f"- module gate failures over all items and cases: {cl['module_gate_failures']}; not reproduced: {out['not_reproduced']}", "",
              "## Separation at achieved dose (PREREG_v2 5, R = 4, two-sided bias)", "",
              "| defect | unit | doses in band | statistic | weakest defect | worst noise | ratio | separates |", "|---|---|---|---|---|---|---|---|"]
        for n, v in out["separation"]["defects"].items():
            for s, x in v["stats"].items():
                L.append(f"| {n} | {v['unit']} | {v['doses_in_band']} | {s} | {x['weakest_defect']} | {x['worst_noise']:.4g} | {x['ratio']:.3g} | {x['separates']} |")
        L += ["", f"- caught: {({n: v['caught'] for n, v in out['separation']['defects'].items()})}",
              f"- K-expert / K-expert-neg nominal band [0.5, 2] x 3.8e-3 (REPORT ONLY): "
              f"{({n: v['report_only_nominal_band'] for n, v in out['separation']['defects'].items() if v['report_only_nominal_band']})}",
              "- CANDIDATE bounds (sqrt rule; encode NO false-fallback budget; not deployable from this batch): "
              f"{out['separation']['candidate_bounds']}", f"- signed iso1024 block bias per arm (grid steps): {out['noise']['signed_block_bias']}", ""]
    (root / "SUMMARY.md").write_text("\n".join(L) + "\n")
    print(verdict)
    return rc


if __name__ == "__main__":
    sys.exit(main())
