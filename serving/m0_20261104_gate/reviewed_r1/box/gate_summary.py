#!/usr/bin/env python3
"""Gate measurement summary (stdlib only): applies PREREG.md's fixed rules to the raw tables; writes SUMMARY.md and
summary.json next to them. It never calls an incomplete run complete.

  python3 -I serving/m0_20261104_gate/box/gate_summary.py --results <dir>

Exit: 0 SUPPORTS THE FIX; 1 DOES NOT SUPPORT THE FIX (incl. not reproduced) -> T3 stops, goes to Yannic; 3 INCOMPLETE (no
verdict); 4 the fetch failed closed (no verdict; tell T3).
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
R = 4.0                     # PREREG 5: the required separation factor
CASES = [f"T{t}" for t in (1, 2, 3, 4, 5, 6, 7, 8, 16, 17, 32, 128, 256, 385, 400)] + ["iso32", "iso128", "iso1024"]
BATCH_CASES = ("T128", "T256", "T385", "T400", "iso128", "iso1024")
ROWS_PER_ITEM = 2 * (sum((1, 2, 3, 4, 5, 6, 7, 8, 16, 17, 32, 128, 256, 385, 400)) + 32 + 128 + 1024)
REQUIRED = {"Q-expert": "block", "K-expert": "block", "K-scale16": "block", "Q-row": "row", "O-group16": "row"}
REPORT_ONLY = ("K-scale1", "K-scale16-mid", "O-elem4", "Q-expert-iso32")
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
        p = root / "03_measure/run/items" / f"{tag}.json"
        try:
            d["recs"][tag] = json.loads(p.read_text())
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
    for tag, rec in d["recs"].items():
        for c in CASES + ["pooled"]:
            if not all(a in rec.get("cases", {}).get(c, {}) for a in ("m0d", "stock")):
                why.append(f"{tag}: case {c} incomplete")
        names = {x.get("defect") for x in rec.get("defects", [])}
        miss = [n for n in list(REQUIRED) + list(REPORT_ONLY) if n not in names]
        if miss:
            why.append(f"{tag}: defects missing {miss}")
        if tag in d["rows"] and len(d["rows"][tag]) != ROWS_PER_ITEM:
            why.append(f"{tag}: {len(d['rows'][tag])} row lines, {ROWS_PER_ITEM} planned")
        if tag in d["blocks"] and len(d["blocks"][tag]) != 2 * 3 * 32:
            why.append(f"{tag}: {len(d['blocks'][tag])} block lines, 192 planned")
    return why


def claims(d: dict) -> dict:
    """PREREG 6: C1 (M0d's failing gates are one-ULP rounding), C2 (stock's failures too), C3 (stock shows the mechanism)."""
    c1, c2 = [], []
    stock_dom, m0d_dom = 0, 0
    fails = {"m0d": 0, "stock": 0}
    for it in d["items"]:
        tag = f"L{it['layer']}.r{it['rank']}"
        rec = d["recs"][tag]
        for f in it["failing"]:
            got = [g for g in rec["cases"][f["case"]]["m0d"]["fails"] if g["gate"] == f["gate"]]
            ok = bool(got) and got[0]["cf_passes"]
            c1.append({"item": tag, "case": f["case"], "gate": f["gate"], "batch_value": f["value"], "value": got[0]["value"] if got else None,
                       "cf_value": got[0]["cf_value"] if got else None, "bound": f["bound"], "explained": ok})
        for case, c in rec["cases"].items():
            for arm in ("m0d", "stock"):
                fails[arm] += len(c[arm]["fails"])
            for g in c["stock"]["fails"]:
                c2.append({"item": tag, "case": case, **g})
            if case != "pooled":
                stock_dom += c["stock"]["dominant_1ulp_rows"]
                m0d_dom += c["m0d"]["dominant_1ulp_rows"]
    return {"C1": {"holds": all(x["explained"] for x in c1) and len(c1) == sum(len(i["failing"]) for i in d["items"]), "instances": c1},
            "C2": {"holds": all(x["cf_passes"] for x in c2), "stock_gate_failures": c2},
            "C3": {"holds": stock_dom >= 1, "stock_dominant_1ulp_rows": stock_dom, "m0d_dominant_1ulp_rows": m0d_dom},
            "module_gate_failures": fails}


def noise(d: dict) -> dict:
    """PREREG 5: the worst legitimate value of each statistic per unit, over both arms, every item and case."""
    nz = {("row", s): 0.0 for s in ("bias", "excess", "ulpmax")}
    nz.update({("block", s): 0.0 for s in ("bias", "excess", "ulpmax")})
    nz[("row", "batch")] = nz[("block", "batch")] = 0.0
    bias = {"m0d": [], "stock": []}
    for tag, rows in d["rows"].items():
        for x in rows:
            for s in ("excess", "ulpmax"):
                v = num(x[s])
                if v is not None:
                    nz[("row", s)] = max(nz[("row", s)], v)
            b = num(x["bias"])
            if b is not None:
                nz[("row", "bias")] = max(nz[("row", "bias")], abs(b))
    for tag, blocks in d["blocks"].items():
        for x in blocks:
            if x["case"] != "iso1024":
                continue
            for s in ("excess", "ulpmax"):
                nz[("block", s)] = max(nz[("block", s)], num(x[s]) or 0.0)
            b = num(x["bias"]) or 0.0
            nz[("block", "bias")] = max(nz[("block", "bias")], abs(b))
            bias[x["arm"]].append(b)
    for tag, rec in d["recs"].items():
        for case in BATCH_CASES:
            for arm in ("m0d", "stock"):
                v = rec["cases"][case][arm]["batch"]["rel"]
                nz[("row", "batch")] = nz[("block", "batch")] = max(nz[("row", "batch")], v)
    sysb = {a: {"blocks": len(v), "mean": (sum(v) / len(v)) if v else None, "positive_share": (sum(1 for b in v if b > 0) / len(v)) if v else None,
                "max_abs": max((abs(b) for b in v), default=None)} for a, v in bias.items()}
    return {"max": {f"{u}:{s}": v for (u, s), v in nz.items()}, "systematic_block_bias": sysb}


def separation(d: dict, nzmax: dict) -> dict:
    out = {}
    for name, unit in REQUIRED.items():
        inst = [x for rec in d["recs"].values() for x in rec["defects"] if x["defect"] == name]
        per = {}
        for s in STATS:
            key = "batch_rel" if s == "batch" else s
            vals = [x.get(key) for x in inst]
            vals = [v if isinstance(v, (int, float)) and v is not None and math.isfinite(v) else None for v in vals]
            dmin = min((v for v in vals if v is not None), default=None) if all(v is not None for v in vals) else None
            nmax = nzmax[f"{unit}:{s}"]
            ratio = (dmin / nmax if nmax > 0 else math.inf) if dmin is not None and dmin > 0 else 0.0
            per[s] = {"weakest_defect": dmin, "worst_noise": nmax, "ratio": ratio, "separates": ratio >= R, "instances": len(inst)}
        out[name] = {"unit": unit, "stats": per, "caught": any(v["separates"] for v in per.values()) and len(inst) == len(d["recs"])}
    bounds = {}
    for s in STATS:
        for unit in ("row", "block"):
            caught = [out[n]["stats"][s]["weakest_defect"] for n, u in REQUIRED.items() if u == unit and out[n]["stats"][s]["separates"]]
            if caught:
                bounds[f"{unit}:{s}"] = math.sqrt(nzmax[f"{unit}:{s}"] * min(caught))   # PREREG 5: the future bound formula
    return {"defects": out, "future_bounds": bounds}


def report_only(d: dict) -> dict:
    return {n: [{"item": f"L{rec['layer']}.r{rec['rank']}", **{k: x.get(k) for k in ("unit", "rel", "excess", "bias", "ulpmax", "batch_rel", "achieved_rel")}}
                for rec in d["recs"].values() for x in rec["defects"] if x["defect"] == n] for n in REPORT_ONLY}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--manifest-dir", default=str(GATE / "manifest"), help="another dir only in the CPU fixtures")
    a = ap.parse_args(argv)
    root = Path(a.results)
    out = {"generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "prereg": "serving/m0_20261104_gate/PREREG.md"}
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
        out["claims"] = claims(d)
        nz = noise(d)
        out["noise"] = nz
        out["separation"] = separation(d, nz["max"])
        out["report_only_defects"] = report_only(d)
        out["not_reproduced"] = nr
        cl = out["claims"]
        caught = all(v["caught"] for v in out["separation"]["defects"].values())
        if nr:
            verdict, rc = f"DOES NOT SUPPORT THE FIX: {len(nr)} items did not reproduce the batch's gate values; go to Yannic", 1
        elif not (cl["C1"]["holds"] and cl["C2"]["holds"] and cl["C3"]["holds"]):
            verdict, rc = "DOES NOT SUPPORT THE FIX: M0d / stock do not behave as the one-ULP rounding claim says; go to Yannic", 1
        elif not caught:
            verdict, rc = "DOES NOT SUPPORT THE FIX: a required planted defect is not separated from legitimate noise by any candidate statistic; go to Yannic", 1
        else:
            verdict, rc = "SUPPORTS THE FIX (PREREG.md rules met)", 0
    out["verdict"], out["exit"], out["incomplete"] = verdict, rc, inc
    (root / "summary.json").write_text(json.dumps(out, indent=1, default=str))
    L = [f"# Gate measurement summary ({out['generated_utc']})", "", f"**{verdict}**", "", "Rules: `serving/m0_20261104_gate/PREREG.md` (sealed). "
         "Raw tables: `03_measure/run/items/` (per item: JSON, `_rows.csv.gz`, `_blocks.csv`).", ""]
    L += [f"- fetch: {out['fetch']}", f"- cleanup receipt: {cr}", ""]
    if inc:
        L += ["## Incomplete (no verdict)", ""] + [f"- {x}" for x in inc[:60]] + [""]
    if "claims" in out:
        cl = out["claims"]
        L += ["## Claims (PREREG 6)", "", f"- C1 M0d failing gates explained by one-ULP disagreements: **{cl['C1']['holds']}**", "",
              "| item | case | gate | batch value | measured | without one-ULP diffs | bound | explained |", "|---|---|---|---|---|---|---|---|"]
        L += [f"| {x['item']} | {x['case']} | {x['gate']} | {x['batch_value']:.4e} | {x['value'] if x['value'] is None else format(x['value'], '.4e')} | "
              f"{x['cf_value'] if x['cf_value'] is None else format(x['cf_value'], '.4e')} | {x['bound']} | {x['explained']} |" for x in cl["C1"]["instances"]]
        L += ["", f"- C2 every stock gate failure explained the same way: **{cl['C2']['holds']}** ({len(cl['C2']['stock_gate_failures'])} stock gate failures)",
              f"- C3 stock shows dominant-element one-ULP disagreements: **{cl['C3']['holds']}** (stock rows {cl['C3']['stock_dominant_1ulp_rows']}, "
              f"M0d rows {cl['C3']['m0d_dominant_1ulp_rows']})", f"- module gate failures over all items and cases: {cl['module_gate_failures']}",
              f"- not reproduced: {out['not_reproduced']}", "", "## Separation (PREREG 5, R = 4)", "",
              "| defect | unit | statistic | weakest defect | worst noise | ratio | separates |", "|---|---|---|---|---|---|---|"]
        for n, v in out["separation"]["defects"].items():
            for s, x in v["stats"].items():
                L.append(f"| {n} | {v['unit']} | {s} | {x['weakest_defect']} | {x['worst_noise']:.4g} | {x['ratio']:.3g} | {x['separates']} |")
        L += ["", f"- caught: {({n: v['caught'] for n, v in out['separation']['defects'].items()})}",
              f"- future bounds by PREREG 5's formula (report): {out['separation']['future_bounds']}",
              f"- systematic block bias (iso1024, grid steps): {out['noise']['systematic_block_bias']}", ""]
    (root / "SUMMARY.md").write_text("\n".join(L) + "\n")
    print(verdict)
    return rc


if __name__ == "__main__":
    sys.exit(main())
