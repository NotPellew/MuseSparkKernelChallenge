#!/usr/bin/env python3
"""v27 SPEED erratum check, rule E-D (serving/m0e_20261114_v27/DECISION_fable_v27.md section 4). Read-only, stdlib only.

  python3 -I -B speed_erratum_check.py --packet serving/m0e_20261114_v27 --results <the directory that holds 50_v2e/>

E-D is read from the RAW records (50_v2e/num/run/stage_num.json, 50_v2e/stock/run/stage_stock.json), never from the
scorer's report. The sealed SPEED word is read from 50_v2e/v2e_report.json, and from verdicts.json when it is there.
  E-D1: every item of manifest/items_ext.json has num.items[<item>].layer.fast = true;
  E-D2: for every item and dispatch shape T, num.loaded has a well-formed md5 for x_<T>, ids_<item>_<T>_U and
        tw_<item>_<T>_U, each equal to the md5 the stock stage wrote (stock.inputs).
E-D can only withdraw a sealed GO / STOP / BETWEEN (-> INCOMPLETE). It never makes a verdict better.
Prints one JSON object. Exit 0: the sealed SPEED word stands. Exit 3: SPEED is INCOMPLETE by the erratum. Any other exit:
the check did not run, and a sealed GO / STOP / BETWEEN is not accepted until it has.
"""
import argparse
import json
import re
import sys
from pathlib import Path

T_DISPATCH = (753, 3012, 4096, 6144, 8192, 8704, 12288, 16384)   # the sealed dispatch shapes (PREREG 0.X, 4.3, S3)
N_ITEMS = 8                                                      # the sealed item list (manifest/items_ext.json)
WORDS = ("GO", "STOP", "BETWEEN")                                # the only words E-D can withdraw
MD5 = re.compile(r"[0-9a-f]{32}")


def load(p: Path) -> dict:
    try:
        v = json.loads(p.read_text())
        return v if isinstance(v, dict) else {}
    except (OSError, ValueError):
        return {}


def dig(o, *keys):
    for k in keys:
        if not isinstance(o, dict):
            return None
        o = o.get(k)
    return o


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--packet", required=True, type=Path)
    ap.add_argument("--results", required=True, type=Path)
    a = ap.parse_args()
    tags = [it["tag"] for it in json.loads((a.packet / "manifest/items_ext.json").read_text())["items"]]
    x = a.results / "50_v2e"
    num, stock, rep = load(x / "num/run/stage_num.json"), load(x / "stock/run/stage_stock.json"), load(x / "v2e_report.json")
    vpath = a.results / "verdicts.json"
    ver = load(vpath) if vpath.exists() else None

    def same(key) -> bool:
        r, w = dig(num, "loaded", key), dig(stock, "inputs", key)
        return isinstance(r, str) and isinstance(w, str) and MD5.fullmatch(r) is not None and r == w

    items = {}
    for tag in tags:
        keys = [f"x_{T}" for T in T_DISPATCH] + [f"{k}_{tag}_{T}_U" for T in T_DISPATCH for k in ("ids", "tw")]
        bad = [k for k in keys if not same(k)]
        items[tag] = {"D1_fast_true": dig(num, "items", tag, "layer", "fast") is True, "D2_digests_ok": not bad,
                      "D2_bad": len(bad), "D2_first_bad": bad[:3]}
    holds = len(tags) == N_ITEMS and all(v["D1_fast_true"] and v["D2_digests_ok"] for v in items.values())
    sealed = dig(rep, "speed", "status") or "NOT RUN"
    ext = dig(rep, "extension", "status")
    notes = []
    if ver is not None and ver.get("speed") != sealed:
        reported = "INCOMPLETE (erratum E-D: the sealed files disagree on SPEED)"
        notes.append(f"v2e_report.json says {sealed!r}, verdicts.json says {ver.get('speed')!r}")
    elif sealed in WORDS and not holds:
        reported = "INCOMPLETE (erratum E-D)"
        notes.append("a sealed GO / STOP / BETWEEN without E-D: not a record the sealed probe writes; report it to T3")
    else:
        reported = sealed
    if ext == "PASS" and not holds:
        notes.append("UNEXPECTED: EXTENSION PASS while E-D fails: a defect of the scorer or of this check; stop and report")
    out = {"check": "v27 SPEED erratum E-D", "results": str(a.results), "items": items, "E_D_holds": holds,
           "sealed_speed": sealed, "verdicts_speed": None if ver is None else ver.get("speed"), "extension": ext,
           "stage3": None if ver is None else ver.get("stage3"), "speed_as_reported": reported, "notes": notes}
    print(json.dumps(out, indent=1))
    return 0 if reported == sealed and not notes else 3


if __name__ == "__main__":
    sys.exit(main())
