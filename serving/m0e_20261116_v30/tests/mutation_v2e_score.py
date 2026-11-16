#!/usr/bin/env python3
"""Mutation test of box/v2e_score.py on its INPUTS (the v26 extension's scorer; v24's mutation_mem_report.py method): every
leaf of the clean PASS / GO record set (tests/fixtures_v2e_score.py's world: the first item of the num and stock records,
the global B1 / B2 / K1 records, and two cells and the first item's loads of each timing block) is mutated destructively
in turn: deleted, set to null, a string, a bool, a list, a float for an int, negative, NaN, infinite; lists also lose,
repeat or reverse an element, or become empty. A mutant may keep EXTENSION PASS only when the extension does not judge its field, and SPEED GO only when
the speed verdict does not (judged(): REPORT_ONLY fields neither); any other is a false PASS / GO. No mutant may crash the scorer. CPU, stdlib only.
v27 (Sol's v26 QA, B1-B3): the roots also cover the loaded maps (num's whole; each timing block's for x and the first item),
the stock inputs (x and the first item), and the stock / num / timing records' provenance fields (tree map, configuration,
completion); v28 (Fable's v27 design call section 8): PAIR mutants for every item, its num layer flag set false, its
layer record removed, or its whole num record removed, each TOGETHER with all its digests (num's loaded keys naming it):
none may keep EXTENSION PASS or SPEED GO; a positive "den" is also scaled (x 4, / 100, one ulp up), a B record's ref_den entry likewise, and an md5
string replaced by another well-formed md5. The stock and num records now gate speed too (B3).
v29 (the v2f extension, PREREG section 0): the v29 layout (arms L / G / H / G2 / D, sets U / S / Z / R, plants with their
effect records); the roots add a Z cell at the large rule shape; v28's S3 (the dispatch rule) is gone, so num's item records
(the layer flag, the PAIR mutants) are judged by the extension only: speed reads them nowhere (fixtures V9-V12).
  python3 -I -B serving/m0e_20261116_v30/tests/mutation_v2e_score.py [--jobs 6]"""
import argparse
import importlib.util
import json
import math
import sys
import traceback
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("fixtures_v2e_score", HERE / "fixtures_v2e_score.py")
FX = importlib.util.module_from_spec(spec)
spec.loader.exec_module(FX)   # (it sets TEST M1 bounds while the analytic peaks are unset; see its header)
TAG = FX.ITEMS["items"][0]["tag"]
# fields the scorer records or reports but never judges
REPORT_ONLY = (("num", "items", TAG, "layer", "hook_s"), ("num", "items", TAG, "layer", "defines"), ("num", "items", TAG, "layer", "local_start"),
               ("num", "items", TAG, "zero_L"), ("stock", "items", TAG, "timing"), ("stock", "items", TAG, "aa"), ("stock", "items", TAG, "phase_s"),
               ("stock", "items", TAG, "seconds"), ("stock", "items", TAG, "layer", "eligible"), ("stock", "items", TAG, "layer", "hook_s"),
               ("stock", "items", TAG, "cases", "*", "nonfinite"), ("num", "b2", "*", "eager_vs_stock_tree"), ("num", "k1", "*", "seconds"),
               ("time", "layers", TAG, "seconds"), ("time", "cells", "*", "wall_ms"), ("num", "items", TAG, "dispatch", "*", "nonfinite"),
               ("num", "items", TAG, "cases", "*", "zero_L"), ("num", "items", TAG, "k2", "zero_L"), ("num", "items", TAG, "seconds"),
               ("num", "items", TAG, "m1", "*", "allocated_after_report"), ("num", "b1", "*", "replay_rowmax"), ("num", "b2", "*", "replay_rowmax"),
               ("num", "b2", "*", "mismatch_replays"))   # B2 is judged on the distances; its bit counts must only be well formed
# v27: the eager A/A pairs are judged (their norms must be the reference's, B1); their distances stay report only
REPORT_ONLY += (("num", "b1", "*", "eager_aa", "*", "num"), ("num", "b2", "*", "eager_aa", "*", "num"),
                ("num", "b1", "*", "eager_aa", "*", "rowmax"), ("num", "b2", "*", "eager_aa", "*", "rowmax"),
                ("num", "b1", "*", "eager_aa", "*", "rowmax_token"), ("num", "b2", "*", "eager_aa", "*", "rowmax_token"),
                ("num", "b1", "*", "eager_aa", "*", "b_zero_rows_a_nonzero"), ("num", "b2", "*", "eager_aa", "*", "b_zero_rows_a_nonzero"),
                ("num", "b1", "*", "eager_aa", "*", "nonfinite_a"), ("num", "b2", "*", "eager_aa", "*", "nonfinite_a"),
                ("num", "b1", "*", "eager_aa", "*", "bits_equal"), ("num", "b2", "*", "eager_aa", "*", "bits_equal"))
# v29: fields no rule reads: Q-N0's matrix shape and layout flag (the decoder is compared bit for bit on the item's own
# tensors, whatever their shape); K2's HH self-pair norm (num 0, bits equal: the norm enters no ratio); K2's plants (none
# expected; a non-dict reads as none); K2's hot lists (whether H decodes in a split pass is report only, v2f's R8; G's
# must name no expert, and a mutant that adds one is caught)
REPORT_ONLY += (("num", "items", TAG, "qn0", "gate_up", "rows"), ("num", "items", TAG, "qn0", "gate_up", "cols"),
                ("num", "items", TAG, "qn0", "down", "rows"), ("num", "items", TAG, "qn0", "down", "cols"), ("num", "items", TAG, "qn0", "sc6"),
                ("num", "items", TAG, "k2", "pairs", "HH", "den"), ("num", "items", TAG, "k2", "plants"),
                ("num", "items", TAG, "k2", "arms", "H", "hot", "hot"), ("num", "items", TAG, "k2", "arms", "G", "hot", "hot"),
                ("num", "items", TAG, "cases", "*", "arms", "L", "hot"))   # L (the chunk loop) is not run under the decode-once counter: {}
PROV = ("loaded", "tree_files", "cfg", "config_file", "verdict", "stopped")
NUM_READS = FX.SC.reads_num(FX.world()["num"])
TIME_READS = FX.SC.reads_time(FX.world()["time_b1"])


def judged(path) -> set:
    """Which verdict judges this field: {"ext"} (the extension, 4.4-4.6), {"speed"} (4.3), both, or none (report only)."""
    if path[0] == "PAIR":   # v28: an item's layer record and its digests together; v29: the extension (no S3)
        return {"ext"}
    if report_only(path):
        return set()
    if path[0].startswith("time_"):
        return {"speed"}
    if path[0] == "num":
        if path[1] in PROV:
            return {"ext", "speed"}   # v27 B3: num's identity and provenance gate both
        return {"ext"}   # v29: num's item records (layer flag included) only the extension reads
    if path[0] == "stock":
        if path[1] == "wgs_package_present":
            return {"ext"}
        if len(path) == 3 and path[1] == "inputs":   # v27: an input is judged by each verdict whose stages read it
            return {v for v, reads in (("ext", NUM_READS), ("speed", NUM_READS | TIME_READS)) if path[2] in reads}
        if len(path) <= 3:
            return {"ext", "speed"}
        sub = path[3]
        if sub == "routes":
            if len(path) == 4:
                return {"ext", "speed"}
            T, rs = path[4].split("_")[1], path[4].split("_")[2]
            if rs == "A":
                return {"ext"}
            numcase = int(T) in FX.CFG["rule_shapes"] and rs in FX.CFG["num_sets"]   # v29: the num cases' shapes and sets
            return {"ext", "speed"} if numcase else {"speed"}
        if sub in ("cases", "layer"):
            return {"ext", "speed"}   # v27 B3: the stock layers' identity and the M outputs' md5s (num's provenance) gate both
    return {"ext", "speed"}


def report_only(path) -> bool:
    p = ("time",) + path[1:] if path[0].startswith("time_") else path
    for pat in REPORT_ONLY:
        if len(p) >= len(pat) and all(a == "*" or a == b for a, b in zip(pat, p)):
            return True
    return False


def leaves(obj, path):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from leaves(v, path + (k,))
    elif isinstance(obj, list) and obj and not all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in obj):
        for i, v in enumerate(obj):
            yield from leaves(v, path + (i,))
    yield path, obj


def roots(w):
    num, stock = w["num"], w["stock"]
    yield ("num", "items", TAG), num["items"][TAG]
    for k in ("b1", "b2", "b2_layer", "k1") + PROV:
        yield ("num", k), num[k]
    yield ("stock", "items", TAG), stock["items"][TAG]
    for k in ("wgs_package_present", "tree_files", "cfg", "config_file", "verdict", "stopped"):
        yield ("stock", k), stock[k]
    yield ("stock", "inputs"), {k: v for k, v in stock["inputs"].items() if k.startswith("x_") or f"_{TAG}_" in k}
    for name, _ in FX.SC.BLOCKS:
        for cell in (f"{TAG}|U|16384", f"{TAG}|S|8192", f"{TAG}|Z|16384"):   # v29: + Z (Q-S3)
            yield (name, "cells", cell), w[name]["cells"][cell]
        yield (name, "layers", TAG), w[name]["layers"][TAG]
        yield (name, "order"), w[name]["order"]
        yield (name, "loaded"), {k: v for k, v in w[name]["loaded"].items() if k.startswith("x_") or f"_{TAG}_" in k}
        for k in ("tree_files", "cfg", "config_file", "verdict", "stopped"):
            yield (name, k), w[name][k]


def mutations(v, key=None):
    out = [("delete", None), ("null", None), ("string", "x"), ("bool", True), ("list", [1])]
    if key == "den" and isinstance(v, float) and v > 0:   # v27 B1: positive, well-formed, inconsistent with the reference
        out += [("scale x4", v * 4), ("scale /100", v / 100), ("one ulp up", math.nextafter(v, math.inf))]
    if key == "ref_den" and isinstance(v, list) and v:
        out += [("first x4", [v[0] * 4] + v[1:]), ("last /100", v[:-1] + [v[-1] / 100])]
    if isinstance(v, str) and FX.SC.MD5_RE.fullmatch(v):   # v27 B2 / B3: another well-formed digest
        out.append(("other md5", "0" * 32 if v != "0" * 32 else "1" * 32))
    if isinstance(v, bool):
        out.append(("flip", not v))
    elif isinstance(v, int):
        out += [("float", v + 0.5), ("negative", -abs(v) - 1)]
    elif isinstance(v, float):
        out += [("negative", -abs(v) - 1.0), ("nan", float("nan")), ("inf", float("inf"))]
    elif isinstance(v, list) and v:
        out += [("drop_last", v[:-1]), ("repeat_first", [v[0]] + v), ("empty", [])] + ([("reverse", v[::-1])] if v != v[::-1] else [])
    elif isinstance(v, dict):
        out.append(("empty", {}))
    return out


def get(w, path):
    o = w
    for k in path:
        o = o[k]
    return o


def one(args):
    path, label = args
    w = FX.world()
    try:
        parent = get(w, path[:-1])
        v = parent[path[-1]]
        new = dict(mutations(v, path[-1]))[label] if label != "delete" else None
        if label == "delete":
            if isinstance(parent, dict):
                del parent[path[-1]]
            else:
                parent.pop(path[-1])
        else:
            if type(new) is type(v) and new == v and not (isinstance(v, float) and math.isnan(new)):
                return ("noop", path, label, None)
            parent[path[-1]] = new
        r = FX.score(w)
        e, s = r["extension"]["status"], r["speed"]["status"]
        return ("ok", path, label, (e, s))
    except Exception:  # noqa: BLE001
        return ("crash", path, label, traceback.format_exc()[-400:])


PAIRS = ("flag false", "layer record absent", "item record absent")


def pair_one(args):
    """v28: an item's num layer record and its digests mutated together (Sol's v27 B1 class)."""
    tag, kind = args
    w = FX.world()
    try:
        rec = w["num"]["items"][tag]
        if kind == "flag false":
            rec["layer"]["fast"] = False
        elif kind == "layer record absent":
            rec.pop("layer")
        else:
            w["num"]["items"].pop(tag)
        for k in [k for k in w["num"]["loaded"] if f"_{tag}_" in k]:
            w["num"]["loaded"].pop(k)
        r = FX.score(w)
        return ("ok", ("PAIR", tag), kind, (r["extension"]["status"], r["speed"]["status"]))
    except Exception:  # noqa: BLE001
        return ("crash", ("PAIR", tag), kind, traceback.format_exc()[-400:])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=6)
    a = ap.parse_args()
    base = FX.score(FX.world())
    if (base["extension"]["status"], base["speed"]["status"]) != ("PASS", "GO"):
        print("the clean world is not PASS / GO: no mutation test")
        return 1
    w = FX.world()
    work = []
    for rpath, robj in roots(w):
        for path, v in leaves(robj, rpath):
            if path == rpath and len(path) < 3:
                pass
            for label, _ in mutations(v, path[-1]):
                work.append((path, label))
    with Pool(a.jobs) as pool:
        res = pool.map(one, work, chunksize=8)
        pairs = pool.map(pair_one, [(it["tag"], k) for it in FX.ITEMS["items"] for k in PAIRS])
    res += pairs
    n = sum(1 for r in res if r[0] != "noop")
    crashes = [r for r in res if r[0] == "crash"]
    fp = [r for r in res if r[0] == "ok" and r[3][0] == "PASS" and "ext" in judged(r[1])]
    fg = [r for r in res if r[0] == "ok" and r[3][1] == "GO" and "speed" in judged(r[1])]
    kept = sum(1 for r in res if r[0] == "ok" and ((r[3][0] == "PASS" and "ext" not in judged(r[1])) or (r[3][1] == "GO" and "speed" not in judged(r[1]))))
    for r in (crashes + fp + fg)[:20]:
        print(r[0] if r in crashes else ("FALSE PASS" if r in fp else "FALSE GO"), r[1], r[2], str(r[3])[:200])
    print(f"pair mutants (v28; v29: judged by the extension) {len(pairs)}: " + ", ".join(sorted({f'{r[2]}: {r[3][0]} / {r[3][1]}' for r in pairs if r[0] == 'ok'})))
    print(f"mutants {n}: kept PASS / GO on report-only fields {kept}, false PASS {len(fp)}, false GO {len(fg)}, crashes {len(crashes)}")
    out = HERE / "out"
    out.mkdir(exist_ok=True)
    (out / "mutation_v2e_score.json").write_text(json.dumps({"mutants": n, "false_pass": [list(map(str, r[1:3])) for r in fp],
                                                             "false_go": [list(map(str, r[1:3])) for r in fg], "crashes": len(crashes)}, indent=1) + "\n")
    if fp or fg or crashes:
        print("M0E_V2E_SCORE_MUTATION FAIL")
        return 1
    print(f"M0E_V2E_SCORE_MUTATION OK: {n} mutants, 0 false PASS, 0 false GO, 0 crashes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
