#!/usr/bin/env python3
"""Fixtures for box/v2e_score.py (the v26 stage 3 extension's scorer; PREREG_m0e.md section 0.X). CPU, stdlib only:
fabricated raw records in the probe's layout (box/v2e_probe.py) at the SEALED configuration (8 items, 8 shapes, 3 sets,
3 timing blocks with their P4 logs), written to a temp results dir, scored by the real scorer. The clean set is
EXTENSION PASS and SPEED GO; every case changes one thing and states the verdict it must give. Bounds are tested on both
sides; the verdict precedence (INVALID > FAIL > INCOMPLETE > PASS; INCOMPLETE > INVALID > STOP > GO > BETWEEN) too.
  python3 -I -B serving/m0e_20261116_v28/tests/fixtures_v2e_score.py"""
import copy
import hashlib
import importlib.util
import json
import math
import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PKT = HERE.parent
SC_PATH = Path(os.environ.get("M0E_V2E_SCORE_PATH") or PKT / "box/v2e_score.py")
spec = importlib.util.spec_from_file_location("v2e_score", SC_PATH)
SC = importlib.util.module_from_spec(spec)
spec.loader.exec_module(SC)
# M1's bounds come from the v2e builder's analytic bounds (box/v2e_score.py M1_ANALYTIC, set from the frozen packet's REPORT
# section 4b; M1t checks T3's values). An unset scorer reads M1 as INCOMPLETE (case M1u) and the seal refuses it; if this
# file is ever run on an unset scorer, the other cases run on these TEST values, stated as such.
M1_SEALED = dict(SC.M1_ANALYTIC)
if any(v is None for v in SC.M1_ANALYTIC.values()):
    SC.M1_ANALYTIC = {"U": 410_000_000, "A": 310_000_000}   # TEST values only (not the pre-registered ones)
CFG = copy.deepcopy(SC.CFG)
ITEMS = json.loads((PKT / "manifest/items_ext.json").read_text())
K_ITEM = ITEMS["k_item"]
RESULTS = []
S16 = [11059, 3799, 3496, 1748, 1004, 727, 268, 216, 83, 50, 25, 24, 19, 12, 2, 1]


def check(name, cond, detail=""):
    RESULTS.append(bool(cond))
    print(f"{'OK  ' if cond else 'FAIL'} {name}" + (f"  [{str(detail)[:300]}]" if detail else ""), flush=True)


def h(s) -> str:
    return hashlib.md5(str(s).encode()).hexdigest()


def trees():
    tm = {ln.split("  ", 1)[1]: ln.split("  ", 1)[0] for ln in (PKT / "manifest/tree_m0e.md5").read_text().splitlines()}
    base = {ln.split("  ", 1)[1]: ln.split("  ", 1)[0] for ln in (PKT / "manifest/base_297e54fd.md5").read_text().splitlines()}
    return {k: base.get(k) for k in tm}, tm


def counts(T, rs):
    if rs == "S":
        c = [int(round(x * T / 16384)) for x in S16] + [0] * 16
    elif rs == "A":
        c = [T // 4] * 32
    else:
        c = [T // 32 + (1 if e < T % 32 else 0) for e in range(32)]
    return c


def g_rows(c):
    rows = sum(64 * math.ceil(x / 64) for x in c)
    return [min(384, rows - a) for a in range(0, rows, 384)]


def chunk(T):
    return [min(384, T - a) for a in range(0, T, 384)]


def pair(d, rowmax=0.05, rows=8192, zero=100, den=1.0e6):
    return {"num": d * d * den, "den": den, "rowmax": rowmax, "rowmax_token": 3, "rows": rows, "b_zero_rows": zero,
            "b_zero_rows_a_nonzero": 0, "nonfinite_a": 0, "nonfinite_b": 0, "bits_equal": d == 0}


def case(T, rs, defects=True):
    c = {"counts": counts(T, rs), "launch_rows_L": chunk(T), "launch_rows_G": g_rows(counts(T, rs)), "plan_calls": 1,
         "plan_rows": [sum(64 * math.ceil(x / 64) for x in counts(T, rs))],
         "GM": pair(0.0105, 0.06, T), "LM": pair(0.01, 0.05, T), "GL": pair(0.004, 0.02, T), "LL": pair(0.0, 0.0, T),
         "zero_G": {"tokens_no_local": 100, "rows_not_plus_zero": 0, "nonfinite": 0},
         "zero_L": {"tokens_no_local": 100, "rows_not_plus_zero": 0, "nonfinite": 0}}
    if defects:
        c["defects"] = {k: {"applied": 64, "DL": pair(0.5, 0.9, T)} for k in ("pos_shift", "ybuf_skip", "slot_swap")}
    return c


def world():
    stock_tree, patched_tree = trees()
    base = {"verdict": "DONE", "stopped": None, "config_file": None, "cfg": copy.deepcopy(CFG)}
    inputs = {f"x_{T}": h(("x", T)) for T in CFG["shapes"]}
    stock = dict(copy.deepcopy(base), stage="stock", tree_files=dict(stock_tree), wgs_package_present=False, inputs=inputs, items={})
    num = dict(copy.deepcopy(base), stage="num", tree_files=dict(patched_tree), items={}, loaded={})
    for it in ITEMS["items"]:
        tag = it["tag"]
        srec = {"layer": {"fast": False, "eligible": None}, "routes": {}, "cases": {}, "timing": {}}
        for T in CFG["shapes"]:
            for rs in CFG["sets"] + (["A"] if T == 16384 else []):
                n = f"{tag}_{T}_{rs}"
                inputs[f"ids_{n}"], inputs[f"tw_{n}"] = h(("ids", n)), h(("tw", n))
                srec["routes"][n] = counts(T, rs)
                if (T in CFG["num_shapes"] and rs in CFG["num_sets"]) or rs == "A":
                    srec["cases"][n] = {"md5": h(("m", n)), "nonfinite": 0}
                if rs in CFG["sets"]:
                    srec["timing"][f"{T}_{rs}"] = {"ms": [12.0] * CFG["reps"], "wall_ms": [12.1] * CFG["reps"]}
        stock["items"][tag] = srec
        rec = {"layer": {"fast": True, "eligible": True, "hook_s": 0.5}, "n5": {"stat": 0.001, "bound": 2.0**-4}, "regroup_failed": [],
               "dispatch": {}, "cases": {}, "m1": {}}
        for T in CFG["dispatch_shapes"]:
            big = T >= 8192
            rec["dispatch"][str(T)] = {"launch_rows": g_rows(counts(T, "U")) if big else chunk(T), "counts": counts(T, "U"),
                                       "takes_node": big, "nonfinite": 0}
        for T in CFG["num_shapes"]:
            for rs in CFG["num_sets"]:
                rec["cases"][f"{T}_{rs}"] = case(T, rs)
                num["loaded"][f"m_{tag}_{T}_{rs}"] = h(("m", f"{tag}_{T}_{rs}"))
        k2 = case(16384, "A", defects=False)   # 8 passes of 2,048 all-local tokens: 16,384 rows each
        k2.update(plan_calls=8, plan_rows=[16384] * 8, launch_rows_G=([384] * 42 + [256]) * 8)
        rec["k2"] = k2
        num["loaded"][f"m_{tag}_16384_A"] = h(("m", f"{tag}_16384_A"))
        rec["m1"] = {rs: {"allocated_before": 10**10, "max_allocated": 10**10 + 300_000_000, "allocated_after": 10**10} for rs in ("U", "A")}
        num["items"][tag] = rec
    # v27 B2: exactly what the num stage reads (box/v2e_probe.py stage_num), enumerated here, not with the scorer's reads_num
    for T in sorted(set(CFG["num_shapes"]) | set(CFG["dispatch_shapes"]) | set(CFG["b_shapes"]) | {T for T, _ in CFG["k1"]}):
        num["loaded"][f"x_{T}"] = inputs[f"x_{T}"]
    for it in ITEMS["items"]:
        tag = it["tag"]
        reads = ([(T, "U") for T in CFG["dispatch_shapes"]] + [(T, rs) for T in CFG["num_shapes"] for rs in CFG["num_sets"]]
                 + [(16384, "A"), (16384, "U")])
        if tag == K_ITEM:
            reads += [(T, "U") for T in CFG["b_shapes"]] + [(T, "U") for T, _ in CFG["k1"]]
        for T, rs in reads:
            for k in ("ids", "tw"):
                num["loaded"][f"{k}_{tag}_{T}_{rs}"] = inputs[f"{k}_{tag}_{T}_{rs}"]
    num["b1"] = {str(T): {"segments": 2, "breaks": 1, "replays": 200, "mismatch_replays": [0, 0, 0], "ref_den": [1.0e6] * 3,
                          "replay_num": [0.0] * 200, "replay_rowmax": [0.0] * 200,
                          "eager_aa": [pair(0.0, 0.0, T) for _ in range(3)]} for T in CFG["b_shapes"]}
    num["b2"] = {str(T): {"segments": 2, "breaks": 1, "replays": 200, "mismatch_replays": [67, 67, 66], "ref_den": [1.0e6] * 3,
                          "replay_num": [(5e-5) ** 2 * 1.0e6] * 200, "replay_rowmax": [3e-4] * 200,
                          "eager_aa": [pair(5e-5, 3e-4, T) for _ in range(3)]} for T in CFG["b_shapes"]}   # stock noise, as measured
    num["b2_layer"] = {"fast": False, "eligible": True}
    num["k1"] = {str(T): {"calls": n, "mismatch_calls": 0, "nonfinite_ref": 0} for T, n in CFG["k1"]}
    blocks = {}
    for name, order in SC.BLOCKS:
        b = dict(copy.deepcopy(base), stage="time", tree_files=dict(patched_tree), order=list(order), cells={}, layers={},
                 loaded={k: v for k, v in inputs.items() if not k.endswith("_A")})   # v27: x and the U / S / R routes
        for it in ITEMS["items"]:
            tag = it["tag"]
            b["layers"][tag] = {"L": {"fast": True}, "L2": {"fast": True}, "seconds": 20.0}
            for rs in CFG["sets"]:
                for T in CFG["shapes"]:
                    b["cells"][f"{tag}|{rs}|{T}"] = {"paths": {"L": chunk(T), "L2": chunk(T), "G": g_rows(counts(T, rs))}, "counts": counts(T, rs),
                                                    "ms": {"L": [10.0] * 7, "L2": [10.0] * 7, "G": [5.0] * 7, "Ge": [5.5] * 7},
                                                    "wall_ms": {"L": [10.1] * 7, "L2": [10.1] * 7, "G": [5.1] * 7, "Ge": [5.6] * 7},
                                                    "bcg": {"segments": 2, "breaks": 1}}
        blocks[name] = b
    return {"stock": stock, "num": num, **blocks, "clk": {name: clk_lines() for name, _ in SC.BLOCKS}}


def clk_lines(sm=1830, n=20):
    return "".join(f"2026/11/14 12:00:{i:02d}.000, {sm} MHz, 3201 MHz, 0x0000000000000000, 40 %, 300.00 W\n" for i in range(n))


def write(td: Path, w):
    d = td / "50_v2e"
    for name in ("stock", "num", "time_b1", "time_b2", "time_b3"):
        if w.get(name) is None:
            continue
        (d / name / "run").mkdir(parents=True, exist_ok=True)
        (d / name / "run" / f"stage_{name.split('_')[0]}.json").write_text(json.dumps(w[name]) if not isinstance(w[name], str) else w[name])
    for name, txt in w["clk"].items():
        if txt is not None:
            (d / name).mkdir(parents=True, exist_ok=True)
            (d / name / "clk.csv").write_text(txt)


def score(w):
    with tempfile.TemporaryDirectory() as td:
        write(Path(td), w)
        return SC.report(Path(td), None)


def run(name, want_ext=None, want_speed=None, mut=None, extra=None):
    w = world()
    if mut:
        mut(w)
    try:
        r = score(w)
    except Exception as exc:  # noqa: BLE001
        check(name, False, f"crash {type(exc).__name__}: {exc}")
        return None
    e, s = r["extension"]["status"], r["speed"]["status"]
    ok = (want_ext is None or e == want_ext) and (want_speed is None or s == want_speed) and (extra is None or extra(r))
    want = "/".join(x for x in (want_ext and f"EXT {want_ext}", want_speed and f"SPEED {want_speed}") if x)
    check(f"{name}: {want}", ok, {"ext": e, "speed": s, "ext_f": {k: v[:2] for k, v in r["extension"]["findings"].items() if v},
                                  "speed_f": {k: v[:2] for k, v in r["speed"]["findings"].items() if v}})
    return r


def every_case(w, fn):
    for tag, rec in w["num"]["items"].items():
        for k, c in rec["cases"].items():
            fn(tag, k, c)


def first(w):
    tag = ITEMS["items"][0]["tag"]
    return w["num"]["items"][tag], tag


def set_ratio(w, T, rs, L, G):
    for name, _ in SC.BLOCKS:
        for key, c in w[name]["cells"].items():
            tag, r2, T2 = key.split("|")
            if r2 == rs and int(T2) == T:
                c["ms"]["L"], c["ms"]["L2"], c["ms"]["G"] = [L] * 7, [L] * 7, [G] * 7


def main() -> int:
    run("F0 the clean record set (sealed configuration)", "PASS", "GO",
            extra=lambda r: r["exit"] == 0 and r["extension"]["checked"] == {"cases": 32, "items": 8} and abs(r["speed"]["s"]["16384_U"] - 2.0) < 1e-12
            and r["speed"]["S1"] and r["speed"]["S2"] and r["speed"]["S3"] and not r["speed"]["S_STOP"])
    # ---- N1 / N2 / N3 boundaries, both sides
    def d_case(key, d, rowmax=None):
        def f(w):
            c = first(w)[0]["cases"]["16384_U"]
            c[key] = pair(d, c[key]["rowmax"] if rowmax is None else rowmax, 16384)
        return f
    run("N1a d(G, M) = 1.25 x d(L, M) exactly", "PASS", mut=d_case("GM", 0.0125))
    run("N1b d(G, M) above 1.25 x d(L, M)", "FAIL", mut=d_case("GM", 0.01251))
    run("N1c rowmax(G, M) = 1.5 x rowmax(L, M) exactly", "PASS", mut=d_case("GM", 0.0105, 0.075))
    run("N1d rowmax(G, M) above 1.5 x rowmax(L, M)", "FAIL", mut=d_case("GM", 0.0105, 0.07501))
    run("N2a d(G, L) = 2.5 x d(L, M) exactly", "PASS", mut=d_case("GL", 0.025))
    run("N2b d(G, L) above 2.5 x d(L, M)", "FAIL", mut=d_case("GL", 0.02501))

    def defect(kind, d=None, applied=None):
        def f(w):
            r = first(w)[0]["cases"]["8192_S"]["defects"][kind]
            if d is not None:
                r["DL"] = pair(d, 0.9, 8192)
            if applied is not None:
                r["applied"] = applied
        return f
    for kind in ("pos_shift", "ybuf_skip", "slot_swap"):
        run(f"N3a {kind}: d(G_defect, L) = 25 x d(L, M) exactly (caught)", "PASS", mut=defect(kind, 0.25))
        run(f"N3b {kind}: d(G_defect, L) below 25 x d(L, M) (not caught)", "FAIL", mut=defect(kind, 0.2499))
        run(f"N3c {kind}: the defect changed nothing (applied 0)", "INCOMPLETE", mut=defect(kind, applied=0))
    run("N3d a defect record missing", "INCOMPLETE", mut=lambda w: first(w)[0]["cases"]["8192_U"]["defects"].pop("slot_swap"))
    run("N4a a nonfinite value in G", "FAIL", mut=lambda w: first(w)[0]["cases"]["8192_U"]["GM"].update(nonfinite_a=1))
    run("N4b a token without a local route not +0 in G", "FAIL", mut=lambda w: first(w)[0]["cases"]["8192_U"]["zero_G"].update(rows_not_plus_zero=1))
    run("N4c nonfinite in L (the comparison base): INVALID", "INVALID", mut=lambda w: first(w)[0]["cases"]["8192_U"]["LM"].update(nonfinite_a=2))
    run("N5a the statistic = half the bound exactly", "PASS", mut=lambda w: first(w)[0].update(n5={"stat": 2.0**-5, "bound": 2.0**-4}))
    run("N5b the statistic above half the bound", "FAIL", mut=lambda w: first(w)[0].update(n5={"stat": 2.0**-5 * 1.0001, "bound": 2.0**-4}))
    run("N5c the statistic rejected (AdmissionRejected)", "FAIL", mut=lambda w: first(w)[0].update(n5={"rejected": "AdmissionRejected: nonfinite", "bound": 2.0**-4}))
    run("N5d a bound that is not the sealed 2^-4", "INVALID", mut=lambda w: first(w)[0].update(n5={"stat": 0.001, "bound": 0.125}))
    run("N5e no statistic (an error)", "INCOMPLETE", mut=lambda w: first(w)[0].update(n5={"error": "AttributeError: x"}))
    run("N5f the process's load-time regroup check failed (REGROUP_FAILED)", "FAIL", mut=lambda w: first(w)[0].update(regroup_failed=["stat 0.2 > 0.0625"]))
    run("N5g no record of the regroup-check flag", "INCOMPLETE", mut=lambda w: first(w)[0].pop("regroup_failed"))
    run("FB an extension item not admitted (false fallback)", "FAIL", mut=lambda w: first(w)[0]["layer"].update(fast=False))
    run("PE the patched node raised on a valid input", "FAIL", mut=lambda w: first(w)[0]["cases"].update({"16384_S": {"patch_error": "RuntimeError: boom", "counts": counts(16384, "S")}}))
    # ---- B1 / B2 / K1 / K2 / M1
    run("B1a 3 segments", "FAIL", mut=lambda w: w["num"]["b1"]["16384"].update(segments=3))
    run("B1b one replay of input 2 not bit-identical", "FAIL", mut=lambda w: w["num"]["b1"]["8192"].update(mismatch_replays=[0, 0, 1]))
    run("B1c 199 replays", "INCOMPLETE", mut=lambda w: w["num"]["b1"]["8192"].update(replays=199))
    run("B1d the record an error", "INCOMPLETE", mut=lambda w: w["num"]["b1"].update({"16384": {"error": "RuntimeError: capture"}}))
    def b2_d(d, i=17):
        return lambda w: w["num"]["b2"]["16384"]["replay_num"].__setitem__(i, d * d * 1.0e6)
    run("B2a every replay differs in bits from the eager forward, at stock's noise (d 5e-5): within 2^-10", "PASS")
    run("B2c one replay at d = 2^-10 exactly", "PASS", mut=b2_d(2.0**-10))
    run("B2d one replay above 2^-10 (a garbled token among 16,384 gives about 7.8e-3)", "FAIL", mut=b2_d(2.0**-10 * 1.001))
    run("B2e a replay distance negative", "INCOMPLETE", mut=lambda w: w["num"]["b2"]["8192"]["replay_num"].__setitem__(0, -1.0))
    run("B2f 199 distances for 200 replays", "INCOMPLETE", mut=lambda w: w["num"]["b2"]["8192"]["replay_num"].pop())
    run("B2g a zero reference sum", "INCOMPLETE", mut=lambda w: w["num"]["b2"]["8192"].update(ref_den=[0.0, 1.0e6, 1.0e6]))
    run("B2h 2 breaks", "FAIL", mut=lambda w: w["num"]["b2"]["8192"].update(breaks=2))
    run("B1e B1 (the fast path) stays a bit-identity gate: one replay differs in bits, at d 1e-9", "FAIL",
        mut=lambda w: (w["num"]["b1"]["8192"].update(mismatch_replays=[0, 1, 0]), w["num"]["b1"]["8192"]["replay_num"].__setitem__(1, 1e-12)))
    run("B1f no bit mismatch recorded but a nonzero distance: inconsistent", "INCOMPLETE",
        mut=lambda w: w["num"]["b1"]["16384"]["replay_num"].__setitem__(5, 1e-6))
    run("B2b the forced layer took the fast path (not stock)", "INCOMPLETE", mut=lambda w: w["num"]["b2_layer"].update(fast=True))
    run("K1a one queued call differs", "FAIL", mut=lambda w: w["num"]["k1"]["8192"].update(mismatch_calls=1))
    run("K1b 1,999 calls", "INCOMPLETE", mut=lambda w: w["num"]["k1"]["8192"].update(calls=1999))
    run("K1c a nonfinite reference", "FAIL", mut=lambda w: w["num"]["k1"]["16384"].update(nonfinite_ref=4))
    run("K2a all-local routing completed in one plan pass (no split)", "FAIL", mut=lambda w: first(w)[0]["k2"].update(plan_calls=1))
    run("K2c no plan-pass count", "INCOMPLETE", mut=lambda w: first(w)[0]["k2"].pop("plan_calls"))
    run("K2d a split call with one launch dropped", "INVALID", mut=lambda w: first(w)[0]["k2"]["launch_rows_G"].pop())
    run("K2e a split pass above the 24,576-row cap", "INVALID", mut=lambda w: first(w)[0]["k2"].update(plan_rows=[24640] + [16384] * 7))
    run("I9 a single-pass G list in the wrong order (the partial launch first)", "INVALID",
        mut=lambda w: first(w)[0]["cases"]["16384_U"].update(launch_rows_G=first(w)[0]["cases"]["16384_U"]["launch_rows_G"][::-1]))
    run("T10 a timing cell's route counts differ from the stock stage's: INVALID", None, "INVALID",
        mut=lambda w: w["time_b2"]["cells"][f"{K_ITEM}|S|8192"]["counts"].reverse())
    run("T11 a breakable graph's break count recorded as true (not an integer): INVALID", None, "INVALID",
        mut=lambda w: w["time_b1"]["cells"][f"{K_ITEM}|U|8192"]["bcg"].update(breaks=True))
    run("C10 the stock record's layer record missing", "INCOMPLETE", mut=lambda w: w["stock"]["items"][K_ITEM].pop("layer"))
    run("K2b d(G, L) above 2.5 x d(L, M) on all-local", "FAIL", mut=lambda w: first(w)[0]["k2"].update(GL=pair(0.0251, 0.02, 16384)))
    bu, ba = SC.m1_bound("U"), SC.m1_bound("A")
    run(f"M1a growth on A = its bound ({ba} B = min(1.10 x the analytic peak, 600 MB)) exactly", "PASS",
        mut=lambda w: first(w)[0]["m1"]["A"].update(max_allocated=10**10 + ba))
    run(f"M1b growth on U one byte above its bound ({bu} B)", "FAIL", mut=lambda w: first(w)[0]["m1"]["U"].update(max_allocated=10**10 + bu + 1))
    check("M1d the bound is 1.10 x the analytic peak, capped at 600,000,000 B", all(SC.m1_bound(rs) == min(11 * SC.M1_ANALYTIC[rs] // 10, 600_000_000)
                                                                                   for rs in ("U", "A")), (bu, ba, SC.M1_ANALYTIC))
    check("M1t the sealed scorer holds T3's values (13:40 UTC): U 405,996,032 -> 446,595,635 B, A 305,346,304 -> 335,880,934 B",
          M1_SEALED == {"U": 405_996_032, "A": 305_346_304} and (bu, ba) == (446_595_635, 335_880_934), (M1_SEALED, bu, ba))
    run(f"M1g growth on U = its bound ({bu} B) exactly", "PASS", mut=lambda w: first(w)[0]["m1"]["U"].update(max_allocated=10**10 + bu))
    saved = SC.M1_ANALYTIC
    SC.M1_ANALYTIC = {"U": None, "A": None}
    run("M1u no analytic peak set: M1 is INCOMPLETE (the seal refuses such a scorer)", "INCOMPLETE")
    SC.M1_ANALYTIC = {"U": 700_000_000, "A": 300_000_000}
    check("M1e an analytic peak above 600 MB is capped at 600,000,000 B", SC.m1_bound("U") == 600_000_000, SC.m1_bound("U"))
    SC.M1_ANALYTIC = saved
    run("M1c an inconsistent record (peak below the allocation before)", "INCOMPLETE", mut=lambda w: first(w)[0]["m1"]["U"].update(max_allocated=10))
    # ---- v27: Sol's v26 QA controls (SOL1-SOL7: PASS or GO on v26's scorer, the runner's fail-first control) and the edges
    def gm_fail(w):   # Sol's n1_fail_consistent_denominators: d(G, M) 0.02 against 1.25 x 0.01
        c = first(w)[0]["cases"]["16384_U"]
        c["GM"]["num"] = 0.02 ** 2 * c["GM"]["den"]

    def pos_fail(w):  # Sol's n3_fail_consistent_denominators: the shifted defect at d 0.1 against 25 x 0.01
        p_ = first(w)[0]["cases"]["16384_U"]["defects"]["pos_shift"]["DL"]
        p_["num"] = 0.1 ** 2 * p_["den"]

    def mul(fn, *muts):
        return lambda w: [fn(w)] + [m(w) for m in muts]

    run("SOL1a baseline: N1 fails on consistent denominators", "FAIL", mut=gm_fail)
    run("SOL1 Sol's B1: the same with only GM.den set to 4e6 (M cannot have two norms)", "INCOMPLETE",
        mut=mul(gm_fail, lambda w: first(w)[0]["cases"]["16384_U"]["GM"].update(den=4.0e6)))
    run("SOL2a baseline: N3 pos_shift not caught on consistent denominators", "FAIL", mut=pos_fail)
    run("SOL2 Sol's B1: the same with only the shifted defect's DL.den divided by 100", "INCOMPLETE",
        mut=mul(pos_fail, lambda w: first(w)[0]["cases"]["16384_U"]["defects"]["pos_shift"]["DL"].update(den=1.0e4)))
    run("SOL3 Sol's B2: the loaded maps removed from num and the three timing blocks", "INCOMPLETE", "INCOMPLETE",
        mut=lambda w: [w[k].pop("loaded") for k in ("num", "time_b1", "time_b2", "time_b3")])
    run(f"SOL4 Sol's B2: only num.loaded.m_{first(world())[1]}_16384_U removed", "INCOMPLETE", "INCOMPLETE",
        mut=lambda w: w["num"]["loaded"].pop(f"m_{first(w)[1]}_16384_U"))
    run("SOL5 Sol's B2: a stock input changed and the loaded proofs erased", "INCOMPLETE", "INCOMPLETE",
        mut=lambda w: [w["stock"]["inputs"].update(x_16384="0" * 32)] + [w[k].pop("loaded") for k in ("num", "time_b1", "time_b2", "time_b3")])
    run("SOL6 Sol's B3 dispatch_from_stock_tree: num's tree map is the stock tree's", "INVALID", "INVALID",
        mut=lambda w: w["num"].update(tree_files=dict(w["stock"]["tree_files"])))
    run("SOL7 Sol's B3 stock_stage_has_patch_tree: the stock stage's tree map is the patched one", "INVALID", "INVALID",
        mut=lambda w: w["stock"].update(tree_files=dict(w["num"]["tree_files"])))
    # B1 edges: every shared-reference group, exactness, and the B records' summation-order tolerance
    run("R1 LM.den alone changed (one byte of a float: x (1 + 2^-52))", "INCOMPLETE",
        mut=lambda w: first(w)[0]["cases"]["8192_S"]["LM"].update(den=1.0e6 * (1 + 2.0 ** -52)))
    run("R2 GL.den alone changed: GL and every DL share L", "INCOMPLETE", mut=lambda w: first(w)[0]["cases"]["8192_U"]["GL"].update(den=2.0e6))
    run("R3 a DL's b_zero_rows differs from GL's (the same L)", "INCOMPLETE",
        mut=lambda w: first(w)[0]["cases"]["8192_U"]["defects"]["slot_swap"]["DL"].update(b_zero_rows=101))
    run("R4 GM.nonfinite_b differs from LM's (the same M)", "INCOMPLETE", mut=lambda w: first(w)[0]["cases"]["16384_S"]["GM"].update(nonfinite_b=1))
    run("R5 K2: GM.den differs from LM.den (the same M)", "INCOMPLETE", mut=lambda w: first(w)[0]["k2"]["GM"].update(den=3.0e6))
    run("R6 a consistent scaling of M's norm in GM and LM together is consistent: PASS", "PASS",
        mut=lambda w: [first(w)[0]["cases"]["16384_U"][k].update(den=4.0e6, num=first(w)[0]["cases"]["16384_U"][k]["num"] * 4) for k in ("GM", "LM")])
    run("R7 B2 ref_den x 4 against its eager A/A norm", "INCOMPLETE", mut=lambda w: w["num"]["b2"]["8192"]["ref_den"].__setitem__(1, 4.0e6))
    run("R8 B2 ref_den one ulp above its eager A/A pair's den (summed the same way: exact)", "INCOMPLETE",
        mut=lambda w: w["num"]["b2"]["8192"]["ref_den"].__setitem__(0, math.nextafter(1.0e6, math.inf)))
    run("R9 B1 an eager A/A pair's den one ulp below ref_den", "INCOMPLETE",
        mut=lambda w: w["num"]["b1"]["16384"]["eager_aa"][2].update(den=math.nextafter(1.0e6, 0.0)))
    run("R13 K2: GL.den x 4 (LL is L's second reading)", "INCOMPLETE", mut=lambda w: first(w)[0]["k2"]["GL"].update(den=4.0e6))
    run("R14 the LL pair missing", "INCOMPLETE", mut=lambda w: first(w)[0]["cases"]["8192_S"].pop("LL"))
    run("R15 the LL pair is not a self-comparison (num > 0)", "INCOMPLETE", mut=lambda w: first(w)[0]["cases"]["8192_S"]["LL"].update(num=1.0, bits_equal=False))
    run("Q9 num's record without config_file (absent is not the sealed None)", "INCOMPLETE", "INCOMPLETE", mut=lambda w: w["num"].pop("config_file"))
    run("Q10 a timing block's cfg without the items key", None, "INVALID", mut=lambda w: w["time_b1"]["cfg"].pop("items"))
    run("R10 B1's eager A/A pairs missing", "INCOMPLETE", mut=lambda w: w["num"]["b1"]["16384"].pop("eager_aa"))
    run("R11 B2's eager A/A pair with rows != T", "INCOMPLETE", mut=lambda w: w["num"]["b2"]["16384"]["eager_aa"][0].update(rows=8192))
    run("R12 B2 fails on its distances with consistent norms (d 2^-9 > 2^-10)", "FAIL",
        mut=lambda w: w["num"]["b2"]["16384"]["replay_num"].__setitem__(5, (2.0 ** -9) ** 2 * 1.0e6))
    # B2 edges: per-stage read sets
    run("P1 a loaded map that is a list", "INCOMPLETE", mut=lambda w: w["num"].update(loaded=[]))
    run("P2 a num digest malformed", "INCOMPLETE", mut=lambda w: w["num"]["loaded"].update({"x_8192": "x"}))
    run("P3 a num read outside its derived set (an R route)", "INCOMPLETE",
        mut=lambda w: w["num"]["loaded"].update({f"ids_{first(w)[1]}_8192_R": w["stock"]["inputs"][f"ids_{first(w)[1]}_8192_R"]}))
    run("P4 a num digest that differs from the written one", "INVALID", mut=lambda w: w["num"]["loaded"].update({f"tw_{first(w)[1]}_753_U": "0" * 32}))
    run("P5 a timing block without one route digest", None, "INCOMPLETE",
        mut=lambda w: w["time_b2"]["loaded"].pop(f"ids_{ITEMS['items'][-1]['tag']}_12288_R"))
    run("P6 a timing block that read A routes (outside its set)", None, "INCOMPLETE",
        mut=lambda w: w["time_b3"]["loaded"].update({f"ids_{first(w)[1]}_16384_A": w["stock"]["inputs"][f"ids_{first(w)[1]}_16384_A"]}))
    run("P7 the stock M output's md5 missing for a case num read", "INCOMPLETE", "INCOMPLETE",
        mut=lambda w: w["stock"]["items"][first(w)[1]]["cases"][f"{first(w)[1]}_8192_S"].pop("md5"))
    run("P8 the K / B item's B2 M read missing (m of 8192 U is read twice; one key)", "INCOMPLETE", "INCOMPLETE",
        mut=lambda w: w["num"]["loaded"].pop(f"m_{K_ITEM}_8192_U"))
    run("P9 a non-K item without K1's routes is fine (it reads none): PASS", "PASS", "GO",
        extra=lambda r: f"ids_{ITEMS['items'][-1]['tag']}_8192_U" in world()["num"]["loaded"])
    # B3 edges: speed reads the stock and num records; speed stays independent of N1-N5
    run("Q1 num's configuration differs (reps 6)", "INVALID", "INVALID", mut=lambda w: w["num"]["cfg"].update(reps=6))
    run("Q2 num not completed (stopped by its budget)", "INCOMPLETE", "INCOMPLETE", mut=lambda w: w["num"].update(stopped="budget passed"))
    run("Q3 no num record", "INCOMPLETE", "INCOMPLETE", mut=lambda w: w.update(num=None))
    run("Q4 the stock stage's WGS package importable", "INVALID", "INVALID", mut=lambda w: w["stock"].update(wgs_package_present=True))
    run("Q5 a stock layer on the fast path", "INVALID", "INVALID", mut=lambda w: w["stock"]["items"][first(w)[1]]["layer"].update(fast=True))
    run("Q6 a stock input not written", "INCOMPLETE", "INCOMPLETE", mut=lambda w: w["stock"]["inputs"].pop("x_753"))
    run("Q7 an N1 failure leaves speed alone: EXT FAIL, SPEED GO", "FAIL", "GO", mut=gm_fail)
    run("Q8 an N5 failure leaves speed alone", "FAIL", "GO", mut=lambda w: first(w)[0]["n5"].update(stat=0.05))
    # ---- v28: Sol's v27 B1 rows (erratum E-D; Fable's v27 design call section 8): an item's num layer record and its
    # digests. SOLD4 and SOLD5 read SPEED GO on v27's scorer (the runner's fail-first control); on v28's, INCOMPLETE.
    LAST = ITEMS["items"][-1]["tag"]

    def drop_digests(w, tag=LAST):
        for k in [k for k in w["num"]["loaded"] if f"_{tag}_" in k]:
            w["num"]["loaded"].pop(k)

    run(f"SOLD1 Sol's v27 B1 row 1: {LAST} intact, fast, digests present", "PASS", "GO")
    run(f"SOLD2 Sol's v27 B1 row 2: {LAST} fast=False, digests present", "FAIL", "INCOMPLETE",
        mut=lambda w: w["num"]["items"][LAST]["layer"].update(fast=False))
    run(f"SOLD3 Sol's v27 B1 row 3: {LAST} fast, digests absent", "INCOMPLETE", "INCOMPLETE", mut=drop_digests)
    run(f"SOLD4 Sol's v27 B1 row 4: {LAST} fast=False, digests absent", "FAIL", "INCOMPLETE",
        mut=lambda w: [w["num"]["items"][LAST]["layer"].update(fast=False), drop_digests(w)])
    run(f"SOLD5 Sol's v27 B1 row 5: {LAST}'s layer record absent, digests absent", "INCOMPLETE", "INCOMPLETE",
        mut=lambda w: [w["num"]["items"][LAST].pop("layer"), drop_digests(w)])
    run("SOLD6 the same for the K / B item (L59.r0): layer record absent, digests absent", "INCOMPLETE", "INCOMPLETE",
        mut=lambda w: [w["num"]["items"][K_ITEM].pop("layer"), drop_digests(w, K_ITEM)])
    run(f"SOLD7 {LAST}'s whole num record absent, digests absent", "INCOMPLETE", "INCOMPLETE",
        mut=lambda w: [w["num"]["items"].pop(LAST), drop_digests(w)])
    # ---- consistency, INVALID, INCOMPLETE
    run("I1 an input read with another md5 than written", "INVALID", mut=lambda w: w["num"]["loaded"].update({"x_8192": "0" * 32}))
    run("I2 an M output read with another md5", "INVALID", mut=lambda w: w["num"]["loaded"].update({f"m_{first(w)[1]}_8192_U": "1" * 32}))
    run("I3 the num stage imported the stock tree", "INVALID", mut=lambda w: w["num"].update(tree_files=w["stock"]["tree_files"]))
    run("I4 the stock stage's WGS package importable", "INVALID", mut=lambda w: w["stock"].update(wgs_package_present=True))
    run("I5 a record made with another configuration", "INVALID", mut=lambda w: w["num"]["cfg"].update(reps=3))
    run("I6 a record made with a dry-run config file", "INVALID", mut=lambda w: w["stock"].update(config_file="/tmp/dry.json"))
    run("I7 L did not take the chunk loop", "INVALID", mut=lambda w: first(w)[0]["cases"]["8192_U"].update(launch_rows_L=[384] * 3))
    run("I8 G not whole 64-row slots", "INVALID", mut=lambda w: first(w)[0]["cases"]["8192_U"].update(launch_rows_G=[384, 100]))
    run("C1 the num stage crashed", "INCOMPLETE", mut=lambda w: w["num"].update(verdict="CRASH", error="RuntimeError"))
    run("C2 the stock stage stopped at its budget", "INCOMPLETE", mut=lambda w: w["stock"].update(stopped="budget passed before L6.r3"))
    run("C3 no num record at all", "INCOMPLETE", mut=lambda w: w.update(num=None))
    run("C4 a numerics case missing", "INCOMPLETE", mut=lambda w: first(w)[0]["cases"].pop("16384_U"))
    run("C5 an item missing from num", "INCOMPLETE", mut=lambda w: w["num"]["items"].pop(ITEMS["items"][-1]["tag"]))
    run("C6 M's zero rows are not the tokens without a local route", "INCOMPLETE", mut=lambda w: first(w)[0]["cases"]["8192_S"]["LM"].update(b_zero_rows=99))
    run("C7 the case's route counts differ from the stock stage's", "INCOMPLETE", mut=lambda w: first(w)[0]["cases"]["8192_S"]["counts"].__setitem__(0, 7))
    run("C8 a pair record with a zero reference sum", "INCOMPLETE", mut=lambda w: first(w)[0]["cases"]["8192_U"]["LM"].update(den=0.0))
    run("C9 the stock record unreadable", "INCOMPLETE", mut=lambda w: w.update(stock="{not json"))
    run("P1 INVALID beats FAIL", "INVALID", mut=lambda w: (w["num"]["loaded"].update({"x_8192": "0" * 32}), first(w)[0]["layer"].update(fast=False)))
    run("P2 FAIL beats INCOMPLETE", "FAIL", mut=lambda w: (first(w)[0]["cases"].pop("16384_U"), w["num"]["k1"]["8192"].update(mismatch_calls=3)))
    # ---- speed
    run("S1a s(16384, U) = 1.60 exactly and s(16384, S) = 1.25 exactly: GO", None, "GO",
        mut=lambda w: (set_ratio(w, 16384, "U", 16.0, 10.0), set_ratio(w, 16384, "S", 12.5, 10.0)))
    run("S1b s(16384, U) just below 1.60 (1.59): BETWEEN", None, "BETWEEN", mut=lambda w: set_ratio(w, 16384, "U", 15.9, 10.0))
    run("S1c s(16384, S) just below 1.25 (1.24): BETWEEN", None, "BETWEEN", mut=lambda w: set_ratio(w, 16384, "S", 12.4, 10.0))
    run("S2a s = 0.97 exactly at 8,192 on R: GO holds (S1 met)", None, "GO", mut=lambda w: set_ratio(w, 8192, "R", 97.0, 100.0))
    run("S2b s = 0.969 at 8,704 on U: S2 fails, so STOP", None, "STOP", mut=lambda w: set_ratio(w, 8704, "U", 96.9, 100.0))
    run("S2c a slow small shape (753, s 0.5) does not count for S2", None, "GO", mut=lambda w: set_ratio(w, 753, "U", 5.0, 10.0))
    run("SS1 s(16384, U) = 1.30 exactly: not STOP (BETWEEN)", None, "BETWEEN", mut=lambda w: set_ratio(w, 16384, "U", 13.0, 10.0))
    run("SS2 s(16384, U) = 1.29: STOP", None, "STOP", mut=lambda w: set_ratio(w, 16384, "U", 12.9, 10.0))
    run("SS3 s(16384, S) = 1.10 exactly: BETWEEN", None, "BETWEEN", mut=lambda w: set_ratio(w, 16384, "S", 11.0, 10.0))
    run("SS4 s(16384, S) = 1.09: STOP", None, "STOP", mut=lambda w: set_ratio(w, 16384, "S", 10.9, 10.0))
    run("S3a the module takes the node at 6,144: BETWEEN", None, "BETWEEN",
        mut=lambda w: first(w)[0]["dispatch"]["6144"].update(takes_node=True, launch_rows=g_rows(counts(6144, "U"))))
    run("S3b the module does not take the node at 12,288: BETWEEN", None, "BETWEEN",
        mut=lambda w: first(w)[0]["dispatch"]["12288"].update(takes_node=False, launch_rows=chunk(12288)))
    run("S3c S3 fails and S-STOP holds: STOP", None, "STOP",
        mut=lambda w: (first(w)[0]["dispatch"]["6144"].update(takes_node=True), set_ratio(w, 16384, "U", 12.0, 10.0)))
    run("S3d the dispatch record missing for an item: INCOMPLETE", None, "INCOMPLETE", mut=lambda w: first(w)[0].pop("dispatch"))

    def aa(ratio):
        def f(w):
            for name, _ in SC.BLOCKS:
                for key, c in w[name]["cells"].items():
                    if key.endswith("|16384") and "|S|" in key:
                        c["ms"]["L2"] = [10.0 / ratio] * 7
        return f
    run("A1 A/A L / L2 = 1.0199 at 16,384 on S: inside the band", None, "GO", mut=aa(1.0199))
    run("A2 A/A L / L2 = 1.0201 at 16,384 on S: INVALID", None, "INVALID", mut=aa(1.0201))
    run("A3 A/A off at 753 (below 8,192): not gated", None, "GO", mut=lambda w: [c["ms"].update(L2=[20.0] * 7) for n, _ in SC.BLOCKS
                                                                                 for k, c in w[n]["cells"].items() if k.endswith("|753")])
    run("K1 the P4 log of time_b2 has two SM clocks: INVALID", None, "INVALID",
        mut=lambda w: w["clk"].update(time_b2=clk_lines() + clk_lines(sm=1755, n=1)))
    run("K2 the P4 log of time_b3 missing: INVALID", None, "INVALID", mut=lambda w: w["clk"].update(time_b3=None))
    run("K3 the P4 log of time_b1 with 9 busy samples (INSUFFICIENT): INVALID", None, "INVALID", mut=lambda w: w["clk"].update(time_b1=clk_lines(n=9)))
    run("O1 block 2 ran the order of block 1: INVALID", None, "INVALID", mut=lambda w: w["time_b2"].update(order=["L", "G", "L2"]))
    run("T1 a cell missing: INCOMPLETE", None, "INCOMPLETE", mut=lambda w: w["time_b1"]["cells"].pop(f"{K_ITEM}|U|8192"))
    run("T2 a cell with 6 samples: INCOMPLETE", None, "INCOMPLETE", mut=lambda w: w["time_b3"]["cells"][f"{K_ITEM}|R|753"]["ms"].update(G=[5.0] * 6))
    run("T3 a cell's L not the chunk loop: INVALID", None, "INVALID", mut=lambda w: w["time_b1"]["cells"][f"{K_ITEM}|S|4096"]["paths"].update(L=[384]))
    run("T4 a cell's G graph with 2 breaks: INVALID", None, "INVALID", mut=lambda w: w["time_b2"]["cells"][f"{K_ITEM}|U|16384"]["bcg"].update(breaks=2))
    run("T5 an item's A/A load fell back to stock: INCOMPLETE", None, "INCOMPLETE", mut=lambda w: w["time_b3"]["layers"][K_ITEM]["L2"].update(fast=False))
    run("T6 a timing block crashed: INCOMPLETE", None, "INCOMPLETE", mut=lambda w: w["time_b2"].update(verdict="CRASH"))
    run("T7 a block's input read with another md5: INVALID", None, "INVALID", mut=lambda w: w["time_b1"]["loaded"].update({"x_753": "f" * 32}))
    run("T8 INCOMPLETE beats INVALID", None, "INCOMPLETE",
        mut=lambda w: (w["time_b1"]["cells"].pop(f"{K_ITEM}|U|8192"), w["clk"].update(time_b2=None)))
    run("T9 a zero timing sample: INCOMPLETE", None, "INCOMPLETE", mut=lambda w: w["time_b1"]["cells"][f"{K_ITEM}|U|753"]["ms"].update(L=[0.0] * 7))
    run("R1 the report: M medians, the crossover, eager over replay", "PASS", "GO",
            extra=lambda r: r["speed"]["M_median_ms"].get("16384_U") == 12.0 and r["speed"]["crossover"] == {"U": 753, "S": 753, "R": 753}
            and abs(r["speed"]["eager_over_replay"]["8192_U"] - 1.1) < 1e-12)
    w = world()
    with tempfile.TemporaryDirectory() as td:
        write(Path(td), w)
        import subprocess
        p = subprocess.run([sys.executable, "-I", "-B", str(SC_PATH), "--results", td], capture_output=True, text=True)
        md = (Path(td) / "50_v2e/V2E.md").read_text() if (Path(td) / "50_v2e/V2E.md").exists() else ""
        sealed = all(v is not None for v in M1_SEALED.values())   # the CLI runs the scorer as sealed (no TEST bounds)
        want_rc, want_v = (0, "PASS") if sealed else (3, "INCOMPLETE")
        check(f"CLI the scorer writes v2e_report.json and V2E.md and exits {want_rc} ({want_v}{'' if sealed else ': M1 unset'})",
              p.returncode == want_rc and f"**EXTENSION (stage 3): {want_v}**" in md and "**SPEED: GO**" in md
              and (Path(td) / "50_v2e/v2e_report.json").exists(), (p.returncode, p.stdout[-200:]))
        w["num"]["items"][ITEMS["items"][0]["tag"]]["layer"]["fast"] = False
        write(Path(td), w)
        p = subprocess.run([sys.executable, "-I", "-B", str(SC_PATH), "--results", td], capture_output=True, text=True)
        check("CLI exit 1 on FAIL", p.returncode == 1, p.returncode)
    n = sum(RESULTS)
    note = "" if all(v is not None for v in M1_SEALED.values()) else " (M1 on TEST values: the analytic peaks are not set yet)"
    print(f"M0E_V2E_SCORE_FIXTURES {n}/{len(RESULTS)} OK{note}")
    return 0 if n == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
