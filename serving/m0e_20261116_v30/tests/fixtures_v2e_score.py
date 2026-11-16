#!/usr/bin/env python3
"""Fixtures for box/v2e_score.py, the v29 extension scorer for v2f (PREREG_m0e.md section 0). CPU, stdlib only: fabricated
raw records in the probe's v29 layout (box/v2e_probe.py; v30: RS1-RS3, Sol's v29 B1), one temp results dir each; every case states the expected
EXTENSION and / or SPEED verdict, and every bound is tested from both sides.
  F0     the clean record set: EXTENSION PASS, SPEED GO
  H5     Fable's stop-rule call 6.1: v28's 16 real ybuf_skip cases (tests/v28_ybuf_cases.json) read NO EFFECT; a plant record
         without its effect fields reads INVALID; a plant that changed rows but stayed under the bound reads FAIL
  QN0-6, K1, K2, M1, B1, B2, paths, provenance; QS0-QS3, Q-STOP, BETWEEN, the clock states (FLAT, COMMON THROTTLE, invalid)
  V6-V12, Q2-Q7, I1-I2  Sol's v26 / v27 cases and v28's Q / I cases on the v29 layout (v28's SOL5, SOL7, SOLD3-SOLD7, ...)
With M0E_V2E_SCORE_PATH another scorer file is loaded instead (the runner's fail-first controls).
  python3 -I -B serving/m0e_20261116_v30/tests/fixtures_v2e_score.py"""
import copy
import hashlib
import importlib.util
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PKT = HERE.parent
SC_PATH = Path(os.environ.get("M0E_V2E_SCORE_PATH") or PKT / "box/v2e_score.py")
spec = importlib.util.spec_from_file_location("v2e_score", SC_PATH)
SC = importlib.util.module_from_spec(spec)
spec.loader.exec_module(SC)
CFG = copy.deepcopy(SC.CFG)
ITEMS = json.loads((PKT / "manifest/items_ext.json").read_text())
K_ITEM = ITEMS["k_item"]
TAGS = [it["tag"] for it in ITEMS["items"]]
RESULTS = []
S16 = [11059, 3799, 3496, 1748, 1004, 727, 268, 216, 83, 50, 25, 24, 19, 12, 2, 1]
SETS_ALL = ("U", "S", "Z", "R")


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
        return [int(round(x * T / 16384)) for x in S16] + [0] * 16
    if rs == "A":
        return [T // 4] * 32
    c = [T // 32 + (1 if e < T % 32 else 0) for e in range(32)]
    if rs == "Z":
        c[7] = 2048
    return c


def g_rows(c):
    rows = sum(64 * math.ceil(x / 64) for x in c)
    return [min(384, rows - a) for a in range(0, rows, 384)]


def chunk(T):
    return [min(384, T - a) for a in range(0, T, 384)]


def pair(d, rowmax=0.05, rows=8192, zero=100, den=1.0e6):
    return {"num": d * d * den, "den": den, "rowmax": rowmax, "rowmax_token": 3, "rows": rows, "b_zero_rows": zero,
            "b_zero_rows_a_nonzero": 0, "nonfinite_a": 0, "nonfinite_b": 0, "bits_equal": d == 0}


def hot(ran):
    """A one-pass decode-once record: ran = the hot experts (the kernels ran), True for experts [0, 1], falsy for none."""
    if ran is True:
        ran = [0, 1]
    if not ran:
        return {"decode": 0, "gate_up": 0, "down": 0, "hot": [[]]}
    k = (len(ran) + 1) // 2
    return {"decode": 2 * k, "gate_up": k, "down": k, "hot": [list(ran)]}


MIN_R = {"G": None, "G2": None, "H": 2048, "D": 1}   # v2f: min_routes per arm (never, the default 2,048, every routed expert)


def path(c, arm, T, plan=True):
    """An arm's one-pass path record, derived here (not with the scorer's functions): L the chunk loop; the others decode
    the experts at or above their min_routes once and regroup the rest in one pass, launched in 384-row steps."""
    if arm == "L":
        return {"launch_rows": chunk(T), "plan_rows": [], "plan_calls": 0, "hot": {}} if plan else {"launch_rows": chunk(T)}
    mr = MIN_R[arm]
    w = [] if mr is None else [e for e, x in enumerate(c) if x > 0 and x >= mr]
    cold = sum(64 * math.ceil(x / 64) for e, x in enumerate(c) if e not in w)
    rec = {"launch_rows": [min(384, cold - a) for a in range(0, cold, 384)], "hot": hot(w)}
    if plan:
        rec.update(plan_rows=[cold], plan_calls=1)
    return rec


def case(T, rs):
    c = counts(T, rs)
    arms = SC.ARMS_BY_SET[rs]
    rec = {"counts": c, "arms": {}, "pairs": {}, "plants": {}, "zero": {}}
    for a in arms:
        rec["arms"][a] = path(c, a, T)
        if a != "L":
            rec["zero"][a] = {"tokens_no_local": 100, "rows_not_plus_zero": 0, "nonfinite": 0}
    P = rec["pairs"]
    P["GM"], P["GG"] = pair(0.01, 0.05, T), pair(0.0, 0.0, T)
    if "H" in arms:
        P["HM"], P["HG"], P["HH"] = pair(0.0105, 0.06, T), pair(0.004, 0.02, T), pair(0.0, 0.0, T)
    if "L" in arms:
        P["LM"], P["GL"], P["LL"] = pair(0.01, 0.05, T), pair(0.004, 0.02, T), pair(0.0, 0.0, T)
    if "D" in arms:
        P["DG"] = pair(0.004, 0.02, T)
    if rs in ("U", "S"):
        for k, ch in zip(SC.PLANTS_G, (T, 384, 64)):
            rec["plants"][k] = {"arm": "G", "changed": ch, "calls": 1, "min": 64, "vsG": pair(0.5, 0.9, T), "vsL": pair(0.5, 0.9, T)}
    if rs in ("S", "Z"):
        for k, ch in zip(SC.PLANTS_H, (8192, 2048, 256, 64)):
            rec["plants"][k] = {"arm": "H", "changed": ch, "calls": 1, "min": 64, "vsH": pair(0.5, 0.9, T), "vsG": pair(0.5, 0.9, T)}
    return rec


def k2_case():
    T = CFG["k2_T"]
    c = case(T, "A")
    c["arms"]["G"].update(plan_calls=8, plan_rows=[16384] * 8, launch_rows=([384] * 42 + [256]) * 8)
    c["arms"]["H"].update(plan_calls=8, plan_rows=[16384] * 8, launch_rows=([384] * 42 + [256]) * 8, hot=hot(True))
    return c


def num_reads(inputs):
    """What the num stage reads (box/v2e_probe.py stage_num), enumerated here, not with the scorer's reads_num."""
    out = {}
    for T in sorted(set(CFG["rule_shapes"]) | set(CFG["b_shapes"]) | {T for T, _ in CFG["k1"]} | {CFG["k2_T"], CFG["m1_T"]}):
        out[f"x_{T}"] = inputs[f"x_{T}"]
    for tag in TAGS:
        reads = [(T, rs) for T in CFG["rule_shapes"] for rs in CFG["num_sets"]] + [(CFG["k2_T"], "A")] + [(CFG["m1_T"], rs) for rs in ("S", "A", "U")]
        if tag == K_ITEM:
            reads += [(T, CFG["b_set"]) for T in CFG["b_shapes"]] + [(T, rs) for T, _ in CFG["k1"] for rs in ("S", "U")]
        for T, rs in reads:
            for k in ("ids", "tw"):
                out[f"{k}_{tag}_{T}_{rs}"] = inputs[f"{k}_{tag}_{T}_{rs}"]
        for T, rs in [(T, rs) for T in CFG["rule_shapes"] for rs in CFG["num_sets"]] + [(CFG["k2_T"], "A")]:
            out[f"m_{tag}_{T}_{rs}"] = h(("m", f"{tag}_{T}_{rs}"))
    return out


def world():
    stock_tree, patched_tree = trees()
    base = {"verdict": "DONE", "stopped": None, "config_file": None, "cfg": copy.deepcopy(CFG)}
    inputs = {f"x_{T}": h(("x", T)) for T in CFG["shapes"]}
    stock = dict(copy.deepcopy(base), stage="stock", tree_files=dict(stock_tree), wgs_package_present=False, inputs=inputs, items={})
    num = dict(copy.deepcopy(base), stage="num", tree_files=dict(patched_tree), items={}, loaded={})
    for tag in TAGS:
        srec = {"layer": {"fast": False, "eligible": None}, "routes": {}, "cases": {}, "timing": {}}
        for T in CFG["shapes"]:
            for rs in list(SETS_ALL) + (["A"] if T == 16384 else []):
                n = f"{tag}_{T}_{rs}"
                inputs[f"ids_{n}"], inputs[f"tw_{n}"] = h(("ids", n)), h(("tw", n))
                srec["routes"][n] = counts(T, rs)
                if (T in CFG["rule_shapes"] and rs in CFG["num_sets"]) or rs == "A":
                    srec["cases"][n] = {"md5": h(("m", n)), "nonfinite": 0}
                if rs in SETS_ALL:
                    srec["timing"][f"{T}_{rs}"] = {"ms": [12.0] * CFG["reps"], "wall_ms": [12.1] * CFG["reps"]}
        stock["items"][tag] = srec
        rec = {"layer": {"fast": True, "eligible": True, "hook_s": 0.5}, "cases": {},
               "qn5": {"regroup_bound": 2.0**-4, "decode_once_bound": 2.0**-4, "regroup": 0.001, "decode_once": 0.002,
                       "check_decode": "decode:exact", "regroup_failed": [], "decode_once_failed": []},
               "qn0": {"experts": 32, "prmt": True, "sc6": True, "gate_up": {"mismatch_experts": [], "rows": 8192, "cols": 4096},
                       "down": {"mismatch_experts": [], "rows": 4096, "cols": 4096}},
               "m1": {rs: {"allocated_before": 10**10, "max_allocated": 10**10 + 300_000_000, "allocated_after": 10**10} for rs in ("S", "A", "U")}}
        for T in CFG["rule_shapes"]:
            for rs in CFG["num_sets"]:
                rec["cases"][f"{T}_{rs}"] = case(T, rs)
        rec["k2"] = k2_case()
        num["items"][tag] = rec
    num["loaded"] = num_reads(inputs)
    num["b1"] = {str(T): {"segments": 2, "breaks": 1, "replays": 200, "mismatch_replays": [0, 0, 0], "ref_den": [1.0e6] * 3,
                          "replay_num": [0.0] * 200, "replay_rowmax": [0.0] * 200, "eager_aa": [pair(0.0, 0.0, T) for _ in range(3)]}
                 for T in CFG["b_shapes"]}
    num["b2"] = {str(T): {"segments": 2, "breaks": 1, "replays": 200, "mismatch_replays": [67, 67, 66], "ref_den": [1.0e6] * 3,
                          "replay_num": [(5e-5) ** 2 * 1.0e6] * 200, "replay_rowmax": [3e-4] * 200,
                          "eager_aa": [pair(5e-5, 3e-4, T) for _ in range(3)]} for T in CFG["b_shapes"]}
    num["b2_layer"] = {"fast": False, "eligible": True}
    num["k1"] = {arm: {str(T): {"arm": arm, "calls": n, "inputs": 2, "mismatch_calls": [0, 0], "refs_differ": True, "nonfinite_ref": 0}
                       for T, n in CFG["k1"]} for arm in ("H", "G")}
    blocks = {}
    for name, order in SC.BLOCKS:
        b = dict(copy.deepcopy(base), stage="time", tree_files=dict(patched_tree), order=list(order), cells={}, layers={},
                 loaded={k: v for k, v in inputs.items() if not k.endswith("_A")})
        for tag in TAGS:
            b["layers"][tag] = {"L": {"fast": True}, "G2": {"fast": True}, "seconds": 20.0}
            for rs in SETS_ALL:
                for T in CFG["shapes"]:
                    c = counts(T, rs)
                    hval = {"S": 4.0, "Z": 5.0}.get(rs, 5.0)
                    b["cells"][f"{tag}|{rs}|{T}"] = {
                        "paths": {a: path(c, a, T, plan=False) for a in ("L", "G", "G2", "H", "D")},
                        "counts": c, "ms": {"L": [10.0] * 7, "G": [5.0] * 7, "G2": [5.0] * 7, "H": [hval] * 7, "D": [6.0] * 7},
                        "wall_ms": {a: [1.0] * 7 for a in SC.ARMS}, "bcg": {a: {"segments": 2, "breaks": 1} for a in ("G", "G2", "H", "D")}}
        blocks[name] = b
    return {"stock": stock, "num": num, **blocks, "clk": {name: clk_lines() for name, _ in SC.BLOCKS}}


def clk_lines(sm=1830, n=20, bits=0, sms=None, mem=3201):
    sms = sms or [sm] * n
    return "".join(f"2026/11/14 12:00:{i:02d}.000, {s} MHz, {mem} MHz, 0x{bits:016x}, 40 %, 300.00 W\n" for i, s in enumerate(sms))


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


def c1(w, T=16384, rs="S", tag=None):
    return w["num"]["items"][tag or TAGS[0]]["cases"][f"{T}_{rs}"]


def set_ms(w, rs, T, **arms):
    for name, _ in SC.BLOCKS:
        for key, c in w[name]["cells"].items():
            _, r2, T2 = key.split("|")
            if r2 == rs and int(T2) == T:
                for a, v in arms.items():
                    c["ms"][a] = [v] * 7


def main() -> int:
    run("F0 the clean record set", "PASS", "GO", extra=lambda r: r["exit"] == 0 and r["extension"]["checked"] == {"cases": 24, "items": 4}
        and r["speed"]["rules"]["Q-S0"] and r["speed"]["rules"]["Q-S2"] and not r["speed"]["rules"]["Q-STOP"])
    # ---- H5 (Fable's stop-rule call 6.1): plants
    v28 = json.loads((HERE / "v28_ybuf_cases.json").read_text())

    def v28_case(k):
        def f(w):
            x = v28["cases"][k]
            p = c1(w, 16384, "S" if x["case"].endswith("S") else "U")["plants"]["ybuf_zero"]
            T = 16384
            same = pair(0.0, 0.0, T)   # its output equalled clean G bit for bit (DL == GL)
            p.update(changed=0, calls=1, vsG=same)
        return f

    for k in range(16):
        run(f"H5a v28's case {k + 1} of 16 ({v28['cases'][k]['item']} {v28['cases'][k]['case']}: the old plant wrote nothing and its "
            "output equalled clean G): NO EFFECT", "INVALID", extra=lambda r: any("NO EFFECT" in x for x in r["extension"]["findings"]["INVALID"]),
            mut=v28_case(k))
    run("H5b a plant record without its effect field (changed)", "INVALID", mut=lambda w: c1(w)["plants"]["pos_hot"].pop("changed"))
    run("H5c a plant record without its clean-output pair (vsH)", "INVALID", mut=lambda w: c1(w)["plants"]["kshuffle"].pop("vsH"))
    run("H5d changed 63 < the minimum 64", "INVALID", mut=lambda w: c1(w)["plants"]["kshuffle"].update(changed=63))
    run("H5e changed exactly 64: CAUGHT", "PASS", mut=lambda w: c1(w)["plants"]["slot_swap"].update(changed=64))
    run("H5f the defect output equal to the clean one bit for bit", "INVALID",
        mut=lambda w: c1(w, 8192, "Z")["plants"]["wscratch"].update(vsH=pair(0.0, 0.0, 8192)))
    run("H5g an effect, and d under 25 x d(G, M): NOT CAUGHT", "FAIL",
        mut=lambda w: c1(w, 8192, "Z")["plants"]["gs2_gate_up"].update(vsG=pair(0.2499, 0.9, 8192)))
    run("H5h v2e's plant on G: d(G_def, L) = 25 x d(L, M) exactly: CAUGHT", "PASS",
        mut=lambda w: c1(w, 8192, "U")["plants"]["ybuf_zero"].update(vsL=pair(0.25, 0.9, 8192)))
    run("H5i v2e's plant on G under the bound: NOT CAUGHT", "FAIL",
        mut=lambda w: c1(w, 8192, "U")["plants"]["ybuf_zero"].update(vsL=pair(0.2499, 0.9, 8192)))
    run("H5j a plant that never ran (calls 0)", "INVALID", mut=lambda w: c1(w)["plants"]["pos_shift"].update(calls=0))
    run("H5k a plant missing from the case", "INCOMPLETE", mut=lambda w: c1(w)["plants"].pop("wscratch"))
    run("H5l the margins are reported", "PASS", extra=lambda r: all(isinstance(v, dict) and v["status"] == "CAUGHT" for v in r["extension"]["plants"].values())
        and len(r["extension"]["plants"]) == 4 * 2 * (3 + 4 + 3 + 4))
    # ---- Q-N rules
    run("QN0a a decoder mismatch on one expert", "FAIL", mut=lambda w: w["num"]["items"][TAGS[1]]["qn0"]["down"].update(mismatch_experts=[5]))
    run("QN0b not a prmt layer", "INCOMPLETE", mut=lambda w: w["num"]["items"][TAGS[1]]["qn0"].update(prmt=False))
    run("QN0c no decoder record", "INCOMPLETE", mut=lambda w: w["num"]["items"][TAGS[1]].pop("qn0"))
    run("QN5a check_decode not exact", "FAIL", mut=lambda w: w["num"]["items"][TAGS[0]]["qn5"].update(check_decode="RuntimeError: x"))
    run("QN5b decode_once statistic at half its bound exactly: PASS", "PASS", mut=lambda w: w["num"]["items"][TAGS[0]]["qn5"].update(decode_once=2.0**-5))
    run("QN5c decode_once statistic above half its bound", "FAIL", mut=lambda w: w["num"]["items"][TAGS[0]]["qn5"].update(decode_once=2.0**-5 * 1.0001))
    run("QN5d a regroup rejection", "FAIL", mut=lambda w: w["num"]["items"][TAGS[0]]["qn5"].update(regroup=None, regroup_rejected="AdmissionRejected: x"))
    run("QN5e DECODE_ONCE_FAILED not empty", "FAIL", mut=lambda w: w["num"]["items"][TAGS[0]]["qn5"].update(decode_once_failed=["x"]))
    run("QN1a d(H, M) = 1.25 x d(G, M) exactly: PASS", "PASS", mut=lambda w: c1(w)["pairs"].update(HM=pair(0.0125, 0.06, 16384)))
    run("QN1b d(H, M) above 1.25 x d(G, M)", "FAIL", mut=lambda w: c1(w)["pairs"].update(HM=pair(0.01251, 0.06, 16384)))
    run("QN1c rowmax(H, M) above 1.5 x rowmax(G, M)", "FAIL", mut=lambda w: c1(w, 8192, "Z")["pairs"].update(HM=pair(0.0105, 0.07501, 8192)))
    run("QN2a d(H, G) = 2.5 x d(G, M) exactly: PASS", "PASS", mut=lambda w: c1(w)["pairs"].update(HG=pair(0.025, 0.02, 16384)))
    run("QN2b d(H, G) above 2.5 x d(G, M)", "FAIL", mut=lambda w: c1(w)["pairs"].update(HG=pair(0.02501, 0.02, 16384)))
    run("QN2c D on U: d(D, G) above 2.5 x d(G, M)", "FAIL", mut=lambda w: c1(w, 16384, "U")["pairs"].update(DG=pair(0.02501, 0.02, 16384)))
    run("QN4a a nonfinite value in H", "FAIL", mut=lambda w: c1(w)["zero"]["H"].update(nonfinite=1))
    run("QN4b a token without a local route not +0 in G", "FAIL", mut=lambda w: c1(w, 8192, "U")["zero"]["G"].update(rows_not_plus_zero=1))
    run("QN6 is report only: G's N1 failing on U at 16384 leaves PASS", "PASS",
        mut=lambda w: c1(w, 16384, "U")["pairs"].update(GM=pair(0.02, 0.05, 16384)) or None,
        extra=lambda r: any(v["N1_d"] is False for v in r["extension"]["qn6"].values()))
    # ---- shared references (v27 B1) and paths
    run("R1 HM.den differs from GM.den (the same M)", "INCOMPLETE", mut=lambda w: c1(w)["pairs"]["HM"].update(den=4.0e6))
    run("R2 a plant's vsG den differs from HG's (the same G)", "INCOMPLETE", mut=lambda w: c1(w)["plants"]["pos_hot"]["vsG"].update(den=1.0e4))
    run("R3 GG is not a self-comparison", "INCOMPLETE", mut=lambda w: c1(w)["pairs"]["GG"].update(num=1.0, bits_equal=False))
    run("P1 H on S without the decode-once kernels", "INVALID", mut=lambda w: c1(w)["arms"]["H"].update(hot=hot(False)))
    run("P2 G decoded an expert", "INVALID", mut=lambda w: c1(w)["arms"]["G"].update(hot=hot(True)))
    run("P3 L not the chunk loop", "INVALID", mut=lambda w: c1(w)["arms"]["L"].update(launch_rows=[384]))
    run("P4 a missing arm in a case", "INCOMPLETE", mut=lambda w: c1(w)["arms"].pop("L"))
    # ---- K1, K2, M1, B1, B2
    run("K1a an H output differing from its synced reference", "FAIL", mut=lambda w: w["num"]["k1"]["H"]["8192"].update(mismatch_calls=[0, 1]))
    run("K1b the two inputs gave identical outputs (H7: nothing tested)", "INVALID", mut=lambda w: w["num"]["k1"]["G"]["16384"].update(refs_differ=False))
    run("K1c one input only", "INCOMPLETE", mut=lambda w: w["num"]["k1"]["G"]["8192"].update(inputs=1))
    run("K2a all-local completed in one plan pass (no split)", "FAIL",
        mut=lambda w: w["num"]["items"][TAGS[0]]["k2"]["arms"]["H"].update(plan_calls=1, plan_rows=[24576], launch_rows=chunk(24576)))
    run("K2f H's plan count inconsistent with its plan passes", "INVALID", mut=lambda w: w["num"]["items"][TAGS[0]]["k2"]["arms"]["H"].update(plan_calls=1))
    run("P7 H on S decoded another expert set (the 2,048 threshold not applied)", "INVALID", mut=lambda w: c1(w)["arms"]["H"].update(hot=hot([0, 1, 2, 3])))
    run("P8 H on S: the cold plan still holds a hot expert's rows", "INVALID",
        mut=lambda w: c1(w)["arms"]["H"].update(plan_rows=[c1(w)["arms"]["G"]["plan_rows"][0]], launch_rows=c1(w)["arms"]["G"]["launch_rows"]))
    run("P9 L ran a regroup plan", "INVALID", mut=lambda w: c1(w, 8192, "U")["arms"]["L"].update(plan_rows=[384], plan_calls=1))
    run("P10 a v2f plant recorded on arm G", "INVALID", mut=lambda w: c1(w)["plants"]["kshuffle"].update(arm="G"))
    run("P11 timing: H on Z launched G's full plan (its hot expert also regrouped)", None, "INVALID",
        mut=lambda w: w["time_b3"]["cells"][f"{TAGS[2]}|Z|16384"]["paths"]["H"].update(launch_rows=w["time_b3"]["cells"][f"{TAGS[2]}|Z|16384"]["paths"]["G"]["launch_rows"]))
    run("P12 timing: a breakable graph's break count True (not the integer 1)", None, "INVALID",
        mut=lambda w: w["time_b1"]["cells"][f"{TAGS[0]}|S|8192"]["bcg"]["H"].update(breaks=True))
    run("K2b d(H, G) above 2.5 x d(G, M) on all-local", "FAIL", mut=lambda w: w["num"]["items"][TAGS[0]]["k2"]["pairs"].update(HG=pair(0.02501, 0.02, 16384)))
    run("K2c H took no decode-once kernel on all-local (the split may halve the counts, Fable R8): report only, PASS", "PASS",
        mut=lambda w: w["num"]["items"][TAGS[0]]["k2"]["arms"]["H"].update(hot=hot(False)),
        extra=lambda r: r["extension"]["k2_hot"][TAGS[0]] is False and r["extension"]["k2_hot"][TAGS[1]] is True)
    run("K2d H's decode-once record malformed on all-local", "INCOMPLETE",
        mut=lambda w: w["num"]["items"][TAGS[0]]["k2"]["arms"]["H"].update(hot={"decode": 1, "gate_up": 0, "down": 0, "hot": [[]]}))
    run("K2e a split pass's dropped hot choice, no kernel call (v2f R8): idle, PASS", "PASS",
        mut=lambda w: w["num"]["items"][TAGS[0]]["k2"]["arms"]["H"].update(hot={"decode": 0, "gate_up": 0, "down": 0, "hot": [[1, 2, 3], [], []]}),
        extra=lambda r: r["extension"]["k2_hot"][TAGS[0]] is False)
    run("QS1d H on U launches no kernel, but its hot list is not one pass's: INVALID", None, "INVALID",
        mut=lambda w: w["time_b2"]["cells"][f"{TAGS[1]}|U|8192"]["paths"]["H"].update(hot={"decode": 0, "gate_up": 0, "down": 0, "hot": [[4], [], []]}))
    run("QS1e H on U with partial kernel counts: INCOMPLETE", None, "INCOMPLETE",
        mut=lambda w: w["time_b2"]["cells"][f"{TAGS[1]}|U|8192"]["paths"]["H"].update(hot={"decode": 1, "gate_up": 0, "down": 0, "hot": [[4]]}))
    run("P5 H on Z without the decode-once kernels", "INVALID", mut=lambda w: c1(w, 8192, "Z")["arms"]["H"].update(hot=hot(False)))
    run("P6 D on U without the decode-once kernels", "INVALID", mut=lambda w: c1(w, 16384, "U")["arms"]["D"].update(hot=hot(False)))
    run("M1a S at 900 MB exactly: PASS", "PASS", mut=lambda w: w["num"]["items"][TAGS[0]]["m1"]["S"].update(max_allocated=10**10 + 900_000_000))
    run("M1b S one byte above 900 MB", "FAIL", mut=lambda w: w["num"]["items"][TAGS[0]]["m1"]["S"].update(max_allocated=10**10 + 900_000_001))
    run("M1c U one byte above 450 MB", "FAIL", mut=lambda w: w["num"]["items"][TAGS[2]]["m1"]["U"].update(max_allocated=10**10 + 450_000_001))
    run("B1a a B1 replay not bit-identical", "FAIL", mut=lambda w: w["num"]["b1"]["8192"].update(mismatch_replays=[0, 1, 0], replay_num=[0.0] * 199 + [1.0]))
    run("B2a a B2 replay beyond 2^-10", "FAIL", mut=lambda w: w["num"]["b2"]["16384"]["replay_num"].__setitem__(5, (2.0 ** -9) ** 2 * 1.0e6))
    # ---- provenance and identity (v27 B2 / B3)
    run("V1 the loaded maps removed", "INCOMPLETE", "INCOMPLETE", mut=lambda w: [w[k].pop("loaded") for k in ("num", "time_b1", "time_b2", "time_b3")])
    run("V2 one M digest of num removed", "INCOMPLETE", "INCOMPLETE", mut=lambda w: w["num"]["loaded"].pop(f"m_{TAGS[0]}_16384_Z"))
    run("V3 num's tree map is the stock tree's", "INVALID", "INVALID", mut=lambda w: w["num"].update(tree_files=dict(w["stock"]["tree_files"])))
    run("V4 a timing block read A routes (outside its set)", None, "INCOMPLETE",
        mut=lambda w: w["time_b2"]["loaded"].update({f"ids_{TAGS[0]}_16384_A": w["stock"]["inputs"][f"ids_{TAGS[0]}_16384_A"]}))
    run("V5 a false fallback", "FAIL", "INCOMPLETE", mut=lambda w: w["num"]["items"][TAGS[3]]["layer"].update(fast=False))
    # v29: Sol's v26 / v27 cases (v28's SOL5, SOL7, SOLD3-SOLD7) and v28's Q / I cases, on the v29 layout. v28's SOLD4-SOLD7
    # read SPEED INCOMPLETE through v28's S3 (the dispatch rule read num's item records); v29 has no S3 (Fable's v2f rules),
    # so speed reads no num item record and those rows leave speed GO, while the extension still reads FAIL / INCOMPLETE.
    # E-D's invariant (one precondition per item for every reader of its records) holds: reads_num and the extension's
    # rules are num's only per-item readers, and both use layer.fast (V8: fast with its digests absent is INCOMPLETE in both).
    LAST = TAGS[-1]

    def drop_digests(w, tag=LAST):
        for k in [k for k in w["num"]["loaded"] if f"_{tag}_" in k]:
            w["num"]["loaded"].pop(k)

    run("V6 (SOL5) a stock input changed and the loaded proofs erased", "INCOMPLETE", "INCOMPLETE",
        mut=lambda w: [w["stock"]["inputs"].update(x_16384="0" * 32)] + [w[k].pop("loaded") for k in ("num", "time_b1", "time_b2", "time_b3")])
    run("V7 (SOL7) the stock stage's tree map is the patched one", "INVALID", "INVALID",
        mut=lambda w: w["stock"].update(tree_files=dict(w["num"]["tree_files"])))
    run(f"V8 (SOLD3) {LAST} fast, its digests absent", "INCOMPLETE", "INCOMPLETE", mut=drop_digests)
    run(f"V9 (SOLD4) {LAST} fast=False, its digests absent", "FAIL", "GO",
        mut=lambda w: [w["num"]["items"][LAST]["layer"].update(fast=False), drop_digests(w)])
    run(f"V10 (SOLD5) {LAST}'s layer record absent, its digests absent", "INCOMPLETE", "GO",
        mut=lambda w: [w["num"]["items"][LAST].pop("layer"), drop_digests(w)])
    run(f"V11 (SOLD6) the K / B item ({K_ITEM}): layer record absent, digests absent", "INCOMPLETE", "GO",
        mut=lambda w: [w["num"]["items"][K_ITEM].pop("layer"), drop_digests(w, K_ITEM)])
    run(f"V12 (SOLD7) {LAST}'s whole num record absent, its digests absent", "INCOMPLETE", "GO",
        mut=lambda w: [w["num"]["items"].pop(LAST), drop_digests(w)])
    run("Q2 num not completed (stopped by its budget)", "INCOMPLETE", "INCOMPLETE", mut=lambda w: w["num"].update(stopped="budget passed"))
    run("Q3 no num record", "INCOMPLETE", "INCOMPLETE", mut=lambda w: w.update(num=None))
    run("Q4 the stock stage's WGS package importable", "INVALID", "INVALID", mut=lambda w: w["stock"].update(wgs_package_present=True))
    run("Q5 a stock layer on the fast path", "INVALID", "INVALID", mut=lambda w: w["stock"]["items"][TAGS[0]]["layer"].update(fast=True))
    run("Q6 a stock input not written", "INCOMPLETE", "INCOMPLETE", mut=lambda w: w["stock"]["inputs"].pop("x_4096"))
    run("Q7 a numerics failure leaves speed alone: EXT FAIL, SPEED GO", "FAIL", "GO", mut=lambda w: c1(w)["pairs"].update(HG=pair(0.02501, 0.02, 16384)))
    run("I1 an input read with another md5 than written", "INVALID", mut=lambda w: w["num"]["loaded"].update({"x_8192": "0" * 32}))
    run("I2 an M output read with another md5", "INVALID", mut=lambda w: w["num"]["loaded"].update({f"m_{TAGS[0]}_8192_U": "1" * 32}))
    # ---- speed: the rules at both sides
    run("QS0a L/G on U at 16384 = 1.60 exactly: GO", None, "GO", mut=lambda w: set_ms(w, "U", 16384, L=8.0))
    run("QS0b L/G on S at 16384 below 1.25: BETWEEN", None, "BETWEEN", mut=lambda w: set_ms(w, "S", 16384, L=6.2))
    run("QS1a |H/G - 1| just inside 0.03 on U at 8192 (1.0299): GO", None, "GO", mut=lambda w: set_ms(w, "U", 8192, H=5.0 * 1.0299))
    run("QS1b |H/G - 1| above 0.03 on U at 8192: STOP", None, "STOP", mut=lambda w: set_ms(w, "U", 8192, H=5.16))
    # v30 (Sol's v29 B1, his reproducer): one U cell's H decoding at a report-only shape is a path error (INVALID), never Q-S1's
    # STOP; the rule-shape STOP stays (QS1c). On v29's scorer RS1 / RS2 read SPEED STOP (the runner's control ff_v29_report_shape_stop)
    run("RS1 H decoded on U at the report-only shape 4096: INVALID, not STOP", "PASS", "INVALID",
        mut=lambda w: w["time_b1"]["cells"][f"{TAGS[0]}|U|4096"]["paths"]["H"].update(hot=hot(True)))
    run("RS2 H decoded on U at the report-only shape 12288: INVALID, not STOP", "PASS", "INVALID",
        mut=lambda w: w["time_b1"]["cells"][f"{TAGS[0]}|U|12288"]["paths"]["H"].update(hot=hot(True)))
    run("RS3 H decoded on U at the rule shape 8192: STOP (Q-S1 launches)", None, "STOP",
        mut=lambda w: w["time_b1"]["cells"][f"{TAGS[0]}|U|8192"]["paths"]["H"].update(hot=hot(True)),
        extra=lambda r: r["speed"]["rules"]["Q-STOP"] == {"Q-S1 launches": True})
    run("QS1c H decoded on U: STOP", None, "STOP", mut=lambda w: w["time_b1"]["cells"][f"{TAGS[0]}|U|16384"]["paths"]["H"].update(hot=hot(True)))
    run("QS2a G/H on S at 16384 = 1.15 (BETWEEN at 1.149)", None, "BETWEEN", mut=lambda w: set_ms(w, "S", 16384, H=5.0 / 1.149))
    run("QS2b G/H on S at 8192 below 1.05: BETWEEN", None, "BETWEEN", mut=lambda w: set_ms(w, "S", 8192, H=5.0 / 1.04))
    run("QS3a H/G on Z at 16384 = 1.03 exactly: GO", None, "GO", mut=lambda w: set_ms(w, "Z", 16384, H=5.15))
    run("QS3b H/G on Z at 16384 above 1.03: STOP", None, "STOP", mut=lambda w: set_ms(w, "Z", 16384, H=5.16))
    run("QSTOPa G/H on S at 16384 below 1.05: STOP", None, "STOP", mut=lambda w: set_ms(w, "S", 16384, H=5.0 / 1.04))
    run("QSTOPb G/H on S at 16384 = 1.05 exactly: BETWEEN (not STOP; Q-S2 fails)", None, "BETWEEN", mut=lambda w: set_ms(w, "S", 16384, H=5.0 / 1.05))
    run("AA1 A/A G/G2 outside 2 % at a rule cell: INVALID", None, "INVALID", mut=lambda w: set_ms(w, "Z", 16384, G2=5.11))
    run("AA2 A/A just inside 2 % (G/G2 = 1.0199): GO", None, "GO", mut=lambda w: set_ms(w, "Z", 16384, G2=5.0 / 1.0199))
    run("LH the L / H row is reported on S", None, "GO", extra=lambda r: abs(r["speed"]["report_rows"]["L/H on S"][16384] - 2.5) < 1e-9)
    # ---- the clock states (Fable's stop-rule call 6.3)
    cap = lambda sms: clk_lines(bits=0x4, sms=sms)  # noqa: E731
    run("CK1 COMMON THROTTLE (only sw_power_cap, mean busy SM >= 90 % of max): GO stands", None, "GO",
        mut=lambda w: w["clk"].update(time_b1=cap([1980, 1800] * 10)), extra=lambda r: r["speed"]["clocks"]["time_b1"]["state"] == "COMMON THROTTLE")
    run("CK2 mean busy SM below 90 % of max: INVALID", None, "INVALID", mut=lambda w: w["clk"].update(time_b2=cap([1980, 1500] * 10)))
    run("CK3 another slowdown bit (hw_slowdown): INVALID", None, "INVALID", mut=lambda w: w["clk"].update(time_b3=clk_lines(bits=0x8, sms=[1980, 1900] * 10)))
    run("CK4 the memory clock varies under the cap: INVALID", None, "INVALID",
        mut=lambda w: w["clk"].update(time_b1="".join(clk_lines(bits=0x4, sms=[1900], mem=m) for m in (3201, 2619) * 10)))
    run("CK5 under COMMON THROTTLE a STOP that misses by less than the clock deficit: BETWEEN", None, "BETWEEN",
        mut=lambda w: [w["clk"].update(time_b1=cap([1980, 1800] * 10)), set_ms(w, "S", 16384, H=5.0 / 1.04)])
    run("CK6 under COMMON THROTTLE a STOP that misses by more than the deficit: STOP", None, "STOP",
        mut=lambda w: [w["clk"].update(time_b1=cap([1980, 1950] * 10)), set_ms(w, "S", 16384, H=5.0 / 1.0)])

    def drift(w):
        w["clk"].update(time_b1=cap([1980, 1800] * 10))
        for key, c in w["time_b3"]["cells"].items():
            if key.endswith("|S|16384"):
                c["ms"]["H"] = [4.0 * 1.03] * 7

    run("CK7 under COMMON THROTTLE the three blocks' G/H on S differ by more than 2 %: INVALID", None, "INVALID", mut=drift)
    run("CK8 no clock log for a block", None, "INVALID", mut=lambda w: w["clk"].update(time_b2=None))
    # ---- the CLI
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        write(td, world())
        p = subprocess.run([sys.executable, "-I", "-B", str(SC_PATH), "--results", str(td)], capture_output=True, text=True)
        check("CLI the scorer writes v2e_report.json and V2E.md and exits 0 (PASS)", p.returncode == 0 and (td / "50_v2e/v2e_report.json").exists()
              and (td / "50_v2e/V2E.md").exists() and "L / H on S" in (td / "50_v2e/V2E.md").read_text(), (p.returncode, p.stdout[-200:]))
    n = sum(RESULTS)
    print(f"M0E_V2E_SCORE_FIXTURES {n}/{len(RESULTS)} OK")
    return 0 if n == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
