#!/usr/bin/env python3
"""The M0e scorer (box/m0e_score.py) on fabricated result directories: every outcome class must map to its verdict.
Standard library only:  python3 -I -B serving/m0e_20261105/tests/fixtures_scorer.py   -> tests/out/fixtures_scorer.log"""
import copy
import importlib.util
import json
import math
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("m0e_score", HERE.parent / "box/m0e_score.py")
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)
ITEMS = json.loads((HERE.parent / "manifest/items.json").read_text())["items"]
A = [it["tag"] for it in ITEMS if it["part"] == "A"]
B = [it["tag"] for it in ITEMS if it["part"] == "B"]
RESULTS = []


def defects(builds):
    out = []
    for b in builds:
        out += [{"defect": "Q-expert", "build": b, "stat": "bias", "bias": 0.46, "excess": 7e-5, "dose": {"steps": 0.466, "rel": 0.004}},
                {"defect": "K-expert", "build": b, "stat": "bias", "bias": 0.69, "excess": 6e-5, "dose": {"steps": 0.7, "rel": 0.0045}},
                {"defect": "K-expert-neg", "build": b, "stat": "bias", "bias": -0.68, "excess": 6e-5, "dose": {"steps": 0.7, "rel": 0.0045}},
                {"defect": "K-scale16", "build": b, "stat": "excess", "bias": -0.09, "excess": 0.024, "dose": {"steps": 5.0, "rel": 0.04},
                 "same_build": True},
                {"defect": "O-group16", "build": b, "stat": "excess", "bias": 0.0, "excess": 0.016, "dose": {"steps": 0.5, "rel": 0.9}}]
    return out


def clean_blocks():
    return {"bias": [0.01 * ((-1) ** i) for i in range(32)], "excess": [1e-4] * 32}


PATH_OK = {"ok": True, "main_calls": [384, 384, 256], "small_calls": [32] * 32}


def part_a_items():
    return {t: {"item": t, "part": "A", "path": dict(PATH_OK), "clean": {"main": clean_blocks(), "small": clean_blocks()},
                "defects": defects(("small",))} for t in A}


def part_b_items():
    recs = {}
    for i, t in enumerate(B):
        recs[t] = {"item": t, "part": "B", "admission": {"outcome": "fast", "log": []}, "path": dict(PATH_OK),
                   "clean": {"main": clean_blocks(), "small": clean_blocks()}, "defects": defects(("main", "small")),
                   "mixed": {"clean": 0.002, "drop_second_route": 0.37, "weight_pairing": 0.75, "expert_swap": 1.4, "bound": 0.0625}}
        if i == 0:
            recs[t]["hook"] = {"fast": True, "natives_freed": ["a", "b", "c", "d"], "derived_weight_cache_error": True,
                               "buffers": ["1", "2", "3", "4", "5"], "forwards": [{"T": T, "finite": True, "equal_to_runner": True} for T in (1, 8, 33, 400)]}
    return recs


def write(d: Path, a_items, b_items, *, a_stage=None, b_stage=None, b=True, fetch="complete", cleanup=True, a_rc="0", b_rc="0"):
    (d / "fetch").mkdir(parents=True)
    (d / "fetch/fetch_state.json").write_text(json.dumps({"status": fetch}))
    (d / "cleanup_receipt.json").write_text(json.dumps({"verified": cleanup}))
    pa = d / "10_part_a"
    (pa / "run/items").mkdir(parents=True)
    (pa / "exitcode").write_text(a_rc + "\n")
    (pa / "run/stage_part_a.json").write_text(json.dumps(a_stage or {"verdict": "DONE", "items_done": list(a_items), "items_failed": []}))
    for t, r in a_items.items():
        (pa / "run/items" / f"{t}.json").write_text(json.dumps(r))
    code, art = S.part_a(d)   # as the launcher does, before Part B
    if b and code == 0:
        pb = d / "20_part_b"
        (pb / "run/items").mkdir(parents=True)
        (pb / "exitcode").write_text(b_rc + "\n")
        st = b_stage or {"verdict": "DONE", "items_done": list(b_items), "items_failed": [], "small_bounds": [art["bias"]["bound"], art["excess"]["bound"]]}
        (pb / "run/stage_part_b.json").write_text(json.dumps(st))
        for t, r in b_items.items():
            (pb / "run/items" / f"{t}.json").write_text(json.dumps(r))
    return code, art


def case(name, want, mutate=None, **kw):
    a, b = part_a_items(), part_b_items()
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        if mutate:
            out = mutate(a, b, d)
            if out is not None:
                kw.update(out)
        write(d, a, b, **kw)
        if "post" in kw:
            pass
        if POST.get(name):
            POST[name](d)
        got = S.final(d)
        verdict = json.loads((d / "summary.json").read_text())["verdict"]
    ok = got == S.CODES[want]
    RESULTS.append((name, ok))
    print(f"{'OK  ' if ok else 'FAIL'} {name}: want {want} ({S.CODES[want]}), got {verdict} ({got})", flush=True)


POST = {}


def main() -> int:
    case("S0 a complete clean run", "PASS")
    case("S1 a missing Part B item", "INCOMPLETE", lambda a, b, d: b.pop(B[3]) and None)
    def dup(a, b, d):
        return {"b_stage": {"verdict": "DONE", "items_done": B + [B[0]], "items_failed": [], "small_bounds": None}}
    case("S2 a duplicate item", "INCOMPLETE", dup)
    def no_small(a, b, d):
        for r in b.values():
            r["defects"] = [x for x in r["defects"] if x["build"] != "small"]
    case("S3 an absent build (no small-build defects)", "INCOMPLETE", no_small)
    def bad_dose(a, b, d):
        b[B[5]]["defects"][0]["dose"]["steps"] = 0.2
    case("S4 an invalid dose", "INVALID", bad_dose)
    def nan(a, b, d):
        b[B[6]]["defects"][3]["excess"] = float("nan")
    case("S5 NaN in a required statistic", "INVALID", nan)
    def weak(a, b, d):
        for r in a.values():
            r["defects"][0]["bias"] = 0.03  # D / N = 3 < 4
    case("S6 no small-build separation: Part B skipped", "NOT SEPARABLE", weak)
    def weak_but_b(a, b, d):
        for r in a.values():
            r["defects"][0]["bias"] = 0.03  # D / N = 3 < 4
        return {"b": False}
    POST["S6b Part B ran although Part A did not separate"] = lambda d: (d / "20_part_b/run").mkdir(parents=True)
    case("S6b Part B ran although Part A did not separate", "INVALID", weak_but_b)
    def exact_fail(a, b, d):
        b[B[2]]["admission"] = {"outcome": "stock", "log": ["stock Marlin (AdmissionRejected: repack is not lossless: ...)"]}
    case("S7 an exact-check failure on a clean item (falls back)", "FAIL", exact_fail)
    def fallback(a, b, d):
        b[B[9]]["admission"] = {"outcome": "stock", "log": ["stock Marlin (AdmissionRejected: small build, local expert 3: |bias| ...)"]}
    case("S8 a clean false fallback", "FAIL", fallback)
    def crash(a, b, d):
        return {"b_stage": {"verdict": "CRASH", "error": "RuntimeError: injected", "items_done": B[:4], "items_failed": []}, "b_rc": "4"}
    case("S9 a Part B crash", "INCOMPLETE", crash)
    def timeout(a, b, d):
        return {"b_rc": "137"}
    case("S10 a Part B timeout (killed by its cap)", "INCOMPLETE", timeout)
    def wrong_path(a, b, d):
        b[B[1]]["path"]["ok"] = False
    case("S11 a wrong build path", "INVALID", wrong_path)
    def missed(a, b, d):
        b[B[4]]["defects"][3]["excess"] = 0.001
    case("S12 a missed required defect", "FAIL", missed)
    def mixed_missed(a, b, d):
        b[B[7]]["mixed"]["drop_second_route"] = 0.03
    case("S13 a missed mixed-route mutant (dropped second local route)", "FAIL", mixed_missed)
    case("S14 cleanup not verified", "INCOMPLETE", cleanup=False)
    case("S15 the fetch failed closed", "FETCH FAILED CLOSED", fetch="aborted")
    POST["S16 the frozen Part A artifact tampered after hashing"] = lambda d: (d / "10_part_a/small_bounds.json").write_text(
        (d / "10_part_a/small_bounds.json").read_text().replace('"separable": true', '"separable": true ').replace("0.0", "0.9", 1))
    case("S16 the frozen Part A artifact tampered after hashing", "INVALID")
    def other_bounds(a, b, d):
        return {"b_stage": {"verdict": "DONE", "items_done": B, "items_failed": [], "small_bounds": [9.0, 9.0]}}
    case("S17 Part B ran with other bounds than the artifact", "INVALID", other_bounds)
    def integrity(a, b, d):
        b[B[0]]["admission"] = {"outcome": "integrity: bank bytes changed", "log": []}
    case("S18 an integrity failure on a clean item", "FAIL", integrity)
    def no_hook(a, b, d):
        b[B[0]].pop("hook")
    case("S19 the hook-path record missing", "INCOMPLETE", no_hook)
    def bad_hook(a, b, d):
        b[B[0]]["hook"]["forwards"][2]["equal_to_runner"] = False
    case("S19b the real hook forward differs from the runner", "FAIL", bad_hook)
    def a_path(a, b, d):
        a[A[0]]["path"]["ok"] = False
    case("S20 a Part A path failure: Part B skipped", "INVALID", a_path)
    def a_missing(a, b, d):
        a.pop(A[2])
    case("S21 a missing Part A item: Part B skipped", "INCOMPLETE", a_missing)
    def unplanned(a, b, d):
        b["L99.r0"] = copy.deepcopy(b[B[0]])
        b["L99.r0"]["item"] = "L99.r0"
        b["L99.r0"].pop("hook")
    case("S22 an unplanned extra item", "INCOMPLETE", unplanned)
    n = sum(ok for _, ok in RESULTS)
    print(f"M0E_SCORER_FIXTURES {n}/{len(RESULTS)} OK")
    return 0 if n == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
