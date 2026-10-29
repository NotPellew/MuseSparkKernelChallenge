#!/usr/bin/env python3
"""summarize.py on synthetic result.json sets: every D1-D7 band and every rejection path (no GPU, no SGLang).

  python3 serving/rehearsal_2026-10-30/test_summarize.py      # prints TEST_SUMMARIZE OK (n cases)
A case = (mutation of a complete, valid result set) -> expected exit code and expected verdicts.
"""
import copy
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import summarize  # noqa: E402
from test_offline import fake_trace  # noqa: E402


def outs(c, step_s=0.05, ttft=0.10, ids_fn=None):
    o = []
    for i in range(c):
        ids = ids_fn(i) if ids_fn else list(range(220))
        o.append({"ids": ids, "ttft": ttft, "wall": ttft + 110 * step_s, "n": 220, "verify_ct": 110, "accept_len": 2.0})
    return o


def rung(c, turns, step_s=0.05, ttft=0.10, profiled_turn=None, ids_fn=None):
    return {"c": c, "tag": "x", "turns": [{"turn": t, "wall": ttft + 110 * step_s, "profiled": t == profiled_turn,
                                           "outs": outs(c, step_s, ttft, (lambda i, t=t: ids_fn(i, t)) if ids_fn else None)}
                                          for t in range(turns)]}


def arm(name, *, layers, fast, rungs, turns, repeat, passes=1, step_s=0.05, ttft=0.10, prof=(), ids_fn=None,
        layout="wgs", build=20.0, per_layer=1.0):
    rs = [rung(c, turns, step_s, ttft, 1 if c in prof else None, ids_fn) for _ in range(passes) for c in rungs]
    r = {"arm": name.split(".")[0], "ok": True, "rc": 0, "error": None, "errors": [], "expected_layers": layers,
         "startup_s": 300.0, "rungs": rs, "repeat": [rung(c, turns, step_s, ttft, None, ids_fn) for c in repeat],
         "traces": {}, "n_fast": layers if fast else 0, "n_fallback": 0, "fast_layouts": [layout] if fast else [],
         "fast_build_s": [build] + [0.0] * (layers - 1) if fast else [],
         "fast_total_s": [build + per_layer] + [per_layer] * (layers - 1) if fast else [],
         "fast_copies_gib": [0.84375] * layers if fast else [], "args": {"passes": passes}}
    return r


def write_set(root, arms, mhz=1830, traces=True):
    for name, r in arms.items():
        d = os.path.join(root, name)
        os.makedirs(os.path.join(d, "prof"), exist_ok=True)
        if traces and r["expected_layers"] == 62:  # shard62 arms profile c = 1 / 16 / 32
            for c in (1, 16, 32):
                pid = f"{name}_p0_c{c}"
                p = os.path.join(d, "prof", f"{pid}-{pid}-TP-0.trace.json.gz")
                fake_trace(p, moe_us=300 if name == "stock" else 150, scale=60.0)  # busy ~48 / ~39 ms per step
                r["traces"][pid] = [p]
        with open(os.path.join(d, "result.json"), "w") as fh:
            json.dump(r, fh)
        with open(os.path.join(d, "smi.csv"), "w") as fh:
            fh.write(f"2026/10/30 00:00:00.000, {mhz}, 3201, 500, 50, 99, 1000, 0x0\n" * 20)


def shard62(**kw):
    s = {"stock": arm("stock", layers=62, fast=False, rungs=[1, 4, 16, 32], turns=3, repeat=[16], step_s=0.05, prof=(1, 16, 32)),
         "ourswgs": arm("ourswgs", layers=62, fast=True, rungs=[1, 4, 16, 32], turns=3, repeat=[16], step_s=0.04, prof=(1, 16, 32))}
    return s


def portcheck(root, bad=0, rows=8, err=False):
    p = os.path.join(root, "port_check.json")
    res = [{"marlin_T": 8, "lo": 0}] * rows + ([{"marlin_error": "x"}] if err else [])
    json.dump({"bad": bad, "h200": True, "results": res}, open(p, "w"))
    return p


def det(**kw):
    d = {}
    for a in ("image", "stock", "ourswgs"):
        for s in ("s0", "s1"):
            d[f"{a}.{s}"] = arm(f"{a}.{s}", layers=2, fast=(a == "ourswgs"), rungs=[4, 16], turns=2, repeat=[], passes=2)
    return d


def run(mode, arms_map, *, mhz=1830, traces=True, pc=None, mutate=None):
    tmp = tempfile.mkdtemp(prefix="rh_sum_")
    try:
        arms_map = copy.deepcopy(arms_map)
        if mutate:
            mutate(arms_map)
        write_set(tmp, arms_map, mhz=mhz, traces=traces)
        args = [tmp, "--mode", mode]
        if mode == "shard62":
            args += ["--portcheck", pc(tmp) if pc else portcheck(tmp)]
        import io
        import contextlib
        with contextlib.redirect_stdout(io.StringIO()):
            rc = summarize.main(args)
        S = json.load(open(os.path.join(tmp, f"summary_{mode}.json")))
        return rc, {k: v["verdict"] for k, v in S["decisions"].items()}, S
    finally:
        shutil.rmtree(tmp)


def main():
    n = 0

    def expect(label, got, rc, verdicts=None):
        nonlocal n
        n += 1
        grc, gv, S = got
        assert grc == rc, f"{label}: rc {grc} != {rc}; errors {S['errors']}; verdicts {gv}"
        for k, v in (verdicts or {}).items():
            assert gv.get(k) == v, f"{label}: {k} = {gv.get(k)} != {v}"
        print(f"  ok  {label:46s} rc={grc} " + " ".join(f"{k}={gv[k]}" for k in sorted(gv)))

    base = shard62()
    expect("shard62 complete, ratio 0.80", run("shard62", base), 0,
           {"clock": "PASS", "D1": "GO", "D2": "PASS", "D3": "OK", "D4": "MATCH", "D6": "MOE-FIRST", "D7": "NOT-WORSE"})

    def ratio(r):
        def m(a):
            for rr in a["ourswgs"]["rungs"] + a["ourswgs"]["repeat"]:
                for t in rr["turns"]:
                    for o in t["outs"]:
                        o["wall"] = o["ttft"] + 110 * 0.05 * r
        return m
    expect("D1 ratio 0.90 -> GO (boundary)", run("shard62", base, mutate=ratio(0.90)), 0, {"D1": "GO"})
    expect("D1 ratio 0.95 -> SMALL", run("shard62", base, mutate=ratio(0.95)), 0, {"D1": "SMALL"})
    expect("D1 ratio 0.97 -> NO-GO (boundary)", run("shard62", base, mutate=ratio(0.97)), 0, {"D1": "NO-GO"})

    def ttft(x):
        def m(a):
            for rr in a["ourswgs"]["rungs"]:
                for o in rr["turns"][0]["outs"]:
                    w = o["wall"] - o["ttft"]
                    o["ttft"] = 0.10 * x
                    o["wall"] = o["ttft"] + w
        return m
    expect("D2 TTFT x1.49 -> PASS", run("shard62", base, mutate=ttft(1.49)), 0, {"D2": "PASS"})
    expect("D2 TTFT x1.51 -> RISK", run("shard62", base, mutate=ttft(1.51)), 0, {"D2": "RISK"})
    expect("D2 TTFT x1.99 -> RISK", run("shard62", base, mutate=ttft(1.99)), 0, {"D2": "RISK"})
    expect("D2 TTFT x1.8 -> RISK", run("shard62", base, mutate=ttft(1.8)), 0, {"D2": "RISK"})
    expect("D2 TTFT x2.5 -> FAIL, rc 4", run("shard62", base, mutate=ttft(2.5)), 4, {"D2": "FAIL"})

    def stock_overhead(a):  # stock unprofiled step 80 ms vs ~48 ms GPU busy: 40 % non-forward
        for rr in a["stock"]["rungs"] + a["stock"]["repeat"]:
            for t in rr["turns"]:
                for o in t["outs"]:
                    o["wall"] = o["ttft"] + 110 * 0.08
    expect("D6 stock overhead 40 % -> PROMOTE", run("shard62", base, mutate=stock_overhead), 0, {"D6": "PROMOTE-OVERHEAD"})

    def slow_prep(a):
        a["ourswgs"]["fast_build_s"] = [300.0] + [0.0] * 61
        a["ourswgs"]["fast_total_s"] = [306.0] + [6.0] * 61
    expect("D3 300 s + 62 x 6 s = 672 s -> RISK", run("shard62", base, mutate=slow_prep), 0, {"D3": "RISK"})

    def flip(a):  # candidate flips one token in conv 0, turn 1, at every rung
        for rr in a["ourswgs"]["rungs"]:
            rr["turns"][1]["outs"][0]["ids"] = [7] + list(range(1, 220))
    expect("D4 stock exact, cand flips -> TOLERANCE", run("shard62", base, mutate=flip), 0, {"D4": "TOLERANCE-DECIDES"})

    def cand_nondet(a):
        a["ourswgs"]["repeat"][0]["turns"][2]["outs"][3]["ids"] = [9] * 220
    expect("D7 cand repeat differs -> CONFIRMED", run("shard62", base, mutate=cand_nondet), 0, {"D7": "NONDETERMINISM-CONFIRMED"})

    def fallback(a):
        a["ourswgs"]["n_fast"], a["ourswgs"]["n_fallback"] = 61, 1
    expect("REJECT ours arm with a fallback layer", run("shard62", base, mutate=fallback), 1)

    def few_fast(a):
        a["ourswgs"]["n_fast"] = 2
    expect("REJECT ours arm with n_fast 2 of 62", run("shard62", base, mutate=few_fast), 1)

    def split_layout(a):
        a["ourswgs"]["fast_layouts"] = ["split"]
    expect("REJECT ourswgs arm in layout split", run("shard62", base, mutate=split_layout), 1)

    def stored_bad(a):
        a["ourswgs"]["ok"], a["ourswgs"]["rc"], a["ourswgs"]["error"] = False, 3, "fell back"
    expect("REJECT stored ok=false", run("shard62", base, mutate=stored_bad), 1)

    def stock_fast(a):
        a["stock"]["n_fast"] = 1
    expect("REJECT stock arm with a fast layer", run("shard62", base, mutate=stock_fast), 1)
    expect("REJECT missing stock arm", run("shard62", base, mutate=lambda a: a.pop("stock")), 1)
    expect("REJECT missing c=32 rung", run("shard62", base, mutate=lambda a: a["ourswgs"]["rungs"].pop()), 1)
    expect("REJECT missing repeat", run("shard62", base, mutate=lambda a: a["stock"].update(repeat=[])), 1)

    def short(a):
        a["stock"]["rungs"][2]["turns"][1]["outs"][0]["n"] = 219
    expect("REJECT a turn with 219 tokens", run("shard62", base, mutate=short), 1)
    expect("REJECT zero traces", run("shard62", base, traces=False), 1, {"D6": "INVALID"})
    expect("REJECT clock 1600 MHz (timings INVALID)", run("shard62", base, mhz=1600), 1, {"clock": "FAIL", "D1": "INVALID"})
    expect("REJECT port check bad=1", run("shard62", base, pc=lambda t: portcheck(t, bad=1)), 1)
    expect("REJECT port check Marlin error", run("shard62", base, pc=lambda t: portcheck(t, err=True)), 1)
    expect("REJECT port check missing", run("shard62", base, pc=lambda t: os.path.join(t, "nope.json")), 1)
    expect("REJECT empty results dir", run("shard62", {}), 1)

    d = det()
    expect("det complete -> D5 PASS", run("det", d), 0, {"D4": "MATCH", "D5": "PASS", "D7": "NOT-WORSE"})

    def stock_differs(a):
        for s in ("s0", "s1"):
            a[f"stock.{s}"]["rungs"][0]["turns"][0]["outs"][1]["ids"] = [5] * 220
    expect("det stock != image, image exact -> D5 FAIL rc 4", run("det", d, mutate=stock_differs), 4, {"D5": "FAIL"})

    def image_nondet(a):  # image differs across restarts at one turn; stock matches each start's image exactly
        for a_ in ("image", "stock"):
            a[f"{a_}.s1"]["rungs"][1]["turns"][0]["outs"][2]["ids"] = [4] * 220
            a[f"{a_}.s1"]["rungs"][3]["turns"][0]["outs"][2]["ids"] = [4] * 220
    expect("det image nondeterministic, stock same -> D4/D5", run("det", d, mutate=image_nondet), 0, {"D5": "PASS"})
    expect("REJECT det missing ourswgs.s1", run("det", d, mutate=lambda a: a.pop("ourswgs.s1")), 1)

    def det_pass(a):
        a["image.s0"]["rungs"] = a["image.s0"]["rungs"][:2]
    expect("REJECT det missing pass 1", run("det", d, mutate=det_pass), 1)
    print(f"TEST_SUMMARIZE OK ({n} cases)")


if __name__ == "__main__":
    main()
