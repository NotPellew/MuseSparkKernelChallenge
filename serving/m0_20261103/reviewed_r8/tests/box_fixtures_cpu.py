#!/usr/bin/env python3
"""Round-3 CPU fixtures for the box batch and the 8-GPU helper: each round-2 review finding must now bite.
CPU only (CUDA hidden); the box driver's GPU calls are replaced by inert stand-ins, the code under test is the real one.

  CUDA_VISIBLE_DEVICES= .venv/bin/python -I serving/m0_20261103/tests/box_fixtures_cpu.py [--r2]

  1. B-R2-1 / R2-B1: a stage verdict FAIL exits 1 (INVALID 3, CRASH 4, PASS 0); the summary exits nonzero for a FAIL, a
     missing verdict, a skipped stage, an incomplete mandatory soak, timing with invalid clocks, or any non-VALID clock
     log, and says QUALIFICATION PASS only for a complete, clean inventory; the launcher refuses --inject-fail off --local.
  2. B-R2-2: every nsys graph's inputs are still alive at its replay (weak references).
  3. B-R2-3: a NaN in a later synced control, a NaN queued output, or a nonzero no-local control fails soak_one; a clean
     run passes. numerics_verdict fails on NaN metrics.
  4. B-R2-4 / R-K stock rule: per T3's decision the x2^-20 case is gated against the oracle only (far from stock: PASS;
     far from the oracle: FAIL) while x2^-8 stays stock-gated; per-case batch, row, expert and bit-identical gates
     against max(floor, 4 x stock A/A) bite; a non-finite stock A/A arm fails; M0 control and oracle-only layouts are not
     stock-gated.
  5. R-K 8-GPU: a worker error, a missing row, a non-220 reply or a short long-class prompt fails `run`; a missing or
     mismatching request or a TTFT above 2x fails `compare`; a missing rank layer, a stock fallback or a Traceback fails
     `layers`.
  Round 4 (delta reviews R-S r3 / R-K r3):
  6. B-R3-1: numerics_verdict FAILs on an empty, control-only, short, duplicated or mislabelled M0b inventory and
     passes only the exact expected inventory (453 cases, pre-registered).
  7. B-R3-2: a mixed-soak failure confined to a synced control keeps a raw witness holding the failing observation.
  8. H-R3-1: compare FAILs on empty or identically incomplete evidence and on missing logprob arrays.
  9. R-K R3-B1: compare FAILs when only long-context TTFT degrades (100x and 3x), or only first-turn TTFT.
 10. H-R3-2: the 8-GPU launcher refuses an absent or differently pinned image before allocating anything, and every
     docker run there carries --pull=never.
--r2 runs fixtures 1-3 against reviewed_r2/box/m0_box.py; --r3 runs fixtures 6-10 against reviewed_r3/box/: both must
FAIL there (the defects the reviews found).
  Round 6 (after the H200 numerics FAIL at late@96 x2^-8_T32; README "Round 6"):
 Round 7 (T3 decisions after the round-6 reviews; round 6's rule A and its fixtures are gone):
 12. the round-5 bit floor, exactly, on the candidate (M0c): permanent must-FAILs: R-S's shared decoder-scale mutation
     (built from the real M0c module's oracle functions with a corrupted _dequant: FAILS on the independent reference
     AND on the bit floor), R-K's no-subnormal case (O == Os, zero subnormal share, 0.89 vs stock), the H200 M0b values;
     the independent-reference identity gate; share range hardening; controls stay report-only.
 13. the box's independent reference: ref_bf16 / ref_stock_first / ref_dequant equal torch's BF16 conversion and the M0c
     module's own _stock_first / _dequant on 2^20+ values (boundaries, ties, signed zeros, E4M3 subnormals), and
     ref_reference equals the M0b and M0c module oracles bit for bit on a random layer (CPU, FP64).
 Round 8 (T3 decisions after the M0c box run):
 15. the module's small-T self-test rule on the REAL _self_test (stubbed inputs / oracle / kernel): the observed
     1.24e-3 T = 1 row PASSES (reviewed_r7's module FAILS it); permanent must-FAILs: a 1e-2 single-row bug at T = 1, a
     6e-3 row at T = 3, every small-T row at 1.5e-3 (pooled), a T = 8 batch at 1.3e-3, a 6e-3 row at T = 16. The box's
     pre-timing gate: the same small-T rule; a failing CONTROL is UNAVAILABLE, a failing candidate INVALID; the real
     timing stage still times M0c vs stock with a failing M0b control, and keeps its clock record when INVALID.
 14. the timing clock rule against an independent expected clock: steady VALID; one measured-size dip VALID, two
     INVALID; R-K's persistent 1965 MHz and a majority-low clock INVALID; no expected clock / no reads INVALID; R-S's
     subset (T8 only), a missing and a duplicate serving bucket INVALID; window edges; stage level: NVML init and
     mid-run read failures are INVALID with exit 3 (not CRASH), a clean stub run REPORTs, the summary re-checks counts.
 11 (rewritten, Kimi R5-N3): a failed build keeps its ORIGINAL child's complete output, with no second build.
"""
from __future__ import annotations

import collections
import importlib.util
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import types
import weakref
from pathlib import Path

import torch as realtorch

HERE = Path(__file__).resolve().parent
M0 = HERE.parent
REPO = M0.parents[1]
MODE = "r2" if "--r2" in sys.argv else "r3" if "--r3" in sys.argv else "current"
R2 = MODE == "r2"
BOX = {"r2": M0 / "reviewed_r2/box/m0_box.py", "r3": M0 / "reviewed_r3/box/m0_box.py"}.get(MODE, M0 / "box/m0_box.py")
FDC = (M0 / "reviewed_r3/box/full_depth_client.py") if MODE == "r3" else (M0 / "box/full_depth_client.py")
FD_SH = (M0 / "reviewed_r3/box/full_depth_8gpu.sh") if MODE == "r3" else (M0 / "box/full_depth_8gpu.sh")
RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append((name, bool(cond)))
    print(f"{'OK ' if cond else 'BAD'} {name} {detail}", flush=True)


def load_box():
    return load_box_path(BOX)


def load_box_path(path):
    for k in ("M0_BOX_LOCAL", "M0_BOX_FORCE_FAIL"):
        os.environ.pop(k, None)
    spec = importlib.util.spec_from_file_location(f"m0_box_fixture_{path.parent.parent.name}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class FakeTorch(types.ModuleType):
    """torch with inert CUDA: streams, graphs, sync and profiler do nothing; device= arguments are dropped."""

    def __getattr__(self, name):
        return getattr(realtorch, name)


class _Ctx:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def fake_torch():
    ft = FakeTorch("torch")
    ft.cuda = types.SimpleNamespace(Stream=lambda: types.SimpleNamespace(wait_stream=lambda s: None), stream=lambda s: _Ctx(),
                                    synchronize=lambda: None, empty_cache=lambda: None, current_stream=lambda: None,
                                    profiler=types.SimpleNamespace(start=lambda: None, stop=lambda: None),
                                    nvtx=types.SimpleNamespace(range_push=lambda s: None, range_pop=lambda: None),
                                    get_device_capability=lambda *a: (12, 0))
    ft.empty = lambda *a, **k: realtorch.empty(*a, **{kk: v for kk, v in k.items() if kk != "device"})
    return ft


# ---------------------------------------------------------------------------------------------- 1. exit codes, summary
def fixture_exit_codes():
    box = load_box()
    for verdict, want in (("FAIL", 1), ("INVALID", 3), ("PASS", 0), ("REPORT", 0)):
        box.STAGES["build"] = lambda args, out, v=verdict: {"stage": "build", "verdict": v}
        out = Path(tempfile.mkdtemp(prefix="m0fix_")) / "run"
        sys.argv = ["m0_box.py", "build", "--out", str(out)]
        rc = box.main()
        check(f"stage verdict {verdict} -> exit {want}", rc == want, f"(got {rc})")

    def crash(args, out):
        raise RuntimeError("boom")
    box.STAGES["build"] = crash
    sys.argv = ["m0_box.py", "build", "--out", str(Path(tempfile.mkdtemp(prefix="m0fix_")) / "run")]
    rc = box.main()
    check("stage CRASH -> nonzero exit", rc not in (0, None), f"(got {rc})")


def clock_csv(path: Path, kind: str):
    n = {"valid": 30, "insufficient": 5, "invalid": 30}[kind]
    lines = [f"2026/11/03 05:00:{i:02d}.000, {1755 if kind == 'invalid' and i % 2 else 1830} MHz, 2619 MHz, 0x0000000000000000, "
             f"60 %, 400.00 W" for i in range(n)]
    path.write_text("\n".join(lines) + "\n")


def fake_results(mutate=None) -> Path:
    root = Path(tempfile.mkdtemp(prefix="m0fix_results_"))
    (root / "batch_env.txt").write_text("local=0\nstages=1,2,3,4,5,6\n")
    stages = [("01_build", "build", "PASS"), ("02_numerics", "numerics", "PASS"), ("03_soak", "soak", "PASS"),
              ("04_timing", "timing", "REPORT"), ("04b_nsys", "nsys", "REPORT"), ("05_controls", "controls", "PASS"),
              ("06_startup", "startup", "PASS")]
    for d, name, v in stages:
        sd = root / d
        (sd / "run").mkdir(parents=True)
        js = {"stage": name, "verdict": v}
        if name == "soak":
            js["mandatory_soak_complete"] = True
        if name == "timing":
            js["clock_rule"] = {"verdict": "VALID", "expected_sm_mhz": 1980, "observed_modal_sm_mhz": 1980, "off_clock_reads": 0,
                                "reads": 600, "why": []}
            js["shapes"] = [{"T": t, "rounds": 1000, "clean_rounds": 1000, "clock": "VALID"} for t in (8, 32, 128, 256)]
        (sd / "run" / f"stage_{name}.json").write_text(json.dumps(js))
        (sd / "exitcode").write_text("0\n")
        clock_csv(sd / f"clk_{name}.csv", "valid")
        if name == "nsys":
            (sd / "m0qual.nsys-rep").write_bytes(b"x")
    if mutate:
        mutate(root)
    return root


def run_summary(box, root) -> tuple:
    """The summary through main(), as the launcher runs it: (exit code, QUALIFICATION word)."""
    import contextlib
    import io
    buf = io.StringIO()
    sys.argv = ["m0_box.py", "summary", "--results", str(root)]
    with contextlib.redirect_stdout(buf):
        rc = box.main()
    qual = next((ln.split()[-1] for ln in buf.getvalue().splitlines() if "QUALIFICATION" in ln), "?")
    return rc, qual


def fixture_summary():
    box = load_box()

    def set_json(stage_dir, name, **kv):
        def m(root):
            p = root / stage_dir / "run" / f"stage_{name}.json"
            d = json.loads(p.read_text())
            d.update(kv)
            p.write_text(json.dumps(d))
        return m

    r6 = MODE == "current"
    p4_fail = (0, "PASS") if r6 else (1, "FAIL")  # round 6: P4 logs are reported, not gated
    cases = [
        ("clean complete inventory", None, 0, "PASS"),
        ("numerics FAIL (exit 1)", lambda r: (set_json("02_numerics", "numerics", verdict="FAIL")(r),
                                              (r / "02_numerics/exitcode").write_text("1\n")), 1, "FAIL"),
        ("missing soak verdict", lambda r: (r / "03_soak/run/stage_soak.json").unlink(), 1, "FAIL"),
        ("skipped startup", lambda r: ((r / "06_startup.skipped").write_text("skipped"),), 1, "FAIL"),
        ("soak PASS without mandatory_soak_complete", set_json("03_soak", "soak", mandatory_soak_complete=False), 1, "FAIL"),
        ("timing with an INVALID P4 log" + (" (round 6: reported)" if r6 else ""),
         lambda r: clock_csv(r / "04_timing/clk_timing.csv", "invalid"), *p4_fail),
        ("controls clock log INSUFFICIENT" + (" (round 6: reported)" if r6 else ""),
         lambda r: clock_csv(r / "05_controls/clk_controls.csv", "insufficient"), *p4_fail),
        ("numerics clock log INVALID (the H200 rerun's power-cap dips)" + (" (round 6: reported)" if r6 else ""),
         lambda r: clock_csv(r / "02_numerics/clk_numerics.csv", "invalid"), *p4_fail),
        ("nsys without its report", lambda r: (r / "04b_nsys/m0qual.nsys-rep").unlink(), 1, "FAIL"),
        ("partial request (stages 1,2) clean", lambda r: (r / "batch_env.txt").write_text("local=0\nstages=1,2\n"), 0, "PARTIAL"),
    ]
    if r6:
        cases += [
            ("timing per-round clock rule INVALID", set_json("04_timing", "timing", clock_rule={"verdict": "INVALID", "why": ["T8"]}),
             1, "FAIL"),
            ("timing JSON without a clock rule", set_json("04_timing", "timing", clock_rule=None), 1, "FAIL"),
            ("timing shapes miss serving T256 (R-S B-R6-2, summary re-check)",
             set_json("04_timing", "timing", shapes=[{"T": t, "rounds": 1000, "clean_rounds": 1000, "clock": "VALID"} for t in (8, 32, 128)]),
             1, "FAIL"),
            ("timing shapes duplicate T8", set_json("04_timing", "timing", shapes=[{"T": t, "rounds": 1000, "clean_rounds": 1000,
                                                                                   "clock": "VALID"} for t in (8, 8, 32, 128, 256)]), 1, "FAIL"),
            ("timing T32 with too few clean rounds (499 of 1000)", set_json("04_timing", "timing", shapes=[
                {"T": t, "rounds": 1000, "clean_rounds": 499 if t == 32 else 1000, "clock": "VALID"} for t in (8, 32, 128, 256)]), 1, "FAIL"),
        ]
    for name, mutate, want_rc, want_q in cases:
        rc, qual = run_summary(box, fake_results(mutate))
        check(f"summary: {name} -> exit {want_rc}, QUALIFICATION {want_q}", rc == want_rc and qual == want_q, f"(got {rc}, {qual})")
    if r6:  # the round-5 switches restore the round-5 gates
        box.P4_GATES_CORRECTNESS_STAGES, box.TIMING_CLOCK_RULE = True, "p4"
        try:
            for name, mutate in (("numerics clock log INVALID", lambda r: clock_csv(r / "02_numerics/clk_numerics.csv", "invalid")),
                                 ("timing with an INVALID P4 log", lambda r: clock_csv(r / "04_timing/clk_timing.csv", "invalid"))):
                rc, qual = run_summary(box, fake_results(mutate))
                check(f"summary with the round-5 clock switches: {name} -> exit 1, QUALIFICATION FAIL", rc == 1 and qual == "FAIL",
                      f"(got {rc}, {qual})")
        finally:
            box.P4_GATES_CORRECTNESS_STAGES, box.TIMING_CLOCK_RULE = False, "rounds"
    r = subprocess.run(["bash", str(M0 / "box/run_m0_qual.sh"), "--inject-fail", "numerics"], capture_output=True, text=True,
                       timeout=60)
    check("launcher refuses --inject-fail without --local (exit 2, before any work)", r.returncode == 2 and "local-preflight" in r.stderr,
          f"(rc {r.returncode})")


# ---------------------------------------------------------------------------------------------- 2. nsys lifetimes
def fixture_nsys_lifetime():
    box = load_box()
    dead = []

    class Graph:
        def __init__(self, refs):
            self.refs = refs

        def replay(self):
            dead.extend(i for i, r in enumerate(self.refs) if r() is None)

    def capture(fn, sx, sids, stw, stream=None):
        return Graph([weakref.ref(sx), weakref.ref(sids), weakref.ref(stw)]), realtorch.zeros(2, 4)

    def serving_input(t, offset, seed, dist="normal"):
        return realtorch.randn(t, 4), realtorch.zeros(t, 8, dtype=realtorch.int32), realtorch.ones(t, 8)

    sys.modules["replica_core"] = types.SimpleNamespace(Timer=lambda **k: types.SimpleNamespace(flush=lambda: None))
    patches = dict(env_check=lambda: {}, publish_config=lambda **k: {}, layer_weights=lambda *a, **k: {"post_norm_w": None},
                   make_norm=lambda *a, **k: None, capture=capture, serving_input=serving_input,
                   build_arms=lambda w, norm, lo, res: {"stock": ("stock", None, None, None), "m0c": ("m0c", None, None, None)},
                   gate_captured=lambda *a, **k: {})
    for k, v in patches.items():
        setattr(box, k, v)
    saved = sys.modules.get("torch")
    sys.modules["torch"] = fake_torch()
    try:
        box.stage_nsys(types.SimpleNamespace(sizes=(8, 32, 128), nsys_reps=1, flush_mb=512), Path(tempfile.mkdtemp()))
    finally:
        sys.modules["torch"] = saved
    check("nsys: every graph's inputs (x, ids, weights) alive at its replay", not dead, f"(dead input indices: {sorted(set(dead))})")


# ---------------------------------------------------------------------------------------------- 3. soak NaN controls
def fixture_soak():
    box = load_box()
    k, synced = 3, 3

    def make(inject):
        state = {"n": 0}

        def capture(fn, sx, sids, stw, stream=None):
            gout = realtorch.empty_like(sx)

            class G:
                def replay(self):
                    state["n"] += 1
                    gout.copy_(sx)
                    if inject(state["n"], sx):
                        gout.fill_(float("nan"))
            return G(), gout
        return capture

    inputs = [(realtorch.zeros(2, 3), realtorch.zeros(2, 8, dtype=realtorch.int32), realtorch.ones(2, 8))] + \
             [(realtorch.full((2, 3), float(j + 1)), realtorch.full((2, 8), j, dtype=realtorch.int32), realtorch.ones(2, 8))
              for j in range(1, k)]
    args = types.SimpleNamespace(inputs=k, flush_mb=512, synced=synced, ring=2, replays=6)
    rc = types.SimpleNamespace(Timer=lambda **kw: types.SimpleNamespace(flush=lambda: None))
    box.soak_inputs = lambda t, lo, kk: inputs
    box.oracle = lambda mod, layer, fast, x, ids, tw: x.clone()
    box.tol = lambda mod, name: 1.2e-3
    saved = sys.modules.get("torch")
    sys.modules["torch"] = fake_torch()
    try:
        scenarios = (("clean run", lambda n, sx: False, True),
                     ("NaN in a later synced control (replay 5 = input 1, repeat 2)", lambda n, sx: n == 5, False),
                     ("NaN in a queued output (replay 12)", lambda n, sx: n == synced * k + 3, False))
        for name, inject, want in scenarios:
            box.capture = make(inject)
            call = [None, types.SimpleNamespace(local_start=96), None, 2, args, rc, {}, "default"]
            if "out" in box.soak_one.__code__.co_varnames[:box.soak_one.__code__.co_argcount]:
                call.append(Path(tempfile.mkdtemp(prefix="m0fix_soak_")))
            r = box.soak_one(*call)
            check(f"soak_one: {name} -> {'PASS' if want else 'FAIL'}", bool(r["pass"]) == want,
                  f"(pass={r['pass']}, fail={r['fail']}, synced_fail={len(r.get('synced_fail', []))})")
        # a nonzero no-local synced control
        inputs[0] = (realtorch.full((2, 3), 0.5), inputs[0][1], inputs[0][2])
        box.capture = make(lambda n, sx: False)
        call = [None, types.SimpleNamespace(local_start=96), None, 2, args, rc, {}, "default"]
        if "out" in box.soak_one.__code__.co_varnames[:box.soak_one.__code__.co_argcount]:
            call.append(Path(tempfile.mkdtemp(prefix="m0fix_soak_")))
        r = box.soak_one(*call)
        check("soak_one: nonzero output for the no-local input -> FAIL", not r["pass"], f"(pass={r['pass']})")
    finally:
        sys.modules["torch"] = saved


# ---------------------------------------------------------------------------------------------- 4. numerics gates
def case(**kw):
    c = {"variant": "m0c", "config": "default", "kind": "board", "lo": 96, "case": "T8", "T": 8, "class": "std", "nonfinite": 0,
         "oracle_finite": True, "vs_oracle": 4e-4, "row_vs_oracle": 1e-3, "oracle_bit_equal": 0.97, "stock": "marlin",
         "vs_marlin": 6e-4, "row_vs_marlin": 2e-3, "marlin_bit_equal": 0.96,
         "stock_aa": {"batch": 0.0, "row": 0.0, "bit": 1.0, "max_abs": 0.0, "finite": True},
         "stock_bounds": {"batch": 1.5e-3, "row": 7.5e-3, "bit": 0.9},
         "indep_bit_equal": 1.0}   # round 7: the box's independent reference equals the module oracle
    c.update(kw)
    return c


def fixture_numerics():
    box = load_box()
    mod = types.SimpleNamespace(_SELFTEST_TOL=1.2e-3, _ROW_TOL=5.2e-3, _EXPERT_TOL=2.8e-3)
    prep = [{"variant": "m0c", "config": "default", "kind": "board@96", "path_ok": True}]
    iso = dict(case="iso32", T=32, **{"class": "iso"}, expert_vs_oracle=1e-3, worst_expert=3, expert_vs_marlin=1e-3,
               stock_bounds={"batch": 1.5e-3, "row": 7.5e-3, "expert": 4e-3, "bit": 0.9},
               stock_aa={"batch": 0.0, "row": 0.0, "expert": 0.0, "bit": 1.0, "max_abs": 0.0, "finite": True})
    scenarios = [
        ("clean cases", [case(), case(**iso)], "PASS"),
        ("NaN vs-oracle metric", [case(vs_oracle=math.nan)], "FAIL"),
        ("NaN row metric", [case(row_vs_oracle=math.nan)], "FAIL"),
        ("x2^-20 case far from stock, close to the oracle (T3: oracle-gated, stock defect reported)",
         [case(), case(case="x2^-20_T32", **{"class": "tiny"}, vs_marlin=1.0, row_vs_marlin=1.0, marlin_bit_equal=0.0)], "PASS"),
        ("x2^-20 case far from the oracle (still oracle-gated)",
         [case(), case(case="x2^-20_T32", **{"class": "tiny"}, vs_oracle=5e-3, vs_marlin=1.0, row_vs_marlin=1.0, marlin_bit_equal=0.0)], "FAIL"),
        ("x2^-8 case far from stock (stock-gated, no exemption)",
         [case(), case(case="x2^-8_T32", vs_marlin=1.0, row_vs_marlin=1.0, marlin_bit_equal=0.0)], "FAIL"),
        ("one row vs stock above max(floor, 4 x A/A)", [case(row_vs_marlin=8e-3)], "FAIL"),
        ("isolated expert vs stock above its bound", [case(**{**iso, "expert_vs_marlin": 5e-3})], "FAIL"),
        ("bit-identical share below stock A/A - 0.10", [case(marlin_bit_equal=0.85)], "FAIL"),
        ("non-finite stock A/A arm", [case(stock_aa={"batch": math.nan, "row": 0.0, "bit": 1.0, "max_abs": 0.0, "finite": False})], "FAIL"),
        ("NaN vs-stock metric", [case(vs_marlin=math.nan)], "FAIL"),
        ("M0 control far from stock (report only)", [case(), case(variant="m0", vs_marlin=6e-3, row_vs_marlin=2e-2,
                                                                  marlin_bit_equal=0.3)], "PASS"),
        ("oracle-only layout (no stock comparator)", [case(kind="lut", stock="none: oracle-only")], "PASS"),
    ]
    for name, cases, want in scenarios:
        # the inventory itself is fixture 6's subject: here it is derived from the cases, so only the per-case gates act
        inv = [{"config": c["config"], "kind": c["kind"], "lo": c["lo"], "case": c["case"], "class": c["class"],
                "stock": c.get("stock") == "marlin"} for c in cases if c["variant"] == getattr(box, "CAND", "m0b")]
        for c in cases:
            if c["class"] == "tiny":
                c.setdefault("stock_gate", getattr(box, "STOCK_DEFECT", None))
        try:
            got, why = box.numerics_verdict({"prepares": prep, "cases": cases, "expected_inventory": inv,
                                             "inventory_scope": "fixture"}, mod)
        except Exception as exc:  # noqa: BLE001 - r2's verdict cannot read round-3 fields
            got, why = f"ERROR {type(exc).__name__}", [str(exc)]
        check(f"numerics_verdict: {name} -> {want}", got == want, f"(got {got}; {why[:1]})")


# ---------------------------------------------------------------------------------------------- 5. 8-GPU helper
def fixture_full_depth():
    spec = importlib.util.spec_from_file_location("fdc", M0 / "box/full_depth_client.py")
    fdc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fdc)
    tmp = Path(tempfile.mkdtemp(prefix="m0fix_fd_"))

    def fake_request_factory(fail_on=None, short=None, prompt=None):
        n = {"i": 0}

        def request(base, messages, timeout):
            n["i"] += 1
            if fail_on and n["i"] == fail_on:
                raise ConnectionError("injected")
            k = 219 if short and n["i"] == short else 220
            text = f"reply {len(messages)} {messages[0]['content'][:40]}"
            return {"text": text, "tokens": [{"t": "x", "lp": 0.0}] * k, "ttft_s": 0.1, "latency_s": 1.0,
                    "prompt_tokens": prompt if prompt is not None else len("".join(m["content"] for m in messages)) // 3,
                    "completion_tokens": k}
        return request

    def do_run(name, **kw):
        fdc.request = fake_request_factory(**kw)
        out = tmp / f"{name}.jsonl"
        args = types.SimpleNamespace(base="x", concurrency=4, timeout=1, history_from=None, out=str(out))
        return fdc.run(args), out

    rc, ref = do_run("ref")
    check("full_depth run: complete fake run -> exit 0", rc == 0, f"(rc {rc})")
    rc, _ = do_run("err", fail_on=3)
    check("full_depth run: a worker error -> exit 1", rc == 1, f"(rc {rc})")
    rc, _ = do_run("short", short=2)
    check("full_depth run: a 219-token reply -> exit 1", rc == 1, f"(rc {rc})")
    rc, _ = do_run("shortprompt", prompt=100)
    check("full_depth run: long-class prompts shorter than their class -> exit 1", rc == 1, f"(rc {rc})")
    rows = [json.loads(ln) for ln in ref.read_text().splitlines()]

    def variant(name, edit):
        p = tmp / f"{name}.jsonl"
        out = [edit(dict(r)) for r in rows]
        p.write_text("".join(json.dumps(r) + "\n" for r in out if r is not None))
        return p

    import contextlib
    import io
    for name, edit, want in (("identical", lambda r: r, 0),
                             ("one missing request", lambda r: None if (r["cls"], r["conv"], r["turn"]) == ("short", 0, 1) else r, 1),
                             ("one text mismatch", lambda r: {**r, "text": r["text"] + "!"} if r["conv"] == 1 and r["turn"] == 0 else r, 1),
                             ("TTFT 3x the reference", lambda r: {**r, "ttft_s": 0.3}, 1),
                             ("one 219-token reply", lambda r: {**r, "completion_tokens": 219} if r["conv"] == 2 else r, 1)):
        p = variant(name, edit)
        with contextlib.redirect_stdout(io.StringIO()):
            rc = fdc.compare(types.SimpleNamespace(reference=str(ref), runs=[str(p)], rungs="4"))  # the fake run has c = 4 only
        check(f"full_depth compare: {name} -> exit {want}", rc == want, f"(rc {rc})")
    good = "".join(f"[fast-moe m0b] experts@{o}: fast path, prmt=1\n" for o in range(0, 256, 32) for _ in range(60))
    for name, text, expect, want in (("all 8 ranks x 60 layers fast", good, "fast", 0),
                                     ("one rank with 59 layers", good.replace("experts@64: fast path", "experts@64: fast pat", 1), "fast", 1),
                                     ("a stock fallback line", good + "[fast-moe m0b] experts@96: stock Marlin (x)\n", "fast", 1),
                                     ("a Traceback", good + "Traceback (most recent call last):\n", "fast", 1),
                                     ("stock arm with no fast-MoE line", "server up\n", "none", 0),
                                     ("stock arm that logged fast-MoE", good, "none", 1)):
        p = tmp / "server.log"
        p.write_text(text)
        with contextlib.redirect_stdout(io.StringIO()):
            rc = fdc.layers(types.SimpleNamespace(log=str(p), expect=expect, layers=60))
        check(f"full_depth layers: {name} -> exit {want}", rc == want, f"(rc {rc})")


# ---------------------------------------------------------------------------------------------- 6. numerics inventory
def good_case(cur, r) -> dict:
    """A clean synthetic M0b observation for one planned inventory entry."""
    c = case(config=r["config"], kind=r["kind"], lo=r["lo"], case=r["case"], T=8, **{"class": r["class"]})
    if r["class"] == "zeros":
        c["zeros"] = True
    if r["class"] == "iso":
        c.update(expert_vs_oracle=1e-3, worst_expert=3, expert_vs_marlin=1e-3,
                 stock_bounds={"batch": 1.5e-3, "row": 7.5e-3, "expert": 4e-3, "bit": 0.9},
                 stock_aa={"batch": 0.0, "row": 0.0, "expert": 0.0, "bit": 1.0, "max_abs": 0.0, "finite": True})
    if not r["stock"]:
        for k in ("vs_marlin", "row_vs_marlin", "marlin_bit_equal", "stock_aa", "stock_bounds", "expert_vs_marlin"):
            c.pop(k, None)
        c["stock"] = "none: oracle-only scale layout"
    if r["class"] == "tiny":
        c.update(vs_marlin=1.0, row_vs_marlin=1.0, marlin_bit_equal=0.0, stock_gate=getattr(cur, "STOCK_DEFECT", "stock defect"))
    return c


def fixture_inventory():
    box, cur = load_box(), load_box_path(M0 / "box/m0_box.py")
    mod = types.SimpleNamespace(_SELFTEST_TOL=1.2e-3, _ROW_TOL=5.2e-3, _EXPERT_TOL=2.8e-3)
    full, quick = cur.expected_inventory(False), cur.expected_inventory(True)
    preps = [{"variant": getattr(cur, "CAND", "m0b"), "config": "default", "kind": "board@0", "path_ok": True}]
    good = [good_case(cur, r) for r in full]
    m0_only = [case(variant="m0")]
    first_board = next(i for i, r in enumerate(full) if r["kind"] == "board")
    tiny = next(i for i, r in enumerate(full) if r["class"] == "tiny")
    no_stock = [dict(c) for c in good]
    no_stock[first_board]["stock"] = "none: lost"
    unlabeled = [dict(c) for c in good]
    unlabeled[tiny].pop("stock_gate", None)
    scenarios = [
        ("complete planned inventory (453 cases)", {"expected_inventory": full, "inventory_scope": "full", "cases": good}, "PASS"),
        ("empty M0b case list after a successful prepare", {"expected_inventory": full, "inventory_scope": "full", "cases": []}, "FAIL"),
        ("only M0 control cases", {"expected_inventory": full, "inventory_scope": "full", "cases": m0_only}, "FAIL"),
        ("one planned case missing", {"expected_inventory": full, "inventory_scope": "full", "cases": good[:-1]}, "FAIL"),
        ("one case duplicated", {"expected_inventory": full, "inventory_scope": "full", "cases": good + [good[0]]}, "FAIL"),
        ("a board case without its stock comparator", {"expected_inventory": full, "inventory_scope": "full", "cases": no_stock}, "FAIL"),
        ("the tiny case without its stock-defect label", {"expected_inventory": full, "inventory_scope": "full", "cases": unlabeled}, "FAIL"),
        ("no expected inventory recorded", {"cases": good}, "FAIL"),
        ("a shrunk 'full' plan (count != 453)", {"expected_inventory": full[:-1], "inventory_scope": "full", "cases": good[:-1]}, "FAIL"),
        ("quick (local) inventory, complete", {"expected_inventory": quick, "inventory_scope": "quick (local plumbing)",
                                               "cases": [good_case(cur, r) for r in quick]}, "PASS"),
    ]
    for name, res, want in scenarios:
        res["prepares"] = preps
        try:
            got, why = box.numerics_verdict(res, mod)
        except Exception as exc:  # noqa: BLE001
            got, why = f"ERROR {type(exc).__name__}", [str(exc)]
        check(f"inventory: {name} -> {want}", got == want, f"(got {got}; {why[:1]})")


# ---------------------------------------------------------------------------------------------- 7. mixed synced witness
def fixture_mixed_witness():
    box = load_box()
    out = Path(tempfile.mkdtemp(prefix="m0fix_mixed_"))
    counts = collections.Counter()

    def capture(fn, sx, sids, stw, stream=None):
        gout = realtorch.empty_like(sx)
        key = id(gout)

        class G:
            def replay(self):
                counts[key] += 1
                gout.copy_(sx)
                if counts[key] == 2 and G.first:  # the 2nd synchronized observation of the first graph slot
                    gout.fill_(float("nan"))
        G.first = not counts
        counts[key] = 0
        return G(), gout

    def mk(t, lo, seed, zero=False):
        x = realtorch.zeros(t, 4) if zero else realtorch.full((t, 4), 1.0 + (seed % 7))
        return x, realtorch.zeros(t, 8, dtype=realtorch.int32), realtorch.ones(t, 8)

    box.capture = capture
    box.no_local_input = lambda t, lo, seed: mk(t, lo, seed, zero=True)
    box.serving_input = lambda t, lo, seed, dist="normal": mk(t, lo, seed)
    mod = types.SimpleNamespace(_run=lambda fast, x, ids, tw: x.clone())
    fasts = [types.SimpleNamespace(local_start=96), types.SimpleNamespace(local_start=160)]
    args = types.SimpleNamespace(flush_mb=512, replays=30, ring=8)
    rc = types.SimpleNamespace(Timer=lambda **kw: types.SimpleNamespace(flush=lambda: None))
    saved = sys.modules.get("torch")
    sys.modules["torch"] = fake_torch()
    try:
        r = box.soak_mixed(mod, fasts, args, rc, out)
    finally:
        sys.modules["torch"] = saved
    files = sorted(out.glob("witness_*.pt"))
    nan_kept = False
    for f in files:
        w = realtorch.load(f, weights_only=False)
        nan_kept |= any(isinstance(v, realtorch.Tensor) and v.is_floating_point() and bool(realtorch.isnan(v).any()) for v in w.values())
    check("mixed soak: a failure only in a synced control FAILs", not r["pass"] and r["fail"] == 0 and len(r["synced_fail"]) == 1,
          f"(pass={r['pass']}, queued fail={r['fail']}, synced_fail={r['synced_fail']})")
    check("mixed soak: that synced-only failure keeps a raw witness holding the failing observation", bool(files) and nan_kept,
          f"(witness files {[f.name for f in files]}, NaN kept {nan_kept})")


# ---------------------------------------------------------------------------------------------- 8, 9. 8-GPU comparator
def load_fdc(path):
    spec = importlib.util.spec_from_file_location(f"fdc_{path.parent.parent.name}", path)
    fdc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fdc)
    return fdc


def full_rows(ttft=lambda key: 0.1, tokens=220):
    """A complete synthetic inventory for c = 1, 4, 16, 32 (the current client's required keys)."""
    cur = load_fdc(M0 / "box/full_depth_client.py")
    rows = []
    for (c, cls, i, turn) in sorted(cur.required_keys(cur.RUNGS)):
        rows.append({"concurrency": c, "cls": cls, "conv": i, "turn": turn, "text": f"{cls} {i} {turn}",
                     "tokens": [{"t": "x", "lp": 0.0}] * tokens, "ttft_s": ttft((c, cls, i, turn)), "latency_s": 1.0,
                     "prompt_tokens": 40_000, "completion_tokens": 220, "wall_s": 10.0})
    return rows


def run_compare(fdc, ref_rows, run_rows, rungs=None) -> int:
    import contextlib
    import io
    tmp = Path(tempfile.mkdtemp(prefix="m0fix_cmp_"))
    (tmp / "ref.jsonl").write_text("".join(json.dumps(r) + "\n" for r in ref_rows))
    (tmp / "run.jsonl").write_text("".join(json.dumps(r) + "\n" for r in run_rows))
    args = types.SimpleNamespace(reference=str(tmp / "ref.jsonl"), runs=[str(tmp / "run.jsonl")], rungs=rungs)
    with contextlib.redirect_stdout(io.StringIO()):
        return fdc.compare(args)


def fixture_compare_inventory():
    fdc = load_fdc(FDC)
    good = full_rows()
    one = [r for r in good if (r["concurrency"], r["cls"], r["conv"], r["turn"]) == (1, "short", 0, 0)]
    no_logprobs = [{**r, "tokens": []} for r in good]
    for name, ref, run, want in (("complete, identical", good, good, 0), ("empty evidence on both sides", [], [], 1),
                                 ("the same one-request subset on both sides", one, one, 1),
                                 ("220 usage tokens but no logprob arrays", good, no_logprobs, 1)):
        rc = run_compare(fdc, ref, run)
        check(f"compare: {name} -> exit {want}", rc == want, f"(rc {rc})")


def fixture_ttft_groups():
    fdc = load_fdc(FDC)
    good = full_rows()
    longx100 = full_rows(ttft=lambda k: 10.0 if k[1] != "short" else 0.1)
    longx3 = full_rows(ttft=lambda k: 0.3 if k[1] != "short" else 0.1)
    firstx3 = full_rows(ttft=lambda k: 0.3 if k[3] == 0 else 0.1)
    for name, run, want in (("only long-context TTFT 100x slower (R-K regression)", longx100, 1),
                            ("only long-context TTFT 3x slower", longx3, 1), ("only first-turn TTFT 3x slower", firstx3, 1),
                            ("TTFT identical", good, 0)):
        rc = run_compare(fdc, good, run)
        check(f"compare TTFT p90 gate: {name} -> exit {want}", rc == want, f"(rc {rc})")


# ---------------------------------------------------------------------------------------------- 11. full build diagnostics
def fixture_full_build_log():
    """Round 5 (T3 item 3), round 6 (Kimi R5-N3): a failed extra build keeps the build child's COMPLETE output -- the
    ORIGINAL child's, recorded while the module's own _child_build ran it; no second build is started."""
    box = load_box()
    out = Path(tempfile.mkdtemp(prefix="m0fix_buildlog_"))
    child = ("import sys\nprint('E' * 5000)\nsys.stderr.write('cuda.cu(1194): error: identifier \"sc1\" is undefined\\n')\n"
             "sys.stderr.write('1 error detected in the compilation of cuda.cu\\n')\nsys.exit(1)\n")
    src = ("import subprocess, sys\n"
           "_BUILD_TIMEOUT_S = 60\n"
           "def _child_build(defines, timeout_s):  # the module's shape: own session, output piped, 3-line tail raised\n"
           "    child = subprocess.Popen([sys.executable, '-c', _CHILD_SRC, __file__, *defines], stdout=subprocess.PIPE,\n"
           "                             stderr=subprocess.STDOUT, start_new_session=True)\n"
           "    out, _ = child.communicate(timeout=timeout_s)\n"
           "    if child.returncode != 0:\n"
           "        tail = out.decode(errors='replace').strip().splitlines()[-3:]\n"
           "        raise RuntimeError('extension build failed (rc %d): %s' % (child.returncode, ' | '.join(tail)))\n"
           "    return 'name', 'path'\n")
    mod = types.ModuleType("fake_msfm_build")
    mod.__file__ = str(out / "fake_msfm_build.py")
    mod._CHILD_SRC = child
    exec(compile(src, mod.__file__, "exec"), mod.__dict__)
    recorder = box.ChildOutputs() if hasattr(box, "ChildOutputs") else None
    if recorder is not None:
        mod.subprocess = recorder
    rec = box.timed_child_build(mod, ("-DOKC_X=1",), out, "m0b_9")
    log = out / str(rec.get("full_log"))
    text = log.read_text() if rec.get("full_log") and log.exists() else ""
    check("build stage: a failed build keeps its original child's complete output (error line + all 5,000 stdout chars), "
          "one build child only", not rec["ok"] and 'identifier "sc1" is undefined' in text and "E" * 5000 in text
          and recorder is not None and recorder.children == 1,
          f"(full_log {rec.get('full_log')}, children {getattr(recorder, 'children', None)})")


# ---------------------------------------------------------------------------------------------- 12. round-7 numerics rule
H200_M0B_VALUES = dict(  # m0b default late@96 x2^-8_T32, h200/results/m0qual_20261103T065326Z/02_numerics/run/stage_numerics.json
    kind="late", case="x2^-8_T32", T=32, vs_oracle=6.758e-4, row_vs_oracle=1.307e-3, oracle_bit_equal=0.9808,
    vs_marlin=8.864e-4, row_vs_marlin=1.881e-3, marlin_bit_equal=0.8846, oracle_vs_marlin=8.76e-4)


def verdict_of(box, cases):
    mod = types.SimpleNamespace(_SELFTEST_TOL=1.2e-3, _ROW_TOL=5.2e-3, _EXPERT_TOL=2.8e-3)
    cand = getattr(box, "CAND", "m0b")
    inv = [{"config": c["config"], "kind": c["kind"], "lo": c["lo"], "case": c["case"], "class": c["class"],
            "stock": c.get("stock") == "marlin"} for c in cases if c["variant"] == cand]
    prep = [{"variant": cand, "config": "default", "kind": "late@96", "path_ok": True}]
    try:
        return box.numerics_verdict({"prepares": prep, "cases": cases, "expected_inventory": inv, "inventory_scope": "fixture"}, mod)
    except Exception as exc:  # noqa: BLE001
        return f"ERROR {type(exc).__name__}", [str(exc)]


def module_oracle_functions(module_path: Path, corrupt_down_rows: int = 0):
    """The oracle functions of a generated module (AST-extracted: no CUDA, no sglang import), optionally with R-S's shared
    decoder-scale corruption: the first `corrupt_down_rows` rows of every down-projection dequant scaled by 10/9."""
    import ast

    tree = ast.parse(module_path.read_text())
    names = {"_dequant", "_bf16", "_stock_first", "_oracle_gemm", "_oracle_expert", "_reference"}
    env = dict(torch=realtorch, Optional=__import__("typing").Optional, _E2M1=(0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5,
               -1.0, -1.5, -2.0, -3.0, -4.0, -6.0), _ORACLE_DTYPE=realtorch.float64, _STOCK_DOUBLE_ROUNDING=True,
               _HIDDEN=4096, _INTER=4096, _LOCAL_EXPERTS=32, _POST_NORM_EPS=1e-8)
    body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    exec(compile(ast.Module(body=body, type_ignores=[]), str(module_path), "exec"), env)
    if corrupt_down_rows:
        good = env["_dequant"]

        def corrupt(codes, sf, gs):
            w = good(codes, sf, gs)
            if tuple(codes.shape) == (4096, 2048):
                w[:corrupt_down_rows] *= 10.0 / 9.0
            return w
        env["_dequant"] = corrupt
    return types.SimpleNamespace(**env)


def sol_layer(small_scale=2.0 ** -9):
    """R-S's construction (REVIEW_RS_sol_r6.md appendix): SiLU product 9/256 on one feature; down block scales `small_scale`
    (R-S: 2^-9, so the 820 channels' accumulators are 1.125 x 2^-14, on stock's subnormal grid) on 820 channels and 16
    elsewhere; global scales and norm gains one; T32 all routed to local expert 0."""
    t = realtorch
    gc = t.zeros((32, 8192, 2048), dtype=t.uint8)
    gc[0, 0, 0] = gc[0, 4096, 0] = 2
    gs = t.ones((32, 8192, 256), dtype=t.float8_e4m3fn)
    dc = t.zeros((32, 4096, 2048), dtype=t.uint8)
    dc[0, :, 0] = 2
    ds = t.full((32, 4096, 256), 16.0, dtype=t.float32)
    ds[0, :820] = small_scale
    layer = types.SimpleNamespace(gate_up_proj=gc, gate_up_proj_weight_scale=gs, down_proj=dc,
                                  down_proj_weight_scale=ds.to(t.float8_e4m3fn),
                                  gate_up_proj_weight_scale_2=t.ones((32, 2), dtype=t.float32),
                                  down_proj_weight_scale_2=t.ones(32, dtype=t.float32))
    x = t.zeros((32, 4096), dtype=t.bfloat16)
    x[:, 0] = 0.25
    ids = t.tensor([[96, 128, 129, 130, 131, 132, 133, 134]], dtype=t.int32).repeat(32, 1)
    tw = t.zeros((32, 8), dtype=t.float32)
    tw[:, 0] = 1.0
    return layer, x, ids, tw


def mutation_case(box, semantics: str, small_scale: float):
    """R-S's shared decoder-scale mutation measured end to end on CPU: the candidate kernel K shares the module oracle's
    corrupted decoder (K == the wrong oracle of `semantics`: the M0b module's exact rounding or the M0c module's stock-scale
    rounding); "stock" is the CORRECT stock-scale model; the independent reference is the box's ref_* model of the same
    semantics. Returns (case dict, wrong vs correct oracle bit share)."""
    layer, x, ids, tw = sol_layer(small_scale)
    src = "out_m0c" if semantics == "stock-scale" else "out_m0b"
    path = M0 / src / "overlay/python/sglang/srt/layers/moe/muse_spark_fast_moe.py"
    wrong, right = module_oracle_functions(path, corrupt_down_rows=820), module_oracle_functions(path)
    ones = realtorch.ones(32, dtype=realtorch.float32)
    eff = realtorch.ones(4096, dtype=realtorch.float64)
    o_wrong = wrong._reference(layer, x, ids, tw, ones, ones, eff, 96)
    o_right = right._reference(layer, x, ids, tw, ones, ones, eff, 96)
    k_out = o_wrong.clone()
    ref = box.ref_models(layer, realtorch.ones(4096, dtype=realtorch.bfloat16), x, ids, tw, 96, realtorch.float64)
    stock = ref["stock_scale"]
    own = ref["stock_scale" if semantics == "stock-scale" else "exact"]
    c = case(kind="late", case="x2^-8_T32", T=32, vs_oracle=box.rel(k_out, o_wrong), row_vs_oracle=float(box.row_rel(k_out, o_wrong).max()),
             oracle_bit_equal=box.bit_equal(k_out, o_wrong), vs_marlin=box.rel(k_out, stock),
             row_vs_marlin=float(box.row_rel(k_out, stock).max()), marlin_bit_equal=box.bit_equal(k_out, stock),
             indep_bit_equal=box.bit_equal(own, o_wrong))
    return c, box.bit_equal(o_wrong, o_right)


def fixture_r7_rule():
    box = load_box()
    # (a) R-S's construction exactly (M0b semantics: the corruption survives the full-scale rounding)
    c, vis = mutation_case(box, "exact", 2.0 ** -9)
    got, why = verdict_of(box, [c])
    check("round 7 permanent must-FAIL: R-S's shared decoder-scale mutation exactly as R-S built it (M0b module oracle functions, "
          "corrupted _dequant, kernel == wrong oracle) -> FAIL on the independent reference AND the round-5 bit floor",
          got == "FAIL" and any("independent reference" in w for w in why) and any("bit-identical vs stock" in w for w in why)
          and c["vs_oracle"] == 0.0 and c["indep_bit_equal"] < 1.0 and vis < 1.0,
          f"(got {got}; indep {c['indep_bit_equal']:.4f}, vs stock bit {c['marlin_bit_equal']:.4f}, wrong vs right oracle {vis:.4f})")
    got, why = verdict_of(box, [dict(c, indep_bit_equal=1.0)])
    check("... and with a reference that shared the bug, the round-5 bit floor alone -> FAIL", got == "FAIL", f"(got {got}; {why[:1]})")
    # (b) the same corruption under M0c's stock-scale semantics, with the 820 channels' accumulators in stock's normal range
    c, vis = mutation_case(box, "stock-scale", 2.0 ** -2)
    got, why = verdict_of(box, [c])
    check("round 7 permanent must-FAIL: the same mutation under M0c's stock-scale semantics, accumulators at 1.125 x 2^-7 "
          "(visible after rounding) -> FAIL on the independent reference AND the round-5 bit floor",
          got == "FAIL" and any("independent reference" in w for w in why) and any("bit-identical vs stock" in w for w in why)
          and c["indep_bit_equal"] < 1.0 and vis < 1.0,
          f"(got {got}; indep {c['indep_bit_equal']:.4f}, vs stock bit {c['marlin_bit_equal']:.4f}, wrong vs right oracle {vis:.4f})")
    # (c) R-S's exact construction under M0c semantics: stock's rounding maps 1.125 and 1.25 x 2^-14 to the same value, so
    #     the corrupted M0c oracle equals the correct one bit for bit: the error has no output effect there (documented)
    c, vis = mutation_case(box, "stock-scale", 2.0 ** -9)
    check("documented: R-S's exact construction under M0c semantics is output-invisible (wrong == right M0c oracle bit for "
          "bit), so the candidate's output there IS the correct one", vis == 1.0 and c["marlin_bit_equal"] == 1.0,
          f"(wrong vs right oracle {vis:.4f}, vs stock {c['marlin_bit_equal']:.4f})")
    scenarios = [
        ("R-K's no-subnormal case (exact == stock-scale model, zero subnormal share, 0.89 vs stock) -> FAIL",
         [case(marlin_bit_equal=0.89, vs_marlin=6e-4, exact_marlin_bit_equal=0.98, stock_scale_marlin_bit_equal=0.98,
               stock_subnormal_share={"gemm1": 0.0, "gemm2": 0.0})], "FAIL"),
        ("the H200 M0b values as a candidate (0.8846 vs stock) -> FAIL (round-5 floor, exactly)", [case(**H200_M0B_VALUES)], "FAIL"),
        ("a candidate at the H200 case reproducing stock's rounding (0.975 vs stock) -> PASS",
         [case(**{**H200_M0B_VALUES, "marlin_bit_equal": 0.975, "vs_marlin": 4.9e-4})], "PASS"),
        ("independent reference differs from the module oracle (0.9999) -> FAIL", [case(indep_bit_equal=0.9999)], "FAIL"),
        ("independent-reference identity missing -> FAIL", [without(case(), "indep_bit_equal")], "FAIL"),
        ("independent-reference identity NaN -> FAIL", [case(indep_bit_equal=math.nan)], "FAIL"),
        ("bit share above 1 (1.1) -> FAIL", [case(marlin_bit_equal=1.1)], "FAIL"),
        ("bit share negative -> FAIL", [case(marlin_bit_equal=-1.0)], "FAIL"),
        ("M0b control at the H200 case (report only) next to a clean candidate -> PASS",
         [case(), case(variant="m0b", **H200_M0B_VALUES)], "PASS"),
        ("round-6 relaxation fields cannot rescue a low share (exact 0.8735, stock-scale 0.9932, share 0.8846) -> FAIL",
         [case(**{**H200_M0B_VALUES, "oracle_marlin_bit_equal": 0.8735, "stock_model_marlin_bit_equal": 0.9932,
                  "oracle_reimpl_bit_equal": 1.0})], "FAIL"),
    ]
    for name, cases, want in scenarios:
        got, why = verdict_of(box, cases)
        check(f"round-7 rule: {name}", got == want, f"(got {got}; {why[:1]})")
    r6 = load_box_path(M0 / "reviewed_r6/box/m0_box.py")
    r6_case = case(**{**H200_M0B_VALUES, "variant": "m0b", "marlin_bit_equal": 0.89, "oracle_marlin_bit_equal": 0.98,
                      "stock_model_marlin_bit_equal": 0.98, "oracle_reimpl_bit_equal": 1.0})
    got, _ = verdict_of(r6, [r6_case])
    check("control: reviewed_r6's driver PASSES R-K's no-subnormal case (the defect round 7 removes)", got == "PASS", f"(got {got})")


def without(c: dict, *keys) -> dict:
    for k in keys:
        c.pop(k, None)
    return c


# ---------------------------------------------------------------------------------------------- 13. independent reference
def fixture_independent_reference():
    box = load_box()
    m0c = module_oracle_functions(M0 / "out_m0c/overlay/python/sglang/srt/layers/moe/muse_spark_fast_moe.py")
    m0b = module_oracle_functions(M0 / "out_m0b/overlay/python/sglang/srt/layers/moe/muse_spark_fast_moe.py")
    t = realtorch
    g = t.Generator().manual_seed(7)
    e = t.empty(1 << 20, dtype=t.float64).uniform_(-40, 20, generator=g)
    v = 2.0 ** e * t.where(t.rand(1 << 20, generator=g) < 0.5, -1.0, 1.0).double()
    edge = t.tensor([2.0 ** -7, -2.0 ** -7, 2.0 ** -15, -2.0 ** -15, 3 * 2.0 ** -15, -3 * 2.0 ** -15, 0.0, -0.0, 127.5 * 2.0 ** -14,
                     -126.5 * 2.0 ** -14, 1.0 + 2.0 ** -8, 1.0 + 3 * 2.0 ** -8, 2.0 ** -126, 2.0 ** -133], dtype=t.float64)
    v = t.cat([v, edge, (v * 2.0 ** -14).round() * 2.0 ** -14 + 2.0 ** -15])          # + ties on the 2^-14 grid
    bf = v.to(t.float32).to(t.bfloat16).to(t.float64)
    check("ref_bf16 == torch's FP64 -> FP32 -> BF16 (bit for bit, signed zeros and ties incl.)",
          bool((box.ref_bf16(v).view(t.int64) == bf.view(t.int64)).all()), f"({int((box.ref_bf16(v).view(t.int64) != bf.view(t.int64)).sum())} differ)")
    a, b = box.ref_stock_first(v), m0c._stock_first(v)
    check("ref_stock_first (own floor-based round-half-even) == the M0c module's _stock_first (bit for bit, signs of zero incl.)",
          bool((a.view(t.int64) == b.view(t.int64)).all()), f"({int((a.view(t.int64) != b.view(t.int64)).sum())} differ)")
    codes = t.randint(0, 256, (64, 2048), dtype=t.uint8, generator=g)
    sfb = t.randint(0, 0x7F, (64, 256), dtype=t.uint8, generator=g)            # every finite positive E4M3 byte incl. subnormals
    sfb[:, :4] = t.tensor([0x01, 0x07, 0x08, 0x7E], dtype=t.uint8)
    sf = sfb.view(t.float8_e4m3fn)
    a, b = box.ref_dequant(codes, sf, t.float64), m0c._dequant(codes, sf, t.ones((), dtype=t.float64))
    check("ref_dequant (own E2M1 table, nibble order, E4M3 decode) == the module's _dequant", bool(t.equal(a, b)))
    # a random correct layer: ref_reference == both module oracles bit for bit (one local expert, T = 8, real dimensions)
    gc = t.zeros((32, 8192, 2048), dtype=t.uint8)
    gc[3] = t.randint(0, 256, (8192, 2048), dtype=t.uint8, generator=g)
    gsf = t.full((32, 8192, 256), 0x38, dtype=t.uint8)
    gsf[3] = t.randint(0x30, 0x50, (8192, 256), dtype=t.uint8, generator=g)
    dc = t.zeros((32, 4096, 2048), dtype=t.uint8)
    dc[3] = t.randint(0, 256, (4096, 2048), dtype=t.uint8, generator=g)
    dsf = t.full((32, 4096, 256), 0x38, dtype=t.uint8)
    dsf[3] = t.randint(0x18, 0x40, (4096, 256), dtype=t.uint8, generator=g)    # small scales: many down outputs below 2^-7
    s13 = t.rand((32, 2), generator=g) * 3e-4 + 1e-4
    s13[3] = 4e-5                                                              # the active expert: tiny SiLU products
    s2 = t.rand(32, generator=g) * 0.01 + 0.001
    layer = types.SimpleNamespace(gate_up_proj=gc, gate_up_proj_weight_scale=gsf.view(t.float8_e4m3fn), down_proj=dc,
                                  down_proj_weight_scale=dsf.view(t.float8_e4m3fn), gate_up_proj_weight_scale_2=s13,
                                  down_proj_weight_scale_2=s2)
    x = t.randn((8, 4096), generator=g).to(t.bfloat16)
    ids = t.tensor([[99, 0, 1, 2, 3, 4, 5, 6]], dtype=t.int32).repeat(8, 1)
    tw = t.rand((8, 8), generator=g)
    eff_bf16 = (1.0 + 0.1 * t.randn(4096, generator=g)).to(t.bfloat16)
    gs13, gs2 = s13[:, 0].to(t.bfloat16).float(), s2.to(t.bfloat16).float()
    eff = eff_bf16.float()
    ref = box.ref_models(layer, eff_bf16, x, ids, tw, 96, t.float64)
    oc = m0c._reference(layer, x, ids, tw, gs13, gs2, eff, 96)
    ob = m0b._reference(layer, x, ids, tw, gs13, gs2, eff, 96)
    check("ref_reference (stock-scale) == the M0c module oracle, ref_reference (exact) == the M0b module oracle, bit for bit "
          f"(down-GEMM outputs below 2^-7: {100 * ref['sub_share']['gemm2']:.1f} %)",
          box.bit_equal(ref["stock_scale"], oc) == 1.0 and box.bit_equal(ref["exact"], ob) == 1.0 and 0.05 < ref["sub_share"]["gemm2"] < 0.95
          and box.bit_equal(oc, ob) < 1.0, f"(M0c {box.bit_equal(ref['stock_scale'], oc)}, M0b {box.bit_equal(ref['exact'], ob)}, "
                                           f"M0c vs M0b oracle {box.bit_equal(oc, ob):.4f})")


# ---------------------------------------------------------------------------------------------- 14. timing clock rule
def clock_blocks(rounds=1000, dip=None, cap_all=False, off_t=None, dt=0.005, sizes=(8, 32, 128, 256), clock=1980):
    """Synthetic per-round NVML reads: rounds of dt seconds, reads at their start and end."""
    out, t = [], 0.0
    for T in sizes:
        reads = []
        for _ in range(rounds):
            t0, t1 = t, t + dt * 0.8

            def rd(tt, T=T):
                if cap_all or (dip and dip[0] <= tt <= dip[1]):
                    return 1935, 0x4
                return (1965, 0) if T == off_t else (clock, 0)
            reads.append((t0, *rd(t0), t1, *rd(t1)))
            t += dt
        out.append({"T": T, "rounds": rounds, "reads": reads})
    return out


def fixture_clock_rule():
    box = load_box()
    rule = box.clock_rule(clock_blocks(), local=False, expected=1980)
    check("clock rule: steady at the expected 1980 MHz, no slowdown bit -> VALID, every round clean",
          rule["verdict"] == "VALID" and all(p["clean"] == 1000 for p in rule["per_T"].values()), str(rule["why"]))
    rule = box.clock_rule(clock_blocks(dip=(6.0, 6.4), dt=0.0035), local=False, expected=1980)
    want = 1000 - round((0.4 + 2 * box.CLOCK_WINDOW_S) / 0.0035)
    check("clock rule: one measured-size dip (0.4 s power cap) in a 3.5 s bucket -> VALID",
          rule["verdict"] == "VALID" and abs(rule["per_T"][32]["clean"] - want) <= 3, f"(T32 clean {rule['per_T'][32]['clean']} ~ {want})")
    two = clock_blocks(dt=0.0035)
    two[1]["reads"] = [(t0, *((1935, 0x4) if 4.0 <= t0 <= 4.4 or 5.5 <= t0 <= 5.9 else (1980, 0)), t1,
                        *((1935, 0x4) if 4.0 <= t1 <= 4.4 or 5.5 <= t1 <= 5.9 else (1980, 0))) for t0, _, _, t1, _, _ in two[1]["reads"]]
    rule = box.clock_rule(two, local=False, expected=1980)
    check("clock rule: two 0.4 s dips in one serving bucket -> INVALID", rule["verdict"] == "INVALID", str(rule["why"][:1]))
    rule = box.clock_rule(clock_blocks(rounds=20, clock=1965), local=False, expected=1980)
    check("must-FAIL (R-K B-R6-2): every read at 1965 MHz, no slowdown bit, expected 1980 -> INVALID (was VALID in round 6)",
          rule["verdict"] == "INVALID" and rule["observed_modal_sm_mhz"] == 1965, str(rule["why"][:1]))
    rule = box.clock_rule(clock_blocks(off_t=8) + [], local=False, expected=1980)
    check("clock rule: one bucket at an off clock (1965 MHz, no bit) -> INVALID", rule["verdict"] == "INVALID", str(rule["why"][:1]))
    majority_low = clock_blocks(rounds=200, clock=1965)
    majority_low[3]["reads"] = [(t0, 1980, rs0, t1, 1980, rs1) for t0, _, rs0, t1, _, rs1 in majority_low[3]["reads"]]
    rule = box.clock_rule(majority_low, local=False, expected=1980)
    check("must-FAIL: a majority-low clock (3 of 4 buckets at 1965 MHz) -> INVALID", rule["verdict"] == "INVALID"
          and rule["per_T"][256]["verdict"] == "VALID", str(rule["why"][:1]))
    rule = box.clock_rule(clock_blocks(rounds=30), local=False, expected=None)
    check("clock rule: no independent expected clock -> INVALID", rule["verdict"] == "INVALID", str(rule["why"][:1]))
    rule = box.clock_rule([{"T": t, "rounds": 10, "reads": []} for t in (8, 32, 128, 256)], local=False, expected=1980)
    check("clock rule: no NVML reads -> INVALID", rule["verdict"] == "INVALID")
    rule = box.clock_rule(clock_blocks(rounds=30, sizes=(8,)), local=False, expected=1980)
    check("must-FAIL (R-S B-R6-2): only T8 timed (30 clean rounds) -> INVALID (was VALID in round 6)", rule["verdict"] == "INVALID",
          str(rule["why"][:2]))
    rule = box.clock_rule(clock_blocks(rounds=30, sizes=(8, 32, 128)), local=False, expected=1980)
    check("must-FAIL: serving T256 missing -> INVALID", rule["verdict"] == "INVALID", str(rule["why"][:1]))
    rule = box.clock_rule(clock_blocks(rounds=30, sizes=(8, 8, 32, 128, 256)), local=False, expected=1980)
    check("must-FAIL: serving T8 timed twice -> INVALID", rule["verdict"] == "INVALID", str(rule["why"][:1]))
    w = box.CLOCK_WINDOW_S
    reads = [(1.0 - w - 0.11, 1980, 0, 1.0 - w - 0.01, 1980, 0), (1.0 - w + 0.01 - 0.1, 1980, 0, 1.0 - w + 0.01, 1980, 0),
             (1.0, 1935, 0x4, 1.0, 1980, 0), (1.0 + w - 0.01, 1980, 0, 1.0 + w + 0.09, 1980, 0),
             (1.0 + w + 0.01, 1980, 0, 1.0 + w + 0.11, 1980, 0)]
    rule = box.clock_rule([{"T": 8, "rounds": len(reads), "reads": reads}], local=True, expected=1980)
    m = rule["per_T"][8]["mask"][:5]
    check(f"clock rule: the {w} s window edges", m == [True, False, False, False, True], f"(mask {m})")
    ns = {"stock": [100.0, 100.0, 200.0], "m0c": [50.0, 50.0, 50.0]}
    st, al = box.timing_stats(ns, [True, True, False]), box.timing_stats(ns)
    check("timing stats: clean-round medians drop the dirty round; all-round stats kept",
          st["median_ns"]["stock"] == 100.0 and st["paired_ratio"]["m0c/stock"]["median"] == 0.5 and al["n"] == 3)


def fixture_timing_stage_clocks():
    """The real stage_timing through main() with inert CUDA / timer / arms and a stub NVML reader."""
    box = load_box()

    class Reader:
        def __init__(self, fail_init=False, fail_at=None, clock=1980):
            if fail_init:
                raise RuntimeError("NVML Shared Library Not Found")
            self.n, self.fail_at, self.clock, self.expected, self.expected_source = 0, fail_at, clock, 1980, "stub"

        def read(self):
            self.n += 1
            if self.fail_at is not None and self.n >= self.fail_at:
                raise RuntimeError("NVMLError_GpuIsLost")
            return time.monotonic(), self.clock, 0

        def info(self):
            return {"stub": True}

    sys.modules["replica_core"] = types.SimpleNamespace(Timer=lambda **k: types.SimpleNamespace(overhead=lambda: {}, time_graph=lambda g: 1000.0))
    patches = dict(env_check=lambda: {}, publish_config=lambda **k: {}, layer_weights=lambda *a, **k: {"post_norm_w": None},
                   make_norm=lambda *a, **k: None, capture=lambda fn, sx, sids, stw, stream=None: (object(), None),
                   gate_captured=lambda *a, **k: {}, serving_input=lambda *a, **k: (None, None, None),
                   build_arms=lambda w, norm, lo, res: {"stock": ("stock", None, None, None), "m0c": ("m0c", None, None, None)})
    for k, v in patches.items():
        setattr(box, k, v)
    saved = sys.modules.get("torch")
    sys.modules["torch"] = fake_torch()
    try:
        for name, reader, sizes, want_rc, want_v in (
                ("a clean stub run over all serving buckets -> REPORT, exit 0", dict(), "8,32,128,256", 0, "REPORT"),
                ("NVML init failure -> INVALID, exit 3 (not CRASH)", dict(fail_init=True), "8,32,128,256", 3, "INVALID"),
                ("an NVML read failure mid-run -> INVALID, exit 3 (not CRASH), rounds so far kept", dict(fail_at=50), "8,32,128,256", 3, "INVALID"),
                ("a persistent 1965 MHz clock (expected 1980) -> INVALID, exit 3", dict(clock=1965), "8,32,128,256", 3, "INVALID"),
                ("only T8 timed -> INVALID, exit 3", dict(), "8", 3, "INVALID")):
            box.ClockReader = lambda reader=reader: Reader(**reader)
            out = Path(tempfile.mkdtemp(prefix="m0fix_timing_")) / "run"
            sys.argv = ["m0_box.py", "timing", "--out", str(out), "--sizes", sizes, "--rounds", "30", "--rounds-other", "10",
                        "--prefill-rounds", "0"]
            import contextlib
            import io
            with contextlib.redirect_stdout(io.StringIO()):
                rc = box.main()
            d = json.loads((out / "stage_timing.json").read_text())
            extra = ""
            if "read failure" in name:
                rows = (out / "timing_rounds.csv").read_text().splitlines()
                extra = f", {len(rows) - 1} rounds kept"
                ok = rc == want_rc and d["verdict"] == want_v and "NVML read" in str(d.get("clock_error")) and len(rows) > 2
            else:
                ok = rc == want_rc and d["verdict"] == want_v
            check(f"timing stage: {name}", ok, f"(rc {rc}, verdict {d['verdict']}, why {str(d.get('why'))[:120]}{extra})")
    finally:
        sys.modules["torch"] = saved


# ---------------------------------------------------------------------------------------------- 15. round-8 small-T rules
def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def selftest_with(mod, row_err) -> tuple:
    """The module's REAL _self_test(full=True) with only its heavy helpers stubbed: inputs, oracle and kernel. The kernel
    returns the oracle with row r of a T-token batch scaled by (1 + row_err(T, r)), so each row's rel L2 is |row_err|.
    Returns ("PASS", summary) or ("FAIL", message)."""
    t = realtorch

    def synthetic(n, n_experts, lo, seed, dev):
        x = t.full((n, 1), float(seed), dtype=t.float64)
        ids = (lo + t.arange(n) % 32).reshape(n, 1) if seed != 999 else t.zeros((n, 1), dtype=t.int64)
        return x, ids, t.ones((n, 1))

    def reference(layer, x, ids, tw, gs13, gs2, eff, lo, deadline=None):
        g = t.Generator().manual_seed(int(x[0, 0]) * 1000 + x.shape[0])
        return t.randn((x.shape[0], 64), generator=g, dtype=t.float64)

    def run(fast, x, ids, tw):
        if int(x[0, 0]) == 999:
            return t.zeros((x.shape[0], 64), dtype=t.float64)
        n = x.shape[0]
        scale = t.tensor([1.0 + row_err(n, r) for r in range(n)], dtype=t.float64).reshape(n, 1)
        return reference(None, x, ids, tw, None, None, None, None) * scale

    saved = {k: getattr(mod, k) for k in ("_synthetic", "_isolation", "_reference", "_run")}
    mod._synthetic, mod._isolation, mod._reference, mod._run = synthetic, synthetic, reference, run
    fast = types.SimpleNamespace(weights=[None, None, None, None, None, None, None, t.zeros(64)], local_start=96, device="cpu")
    layer = types.SimpleNamespace(global_num_experts=256)
    try:
        return "PASS", mod._self_test(fast, layer, full=True)
    except RuntimeError as exc:
        return "FAIL", str(exc)
    finally:
        for k, v in saved.items():
            setattr(mod, k, v)


def fixture_selftest_small_t():
    rel = "overlay/python/sglang/srt/layers/moe/muse_spark_fast_moe.py"
    cur = load_module(M0 / "out_m0c" / rel, "m0c_fixture_cur")
    old = load_module(M0 / "reviewed_r7/out_m0c" / rel, "m0c_fixture_r7")
    base = 5e-4
    scenarios = [
        ("clean: every row 5e-4", lambda n, r: base, "PASS", "PASS"),
        ("the observed case: one T = 1 row at 1.24e-3 (round 7's batch bound failed it; one row, P = 0.062)",
         lambda n, r: 1.24e-3 if n == 1 else base, "PASS", "FAIL"),
        ("must-FAIL: a 1e-2 single-row bug at T = 1", lambda n, r: 1e-2 if n == 1 else base, "FAIL", "FAIL"),
        ("must-FAIL: a 6e-3 row in a T = 3 batch (row bound)", lambda n, r: 6e-3 if (n == 3 and r == 1) else base, "FAIL", None),
        ("must-FAIL: every small-T row 1.5e-3 (each within the row bound; pooled 1.5e-3 > 1.0e-3)",
         lambda n, r: 1.5e-3 if n < 8 else base, "FAIL", None),
        ("must-FAIL: every small-T row 1.1e-3 (round 7's 1.2e-3 batch bounds let this through; pooled 1.0e-3 does not)",
         lambda n, r: 1.1e-3 if n < 8 else base, "FAIL", "PASS"),
        ("must-FAIL: T = 8 batch at 1.3e-3 (the batch bound still applies from 8 rows on)",
         lambda n, r: 1.3e-3 if n == 8 else base, "FAIL", "FAIL"),
        ("must-FAIL: a 6e-3 row in a T = 16 batch (row bound, unchanged)", lambda n, r: 6e-3 if (n == 16 and r == 5) else base,
         "FAIL", "FAIL"),
    ]
    for name, err, want, want_r7 in scenarios:
        got, msg = selftest_with(cur, err)
        line = f"(got {got}: {msg[:110]})"
        if want_r7 is not None:
            got7, _ = selftest_with(old, err)
            line += f" | reviewed_r7 module: {got7}"
            ok = got == want and got7 == want_r7
        else:
            ok = got == want
        check(f"module self-test (round 8): {name} -> {want}", ok, line)
    got, msg = selftest_with(cur, lambda n, r: base)
    check("module self-test: the summary carries the pooled small-T aggregate (28 rows) and row-only small batches",
          got == "PASS" and "T<8x28:" in msg and "T1:r" in msg and "T8:" in msg, f"({msg[:160]})")


def fixture_gate_captured():
    box = load_box()
    t = realtorch
    g = t.Generator().manual_seed(3)
    modns = types.SimpleNamespace(_ROW_TOL=5.2e-3, _SELFTEST_TOL=1.2e-3)

    def run_gate(t_rows, errs, names=("stock", "m0", "m0b", "m0c")):
        ref = t.randn((t_rows, 64), generator=g, dtype=t.float64)
        outs = {"stock": ref.clone()}
        arms = {"stock": ("stock", None, None, None)}
        for n in names[1:]:
            e = errs.get(n, 5e-4)
            every = isinstance(e, tuple)            # (err,): the error on every row (a batch-level error)
            e = e[0] if every else e
            scale = t.full((t_rows, 1), 1.0 + (e if every else 5e-4), dtype=t.float64)
            scale[0, 0] = 1.0 + e
            outs[n] = ref * scale
            arms[n] = (n if n in box.CONTROLS else box.CAND, None, modns, (None, None))
        box.oracle = lambda mod, layer, fast, x, ids, tw: ref
        res, nm = {}, list(names)
        try:
            box.gate_captured(arms, nm, outs, None, None, None, t_rows, res)
            return "OK", nm, res
        except RuntimeError as exc:
            return "INVALID", nm, {"error": str(exc)}
    st, nm, res = run_gate(1, {"m0b": 1.24e-3, "m0c": 1.24e-3})
    check("pre-timing gate: the round-7 failure (M0b and M0c at 1.24e-3 on one T = 1 row) -> OK, every arm kept",
          st == "OK" and nm == ["stock", "m0", "m0b", "m0c"], f"({st}, {nm})")
    st, nm, res = run_gate(1, {"m0b": 1e-2})
    check("pre-timing gate: a CONTROL with a 1e-2 row at T = 1 -> UNAVAILABLE (removed), the candidate kept",
          st == "OK" and nm == ["stock", "m0", "m0c"] and "m0b" in res.get("unavailable_arms", {}), f"({st}, {nm}, {res})")
    st, nm, res = run_gate(1, {"m0c": 1e-2})
    check("pre-timing gate: the CANDIDATE with a 1e-2 row at T = 1 -> INVALID", st == "INVALID" and "[path] gate" in res["error"],
          str(res)[:120])
    st, nm, res = run_gate(8, {"m0c": (1.3e-3,)})
    check("pre-timing gate: the candidate's T = 8 batch above 1.2e-3 -> INVALID (batch bound from 8 rows on)",
          st == "INVALID", str(res)[:120])
    st, nm, res = run_gate(8, {"m0": (1.3e-3,)})
    check("pre-timing gate: a control's T = 8 batch above 1.2e-3 -> UNAVAILABLE", st == "OK" and nm == ["stock", "m0b", "m0c"],
          f"({nm})")


def fixture_timing_control_unavailable():
    """The real stage_timing: an M0b control failing its pre-timing gate is UNAVAILABLE; M0c vs stock is still timed and
    the stage REPORTs; the round-7 record keeps the clock info when a candidate failure makes it INVALID."""
    box = load_box()
    t = realtorch
    ref = t.randn((4, 64), dtype=t.float64)

    class Reader:
        expected, expected_source = 1980, "stub"

        def read(self):
            return time.monotonic(), 1980, 0

        def info(self):
            return {"stub": True}

    def out_of(tag, err):
        s = t.full((4, 1), 1.0005, dtype=t.float64)
        s[0, 0] = 1.0 + err
        return ref * s
    sys.modules["replica_core"] = types.SimpleNamespace(Timer=lambda **k: types.SimpleNamespace(overhead=lambda: {}, time_graph=lambda g: 1000.0))
    modns = types.SimpleNamespace(_ROW_TOL=5.2e-3, _SELFTEST_TOL=1.2e-3)
    for name, errs, want_rc, want in (("M0b control fails its gate -> UNAVAILABLE, M0c vs stock still timed, REPORT",
                                       {"m0b": 1e-2, "m0c": 5e-4}, 0, "REPORT"),
                                      ("the candidate fails its gate -> INVALID, exit 3, clock info kept in the record",
                                       {"m0b": 5e-4, "m0c": 1e-2}, 3, "INVALID")):
        outs = {"stock": ref.clone(), "m0b": out_of("m0b", errs["m0b"]), "m0c": out_of("m0c", errs["m0c"])}
        patches = dict(env_check=lambda: {}, publish_config=lambda **k: {}, layer_weights=lambda *a, **k: {"post_norm_w": None},
                       make_norm=lambda *a, **k: None, serving_input=lambda *a, **k: (None, None, None),
                       capture=lambda fn, sx, sids, stw, stream=None: (object(), outs[fn]),
                       oracle=lambda mod, layer, fast, x, ids, tw: ref, ClockReader=Reader,
                       build_arms=lambda w, norm, lo, res: {"stock": ("stock", "stock", None, None),
                                                            "m0b": ("m0b", "m0b", modns, (None, None)),
                                                            "m0c": ("m0c", "m0c", modns, (None, None))})
        for k, v in patches.items():
            setattr(box, k, v)
        saved = sys.modules.get("torch")
        sys.modules["torch"] = fake_torch()
        try:
            out = Path(tempfile.mkdtemp(prefix="m0fix_unavail_")) / "run"
            sys.argv = ["m0_box.py", "timing", "--out", str(out), "--sizes", "8,32,128,256", "--rounds", "30", "--rounds-other", "10",
                        "--prefill-rounds", "0"]
            import contextlib
            import io
            with contextlib.redirect_stdout(io.StringIO()):
                rc = box.main()
        finally:
            sys.modules["torch"] = saved
        d = json.loads((out / "stage_timing.json").read_text())
        if want == "REPORT":
            pairs = {k for sh in d.get("shapes", []) for k in sh.get("paired_ratio", {})}
            ok = rc == 0 and d["verdict"] == "REPORT" and "m0b" in d.get("unavailable_arms", {}) and "m0c/stock" in pairs \
                and "m0b/stock" not in pairs
        else:
            ok = rc == 3 and d["verdict"] == "INVALID" and d.get("gpu_clock_info", {}).get("expected_sm_mhz") == 1980
        check(f"timing stage: {name}", ok, f"(rc {rc}, verdict {d['verdict']}, unavailable {list(d.get('unavailable_arms', {}))}, "
                                         f"clock info kept {'gpu_clock_info' in d})")


# ---------------------------------------------------------------------------------------------- 10. no implicit pulls
def fixture_no_pull():
    text = FD_SH.read_text()
    runs = [ln for ln in text.splitlines() if "docker run" in ln]
    check("8-GPU launcher: every docker run carries --pull=never", runs and all("--pull=never" in ln for ln in runs),
          f"({len(runs)} docker run lines)")
    if MODE == "r3":
        return
    tmp = Path(tempfile.mkdtemp(prefix="m0fix_nopull_"))
    before = set((REPO / "h200/results").glob("m0full_*"))
    for name, extra, needle in (("an absent image", ["--image", "m0fixture/absent:never"], "absent locally"),
                                ("a differently pinned image ID", ["--image-id", "sha256:" + "0" * 64], "pinned")):
        r = subprocess.run(["bash", str(FD_SH), "--model", str(tmp), "--draft", str(tmp), *extra], capture_output=True, text=True,
                           timeout=120)
        check(f"8-GPU launcher refuses {name} (exit 2) before allocating results", r.returncode == 2 and needle in r.stderr,
              f"(rc {r.returncode}: {r.stderr.strip()[-120:]})")
    check("8-GPU launcher: no results directory allocated by the refused runs",
          set((REPO / "h200/results").glob("m0full_*")) == before)


def main() -> int:
    print(f"mode {MODE}: box driver {BOX}, 8-GPU client {FDC}", flush=True)
    if MODE in ("current", "r2"):
        fixture_exit_codes()
        fixture_summary()
        fixture_nsys_lifetime()
        fixture_soak()
    if MODE == "current":
        fixture_numerics()
        fixture_full_depth()
        fixture_full_build_log()
        fixture_r7_rule()
        fixture_independent_reference()
        fixture_clock_rule()
        fixture_timing_stage_clocks()
        fixture_selftest_small_t()
        fixture_gate_captured()
        fixture_timing_control_unavailable()
    if MODE in ("current", "r3"):
        fixture_inventory()
        fixture_mixed_witness()
        fixture_compare_inventory()
        fixture_ttft_groups()
        fixture_no_pull()
    bad = [n for n, ok in RESULTS if not ok]
    print(f"BOX_FIXTURES {MODE if MODE == 'current' else MODE + ' (expect BAD)'}: {len(RESULTS) - len(bad)}/{len(RESULTS)} OK"
          + (f"; BAD: {bad}" if bad else ""), flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
