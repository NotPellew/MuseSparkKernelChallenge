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
 12. the amended bit-identical rule: the H200 case passes (and fails on reviewed_r5's driver); wrong kernels still fail
     on the unchanged M0b-vs-oracle gates where stock leaves the exact model (M0's single rounding 1.485e-3, one row
     7.8e-3, one expert 3.8e-3); a deviation shared by the oracle and the kernel that the stock-scale model does not
     explain falls back to the round-5 floor and FAILS; M0b more than 0.10 below the exact model's share FAILS; missing
     or NaN round-6 fields and a re-implemented oracle that differs from the module's FAIL.
 13. stock_first_rounding equals rounding every element at stock's 2^-119 scale on the CPU (200k values, 2^-24..2^12).
 14. the timing clock rule: clean reads VALID; one measured-size power-cap dip costs only its window, two in one bucket
     invalidate it; persistent caps, an off-mode clock, or no reads are INVALID; the 0.25 s window edges.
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
            js["clock_rule"] = {"verdict": "VALID", "modal_sm_mhz": 1980, "dirty_reads": 0, "reads": 600, "why": []}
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
                   build_arms=lambda w, norm, lo, res: {"stock": ("stock", None, None, None), "m0b": ("m0b", None, None, None)},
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
    c = {"variant": "m0b", "config": "default", "kind": "board", "lo": 96, "case": "T8", "T": 8, "class": "std", "nonfinite": 0,
         "oracle_finite": True, "vs_oracle": 4e-4, "row_vs_oracle": 1e-3, "oracle_bit_equal": 0.97, "stock": "marlin",
         "vs_marlin": 6e-4, "row_vs_marlin": 2e-3, "marlin_bit_equal": 0.96,
         "stock_aa": {"batch": 0.0, "row": 0.0, "bit": 1.0, "max_abs": 0.0, "finite": True},
         "stock_bounds": {"batch": 1.5e-3, "row": 7.5e-3, "bit": 0.9},
         # round 6: the exact model's and the stock-scale model's own agreement with stock (a normal case)
         "oracle_marlin_bit_equal": 0.98, "oracle_reimpl_bit_equal": 1.0, "stock_model_marlin_bit_equal": 0.98}
    c.update(kw)
    return c


def fixture_numerics():
    box = load_box()
    mod = types.SimpleNamespace(_SELFTEST_TOL=1.2e-3, _ROW_TOL=5.2e-3, _EXPERT_TOL=2.8e-3)
    prep = [{"variant": "m0b", "config": "default", "kind": "board@96", "path_ok": True}]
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
                "stock": c.get("stock") == "marlin"} for c in cases if c["variant"] == "m0b"]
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
    preps = [{"variant": "m0b", "config": "default", "kind": "board@0", "path_ok": True}]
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


# ---------------------------------------------------------------------------------------------- 12. round-6 bit rule
H200_CASE = dict(  # m0b default late@96 x2^-8_T32, copied from h200/results/m0qual_20261103T065326Z/02_numerics/run/
    kind="late", case="x2^-8_T32", T=32, vs_oracle=6.758e-4, row_vs_oracle=1.307e-3, oracle_bit_equal=0.9808,  # stage_numerics
    vs_marlin=8.864e-4, row_vs_marlin=1.881e-3, marlin_bit_equal=0.8846, oracle_vs_marlin=8.76e-4,             # .json
    # round-6 fields at their sm_120 values (tests/out/stock_subnormal_probe.json, the same case)
    oracle_marlin_bit_equal=0.8735, stock_model_marlin_bit_equal=0.9932, oracle_reimpl_bit_equal=1.0)


def verdict_of(box, cases):
    mod = types.SimpleNamespace(_SELFTEST_TOL=1.2e-3, _ROW_TOL=5.2e-3, _EXPERT_TOL=2.8e-3)
    inv = [{"config": c["config"], "kind": c["kind"], "lo": c["lo"], "case": c["case"], "class": c["class"],
            "stock": c.get("stock") == "marlin"} for c in cases if c["variant"] == "m0b"]
    prep = [{"variant": "m0b", "config": "default", "kind": "late@96", "path_ok": True}]
    try:
        return box.numerics_verdict({"prepares": prep, "cases": cases, "expected_inventory": inv, "inventory_scope": "fixture"}, mod)
    except Exception as exc:  # noqa: BLE001
        return f"ERROR {type(exc).__name__}", [str(exc)]


def without(c: dict, *keys) -> dict:
    for k in keys:
        c.pop(k, None)
    return c


def fixture_r6_rule():
    box = load_box()
    iso = dict(case="iso32", T=32, **{"class": "iso"}, expert_vs_oracle=1e-3, worst_expert=3, expert_vs_marlin=1e-3,
               stock_bounds={"batch": 1.5e-3, "row": 7.5e-3, "expert": 4e-3, "bit": 0.9},
               stock_aa={"batch": 0.0, "row": 0.0, "expert": 0.0, "bit": 1.0, "max_abs": 0.0, "finite": True})
    stock_off = dict(oracle_marlin_bit_equal=0.8735, stock_model_marlin_bit_equal=0.9932, marlin_bit_equal=0.8846)
    scenarios = [
        ("the H200 case (M0b 0.8846 vs stock; exact model 0.8735; stock-scale model 0.9932)", [case(**H200_CASE)], "PASS"),
        ("the H200 case, but the stock-scale model does not reproduce stock (0.85): round-5 floor",
         [case(**{**H200_CASE, "stock_model_marlin_bit_equal": 0.85})], "FAIL"),
        ("wrong kernel where stock leaves the exact model: M0's single rounding (batch 1.485e-3 vs the oracle, MEASURED)",
         [case(**{**H200_CASE, "vs_oracle": 1.485e-3, "row_vs_oracle": 1.485e-3})], "FAIL"),
        ("wrong kernel where stock leaves the exact model: one row 7.8e-3 from the oracle",
         [case(**{**H200_CASE, "row_vs_oracle": 7.8e-3})], "FAIL"),
        ("wrong kernel where stock leaves the exact model: one expert 3.8e-3 from the oracle (iso)",
         [case(**{**iso, **stock_off, "expert_vs_oracle": 3.8e-3})], "FAIL"),
        ("NEW must-FAIL: oracle and kernel share a deviation (M0b 4e-4 from the oracle; both 0.80 from stock) that the "
         "stock-scale model does not explain (0.80)",
         [case(**{**H200_CASE, "vs_oracle": 4e-4, "oracle_marlin_bit_equal": 0.80, "stock_model_marlin_bit_equal": 0.80,
                  "marlin_bit_equal": 0.80})], "FAIL"),
        ("M0b more than 0.10 below the exact model's stock agreement (0.8735 -> 0.76)",
         [case(**{**H200_CASE, "marlin_bit_equal": 0.76})], "FAIL"),
        ("round-6 fields missing (popped after construction)",
         [without(case(**H200_CASE), "oracle_marlin_bit_equal", "stock_model_marlin_bit_equal")], "FAIL"),
        ("NaN exact-model share (round-5 floor)", [case(**{**H200_CASE, "oracle_marlin_bit_equal": math.nan})], "FAIL"),
        ("re-implemented oracle differs from the module's (0.9999): round-5 floor",
         [case(**{**H200_CASE, "oracle_reimpl_bit_equal": 0.9999})], "FAIL"),
        ("never above the round-5 floor: stock A/A 0.95, exact model 0.99, M0b 0.86 (floor 0.85)",
         [case(stock_aa={"batch": 0.0, "row": 0.0, "bit": 0.95, "max_abs": 0.0, "finite": True}, oracle_marlin_bit_equal=0.99,
               stock_model_marlin_bit_equal=0.99, marlin_bit_equal=0.86)], "PASS"),
        ("... and M0b 0.84 there", [case(stock_aa={"batch": 0.0, "row": 0.0, "bit": 0.95, "max_abs": 0.0, "finite": True},
                                         oracle_marlin_bit_equal=0.99, stock_model_marlin_bit_equal=0.99, marlin_bit_equal=0.84)], "FAIL"),
        ("unchanged L2 vs stock: the H200 case with vs-stock batch 1.6e-3 (> floor 1.5e-3)",
         [case(**{**H200_CASE, "vs_marlin": 1.6e-3})], "FAIL"),
    ]
    for name, cases, want in scenarios:
        got, why = verdict_of(box, cases)
        check(f"round-6 rule: {name} -> {want}", got == want, f"(got {got}; {why[:1]})")
    r5 = load_box_path(M0 / "reviewed_r5/box/m0_box.py")
    got, why = verdict_of(r5, [case(**H200_CASE)])
    check("round-5 driver (reviewed_r5): the H200 case -> FAIL (the rule change is what moves it)", got == "FAIL",
          f"(got {got}; {why[:1]})")


# ---------------------------------------------------------------------------------------------- 13. stock rounding
def fixture_stock_rounding():
    box = load_box()
    mod = types.SimpleNamespace(_bf16=lambda t: t.to(realtorch.float32).to(realtorch.bfloat16).to(realtorch.float64))
    g = realtorch.Generator().manual_seed(5)
    e = realtorch.empty(200000, dtype=realtorch.float64).uniform_(-24, 12, generator=g)
    sign = realtorch.where(realtorch.rand(200000, generator=g) < 0.5, -1.0, 1.0).double()
    edge = 2.0 ** -7
    special = realtorch.tensor([edge, -edge, edge * (1 - 2 ** -30), edge * (1 + 2 ** -30), 2.0 ** -133 * 2 ** 119, 2.0 ** -134 * 2 ** 119,
                                1.5 * 2.0 ** -134 * 2 ** 119, 0.0], dtype=realtorch.float64)
    acc = realtorch.cat([2.0 ** e * sign, special])
    got = box.stock_first_rounding(mod, acc.clone())
    ref = (acc * 2.0 ** -119).to(realtorch.float32).to(realtorch.bfloat16).to(realtorch.float64) / 2.0 ** -119
    check("stock_first_rounding == rounding every element at stock's 2^-119 scale on the CPU (200,008 values)",
          bool((got == ref).all()), f"({int((got != ref).sum())} differ)")
    sub = acc.abs() < edge
    q = got[sub] / 2.0 ** -14
    check("below 2^-7 the result lies on the 2^-14 grid (BF16 subnormals in true units); above, the oracle's rounding",
          bool((q == q.round()).all()) and bool((got[~sub] == mod._bf16(acc[~sub])).all()))


# ---------------------------------------------------------------------------------------------- 14. timing clock rule
def clock_blocks(rounds=1000, dip=None, cap_all=False, off_t=None, dt=0.005):
    """Synthetic per-round NVML reads for the four serving buckets: rounds of dt seconds, reads at their start and end."""
    out, t = [], 0.0
    for T in (8, 32, 128, 256):
        reads = []
        for _ in range(rounds):
            t0, t1 = t, t + dt * 0.8
            def rd(tt, T=T):
                if cap_all or (dip and dip[0] <= tt <= dip[1]):
                    return 1935, 0x4
                return (1965, 0) if T == off_t else (1980, 0)
            reads.append((t0, *rd(t0), t1, *rd(t1)))
            t += dt
        out.append({"T": T, "rounds": rounds, "reads": reads})
    return out


def fixture_clock_rule():
    box = load_box()
    rule = box.clock_rule(clock_blocks(), local=False)
    check("clock rule: steady 1980 MHz, no slowdown bit -> VALID, every round clean",
          rule["verdict"] == "VALID" and all(p["clean"] == 1000 for p in rule["per_T"].values()), str(rule["why"]))
    rule = box.clock_rule(clock_blocks(dip=(6.0, 6.4), dt=0.0035), local=False)  # the measured dip: 0.4 s sw_power_cap in T32
    p32, w = rule["per_T"][32], box.CLOCK_WINDOW_S
    want = 1000 - round((0.4 + 2 * w) / 0.0035)
    check(f"clock rule: one 0.4 s power-cap dip (as measured on the H200) in a 3.5 s bucket dirties only its +-{w} s window; "
          "still VALID", rule["verdict"] == "VALID" and abs(p32["clean"] - want) <= 3 and rule["per_T"][8]["clean"] == 1000
          and rule["slowdown_reads"].get("sw_power_cap", 0) > 0, f"(T32 clean {p32['clean']} ~ {want}, T8 {rule['per_T'][8]['clean']})")
    two = clock_blocks(dt=0.0035)
    two[1]["reads"] = [(t0, *((1935, 0x4) if 4.0 <= t0 <= 4.4 or 5.5 <= t0 <= 5.9 else (1980, 0)), t1,
                        *((1935, 0x4) if 4.0 <= t1 <= 4.4 or 5.5 <= t1 <= 5.9 else (1980, 0))) for t0, _, _, t1, _, _ in two[1]["reads"]]
    rule = box.clock_rule(two, local=False)
    check("clock rule: two 0.4 s dips inside one serving bucket (3.5 s) -> that bucket INVALID", rule["verdict"] == "INVALID"
          and rule["per_T"][32]["verdict"] == "INVALID", f"(T32 clean {rule['per_T'][32]['clean']})")
    rule = box.clock_rule(clock_blocks(cap_all=True), local=False)
    check("clock rule: a power cap on every read -> INVALID", rule["verdict"] == "INVALID", str(rule["why"][:1]))
    rule = box.clock_rule(clock_blocks(off_t=8), local=False)
    check("clock rule: one bucket at an off-mode clock (1965 MHz, no bit) -> INVALID", rule["verdict"] == "INVALID"
          and rule["per_T"][8]["clean"] == 0, str(rule["why"][:1]))
    rule = box.clock_rule([{"T": 8, "rounds": 10, "reads": []}], local=False)
    check("clock rule: no NVML reads -> INVALID", rule["verdict"] == "INVALID")
    w = box.CLOCK_WINDOW_S  # rounds 0.1 s long; one dirty read at t = 1.0 s (an extra round of its own)
    reads = [(1.0 - w - 0.11, 1980, 0, 1.0 - w - 0.01, 1980, 0), (1.0 - w + 0.01 - 0.1, 1980, 0, 1.0 - w + 0.01, 1980, 0),
             (1.0, 1935, 0x4, 1.0, 1980, 0), (1.0 + w - 0.01, 1980, 0, 1.0 + w + 0.09, 1980, 0),
             (1.0 + w + 0.01, 1980, 0, 1.0 + w + 0.11, 1980, 0)] + [(10.0 + i, 1980, 0, 10.5 + i, 1980, 0) for i in range(5)]
    rule = box.clock_rule([{"T": 8, "rounds": len(reads), "reads": reads}], local=True)
    m = rule["per_T"][8]["mask"][:5]
    check(f"clock rule: the {w} s window edges (ends 0.01 s outside -> clean; 0.01 s inside -> dirty; the dirty round; "
          "starts 0.01 s inside -> dirty; 0.01 s outside -> clean)", m == [True, False, False, False, True], f"(mask {m})")
    ns = {"stock": [100.0, 100.0, 200.0], "m0b": [50.0, 50.0, 50.0]}
    st, al = box.timing_stats(ns, [True, True, False]), box.timing_stats(ns)
    check("timing stats: clean-round medians drop the dirty round; all-round stats kept for the sensitivity check",
          st["median_ns"]["stock"] == 100.0 and st["paired_ratio"]["m0b/stock"]["median"] == 0.5 and al["n"] == 3)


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
        fixture_r6_rule()
        fixture_stock_rounding()
        fixture_clock_rule()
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
