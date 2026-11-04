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
--r2 runs fixtures 1-3 against reviewed_r2/box/m0_box.py instead: they must FAIL there (the defects the reviews found).
"""
from __future__ import annotations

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
R2 = "--r2" in sys.argv
BOX = (M0 / "reviewed_r2/box/m0_box.py") if R2 else (M0 / "box/m0_box.py")
RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append((name, bool(cond)))
    print(f"{'OK ' if cond else 'BAD'} {name} {detail}", flush=True)


def load_box():
    for k in ("M0_BOX_LOCAL", "M0_BOX_FORCE_FAIL"):
        os.environ.pop(k, None)
    spec = importlib.util.spec_from_file_location("m0_box_fixture", BOX)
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

    cases = [
        ("clean complete inventory", None, 0, "PASS"),
        ("numerics FAIL (exit 1)", lambda r: (set_json("02_numerics", "numerics", verdict="FAIL")(r),
                                              (r / "02_numerics/exitcode").write_text("1\n")), 1, "FAIL"),
        ("missing soak verdict", lambda r: (r / "03_soak/run/stage_soak.json").unlink(), 1, "FAIL"),
        ("skipped startup", lambda r: ((r / "06_startup.skipped").write_text("skipped"),), 1, "FAIL"),
        ("soak PASS without mandatory_soak_complete", set_json("03_soak", "soak", mandatory_soak_complete=False), 1, "FAIL"),
        ("timing with INVALID clocks", lambda r: clock_csv(r / "04_timing/clk_timing.csv", "invalid"), 1, "FAIL"),
        ("controls clock log INSUFFICIENT", lambda r: clock_csv(r / "05_controls/clk_controls.csv", "insufficient"), 1, "FAIL"),
        ("nsys without its report", lambda r: (r / "04b_nsys/m0qual.nsys-rep").unlink(), 1, "FAIL"),
        ("partial request (stages 1,2) clean", lambda r: (r / "batch_env.txt").write_text("local=0\nstages=1,2\n"), 0, "PARTIAL"),
    ]
    for name, mutate, want_rc, want_q in cases:
        rc, qual = run_summary(box, fake_results(mutate))
        check(f"summary: {name} -> exit {want_rc}, QUALIFICATION {want_q}", rc == want_rc and qual == want_q, f"(got {rc}, {qual})")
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
         "stock_bounds": {"batch": 1.5e-3, "row": 7.5e-3, "bit": 0.9}}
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
        try:
            got, why = box.numerics_verdict({"prepares": prep, "cases": cases}, mod)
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
            rc = fdc.compare(types.SimpleNamespace(reference=str(ref), runs=[str(p)]))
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


def main() -> int:
    print(f"box driver under test: {BOX}", flush=True)
    fixture_exit_codes()
    fixture_summary()
    fixture_nsys_lifetime()
    fixture_soak()
    if not R2:
        fixture_numerics()
        fixture_full_depth()
    bad = [n for n, ok in RESULTS if not ok]
    print(f"BOX_FIXTURES {'r2 (expect BAD)' if R2 else 'r3'}: {len(RESULTS) - len(bad)}/{len(RESULTS)} OK"
          + (f"; BAD: {bad}" if bad else ""), flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
