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
 Round 9 (box script only; Sol B-R8-1 = Kimi B-R8-1, Kimi B-R8-2):
 16. the mandatory stock capture: NaN / Inf / zero / misshaped stock output, stock beyond the fixed floors (batch, row,
     bit share) vs the candidate or its oracle -> INVALID in the real gate, the real timing stage AND the real nsys stage
     (exit 3), the clean positive control REPORTs; reviewed_r8's driver REPORTs the NaN stock (the defect). Durations: zero,
     negative, NaN or missing stock durations, zero candidate durations, and a zero stock duration at one serving T (no
     ratio there) -> INVALID; reviewed_r8 REPORTs the zero-duration stock.
 17. the pooled small-T rule before timing / nsys, as the module: every candidate row at 1.1e-3 on T = 1..7 -> INVALID
     (reviewed_r8: REPORT), every control row at 1.1e-3 -> UNAVAILABLE, the observed 1.24e-3 on row 0 of every T = 1..7
     batch -> kept (the single observed T = 1 row stays a gate fixture); the arms' T >= 8 row bound; a candidate or control
     NaN output.
 18. the summary re-checks the evidence: QUALIFICATION never PASSes with clock-valid shapes lacking medians / ratios, a
     missing ratio at one serving T, a zero / negative / missing stock median, recorded bad durations, missing or
     out-of-bound gate evidence, a missing or failing pooled small-T record, an empty nsys report, empty nsys stats (the
     MEASURED outcome of an nsys version mismatch), a candidate range holding stock Marlin and no WGS kernel, a missing
     stock range, a short range count, or a failed launcher content check; the nsyscheck command agrees.
 19. report only: the module self-test's small-T margins parsed per prepare; MODULE_GATES equals all three modules.
"""
from __future__ import annotations

import collections
import importlib.util
import json
import math
import os
import re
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


def is_legacy(box) -> bool:
    """Round 13: a frozen driver of rounds 7-12, whose candidate was M0c (and which had no M0c control arm)."""
    return getattr(box, "CAND", "m0d") != "m0d"


def _m0c_control(s) -> bool:
    return isinstance(s, str) and (s == "m0c" or s.startswith(("m0c/", "m0c:")) or s.endswith("/m0c") or "/m0c/" in s)


def to_legacy(x):
    """Round 13: a fixture input in the frozen drivers' own naming, so a 'the frozen driver accepted the defect' check keeps
    its meaning: every M0c-control entry (key, list item) is dropped, then m0d (today's candidate) becomes m0c."""
    if isinstance(x, dict):
        return {to_legacy(k): to_legacy(v) for k, v in x.items() if not _m0c_control(k)}
    if isinstance(x, (list, tuple)):
        out = [to_legacy(v) for v in x if not _m0c_control(v)]
        return out if isinstance(x, list) else tuple(out)
    return x.replace("m0d", "m0c") if isinstance(x, str) else x


def legacy_tree(root: Path) -> Path:
    """A copy of a fake results tree in the frozen drivers' naming (stage JSONs via to_legacy; nsys CSV rows of the M0c
    control dropped, the candidate's ranges renamed)."""
    import csv
    import shutil

    dst = Path(tempfile.mkdtemp(prefix="m0fix_legacy_")) / "tree"
    shutil.copytree(root, dst)
    for js in dst.glob("*/run/stage_*.json"):
        js.write_text(json.dumps(to_legacy(json.loads(js.read_text()))))
    for cs in dst.glob("04b_nsys/stats_*.csv"):
        with cs.open(newline="") as f:
            rows = list(csv.reader(f))
        rows = [[c.replace("m0q/m0d", "m0q/m0c") for c in r] for r in rows if not any("m0q/m0c/" in c for c in r)]
        with cs.open("w", newline="") as f:
            csv.writer(f).writerows(rows)
    return dst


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


ALL_ARMS = ("stock", "m0", "m0b", "m0c", "m0d", "m0d_on", "m0d_swapped", "m0d_off", "m0d_aa")   # the box driver's ARMS (r13)
FAST_ARMS = ALL_ARMS[1:]
CAND_ARMS = ("m0d", "m0d_on", "m0d_swapped", "m0d_off", "m0d_aa")
HW = {False: {"gpu": "NVIDIA H200, Disabled, 143771 MiB", "gpu_all": "NVIDIA H200", "gpu_cc": "9.0", "mode": "box",
              "env": {"device": "NVIDIA H200", "capability": [9, 0], "local": False}},
      True: {"gpu": "NVIDIA GeForce RTX 5070 Ti, [N/A], 16303 MiB", "gpu_all": "NVIDIA GeForce RTX 5070 Ti", "gpu_cc": "12.0",
             "mode": "local plumbing", "env": {"device": "NVIDIA GeForce RTX 5070 Ti", "capability": [12, 0], "local": True}}}
NSYS_PLAN = {False: ((8, 32, 128, 256), 30), True: ((8,), 3)}   # the box driver's NSYS_PLAN (box / local), re-stated


def fake_results(mutate=None, local: bool = False) -> Path:
    """A complete clean results tree. Round 9: the timing / nsys stages carry their mandatory evidence (medians, paired
    ratios, gate records, the pooled small-T record, nsys stats with both mandatory arms' kernels in their ranges). Round
    10: the launcher's hardware metadata and every stage's own env record for the mode; every arm of the plan in timing,
    gates, the small-T record (with per-row norms) and the nsys ranges (the box's or the local reduced nsys plan)."""
    root = Path(tempfile.mkdtemp(prefix="m0fix_results_"))
    hw = HW[local]
    (root / "batch_env.txt").write_text(f"local={int(local)}\nstages=1,2,3,4,5,6\ngpu={hw['gpu']}\ngpu_all={hw['gpu_all']}\n"
                                        f"gpu_cc={hw['gpu_cc']}\nmode={hw['mode']}\n")
    sizes = (8, 32) if local else (8, 32, 128, 256)
    nsys_t, reps = NSYS_PLAN[local]
    stages = [("01_build", "build", "PASS"), ("02_numerics", "numerics", "PASS"), ("03_soak", "soak", "PASS"),
              ("04_timing", "timing", "REPORT"), ("04b_nsys", "nsys", "REPORT"), ("05_controls", "controls", "PASS"),
              ("06_startup", "startup", "PASS")]
    for d, name, v in stages:
        sd = root / d
        (sd / "run").mkdir(parents=True)
        js = {"stage": name, "verdict": v, "env": dict(hw["env"])}
        if name == "soak":
            js["mandatory_soak_complete"] = True
        if name == "timing":
            js["clock_rule"] = {"verdict": "VALID", "expected_sm_mhz": 1980, "observed_modal_sm_mhz": 1980, "off_clock_reads": 0,
                                "reads": 600, "why": []}
            js["shapes"] = [good_shape(t) for t in sizes]
            js["small_t_gate"] = good_small_t()
            js["arms"] = list(ALL_ARMS)
        if name == "nsys":
            js.update(ranges=[{"T": t, "reps": reps, "arms": list(ALL_ARMS)} for t in nsys_t],
                      gates=[{"T": t, **good_gate()} for t in nsys_t], small_t_gate=good_small_t())
        (sd / "run" / f"stage_{name}.json").write_text(json.dumps(js))
        (sd / "exitcode").write_text("0\n")
        clock_csv(sd / f"clk_{name}.csv", "valid")
        if name == "nsys":
            (sd / "m0qual.nsys-rep").write_bytes(b"x")
            write_nsys_stats(sd, nsys_t, local=local, reps=reps)
            (sd / "nsys_check.json").write_text(json.dumps({"ok": True, "problems": []}))
    if mutate:
        mutate(root)
    return root


CAND_KERNEL = "void okc::moe_fused<(bool)0>(okc::Params)"           # MEASURED H200 nsys name
STOCK_KERNEL = ("void sglang::device::marlin_moe::Marlin<__nv_bfloat16, (long)562949953487106, (long)2814749767172868, "
                "(int)128, (int)1, (int)8, (int)4, (bool)1>(const int4 *, const int4 *, int4 *)")   # local nsys name, shortened
STUB_KERNEL = "void at::native::elementwise_kernel<(int)128, (int)4, where_kernel_impl>"   # local stub candidate (any)


def good_gate() -> dict:
    """A captured-output gate record within every bound (typical H200 r7 values) for every arm of the plan."""
    g = {"stock:vs_cand": 5e-4, "stock:vs_cand_row": 1.5e-3, "stock:vs_cand_bit": 0.97, "stock:vs_oracle": 4e-4,
         "stock:vs_oracle_row": 1.4e-3, "stock:vs_oracle_bit": 0.98}
    for a in FAST_ARMS:
        g.update({a: 5e-4, f"{a}:oracle": 5e-4, f"{a}:oracle_row": 1.2e-3})
    return g


ROW_T = tuple(t for t in range(1, 8) for _ in range(t))   # the T of each of the 28 pooled small-T rows


def small_t_rows(rels, refs=None) -> dict:
    """A small-T record re-derivable from its per-row norms: rels = 28 per-row rel L2 values (refs: the rows' norms)."""
    refs = refs or [1.0 + 0.01 * i for i in range(28)]
    err = [r * n for r, n in zip(rels, refs)]
    rows = [e / n if n > 0 else (math.inf if e > 0 else 0.0) for e, n in zip(err, refs)]
    pooled = math.sqrt(sum(e * e for e in err)) / math.sqrt(sum(n * n for n in refs))
    w = max(range(28), key=rows.__getitem__)
    return {"T": [1, 2, 3, 4, 5, 6, 7], "rows": 28, "pooled": pooled, "row_max": rows[w], "row_max_T": ROW_T[w],
            "norms": {"err": err, "ref": refs}}


def good_small_t(**over) -> dict:
    """Every arm's pooled small-T record within bounds (worst row 1.2e-3 on the T = 1 row, the rest 5e-4); stock 5e-4 /
    4e-4 from the candidate / its oracle. over: arm -> a replacement record (None drops it)."""
    rec = {"T": [1, 2, 3, 4, 5, 6, 7], "arms": {a: small_t_rows([1.2e-3] + [5e-4] * 27) for a in FAST_ARMS}}
    vc, vo = small_t_rows([5e-4] * 28), small_t_rows([4e-4] * 28)
    rec["stock"] = {"T": [1, 2, 3, 4, 5, 6, 7], "rows": 28, "vs_cand": vc["pooled"], "vs_cand_bit": 0.97, "vs_oracle": vo["pooled"],
                    "vs_oracle_bit": 0.98, "row_max_vs_cand": vc["row_max"], "row_max_vs_oracle": vo["row_max"],
                    "norms_vs_cand": vc["norms"], "norms_vs_oracle": vo["norms"]}
    for a, r in over.items():
        if r is None:
            rec["arms"].pop(a, None)
        else:
            rec["arms"][a] = r
    return rec


def good_shape(t: int) -> dict:
    med = {"stock": 10000.0, "m0": 9500.0, "m0b": 9200.0, "m0c": 8950.0, "m0d": 9000.0, "m0d_on": 9010.0, "m0d_swapped": 9020.0,
           "m0d_off": 8990.0, "m0d_aa": 9005.0}
    pr = {f"{a}/{b}": {"median": med[a] / med[b], "p10": 0.99 * med[a] / med[b], "p90": 1.01 * med[a] / med[b]}
          for a, b in (("m0d", "stock"), ("m0", "stock"), ("m0b", "stock"), ("m0c", "stock"), ("m0d", "m0c"), ("m0d_aa", "m0d"),
                       ("m0d_on", "m0d"), ("m0d_swapped", "m0d"), ("m0d_off", "m0d"))}
    every = {"n": 1000, "median_ns": dict(med), "p10_ns": dict(med), "p90_ns": dict(med), "paired_ratio": json.loads(json.dumps(pr)),
             "bad_durations": {}}
    return {"T": t, "rounds": 1000, "clean_rounds": 1000, "clock": "VALID", "median_ns": med, "p10_ns": dict(med),
            "p90_ns": dict(med), "paired_ratio": pr, "bad_durations": {}, "all_rounds": every, "gate": good_gate()}


def write_nsys_stats(sd: Path, sizes, local: bool = False, reps: int = 30, arms=ALL_ARMS):
    """The three `nsys stats` CSVs as the launcher writes them (column names as nsys 2026.x prints them): every planned
    range, FastMoe arms with the WGS kernel (local: the stub's) once per replay, stock with Marlin twice per replay."""
    import csv
    cand = STUB_KERNEL if local else CAND_KERNEL
    fast = [a for a in arms if a != "stock"]
    kern_sum = [("Time (%)", "Total Time (ns)", "Instances", "Avg (ns)", "Med (ns)", "Min (ns)", "Max (ns)", "StdDev (ns)", "Name"),
                ("60.0", "200000", str(2 * reps * len(sizes)), "1", "1", "1", "1", "0", STOCK_KERNEL),
                ("40.0", "90000", str(reps * len(sizes) * len(fast)), "1", "1", "1", "1", "0", cand)]
    proj = [("Range", "Style", "Total Proj Time (ns)", "Total Range Time (ns)", "Range Instances", "Proj Avg (ns)", "Proj Med (ns)",
             "Proj Min (ns)", "Proj Max (ns)", "Proj StdDev (ns)", "Total GPU Ops", "Avg GPU Ops", "Avg Range Lvl", "Avg Num Child")]
    proj += [(f":m0q/{a}/T{t}", "PushPop", "1000", "1000", str(reps), "1", "1", "1", "1", "0", str(reps), "1.0", "0.0", "0.0")
             for t in sizes for a in arms]
    kern = [("NVTX Range", "Style", "PID", "TID", "NVTX Inst", "Kern Inst", "Total Time (ns)", "Avg (ns)", "Med (ns)", "Min (ns)",
             "Max (ns)", "StdDev (ns)", "Kernel Name")]
    for t in sizes:
        for a in fast:
            kern.append((f":m0q/{a}/T{t}", "PushPop", "1", "1", str(reps), str(reps), "90000", "3000", "3000", "3000", "3000", "0", cand))
        if "stock" in arms:
            kern.append((f":m0q/stock/T{t}", "PushPop", "1", "1", str(reps), str(2 * reps), "200000", "3333", "3333", "3333", "3333",
                         "0", STOCK_KERNEL))
            kern.append((f":m0q/stock/T{t}", "PushPop", "1", "1", str(reps), str(reps), "9000", "300", "300", "300", "300", "0",
                         "fused_post_expert_norm_weighted_sum_kernel"))
    for name, rows in (("cuda_gpu_kern_sum", kern_sum), ("nvtx_gpu_proj_sum", proj), ("nvtx_kern_sum", kern)):
        with (sd / f"stats_{name}.csv").open("w", newline="") as f:
            csv.writer(f).writerows(rows)


def edit_json(stage_dir: str, name: str, fn):
    def m(root):
        p = root / stage_dir / "run" / f"stage_{name}.json"
        d = json.loads(p.read_text())
        fn(d)
        p.write_text(json.dumps(d))
    return m


def edit_csv(rel: str, fn):
    """Mutate one nsys stats CSV of the fake tree: fn(list of row dicts) -> list of row dicts."""
    import csv

    def m(root):
        p = root / "04b_nsys" / rel
        with p.open(newline="") as f:
            rows = list(csv.DictReader(f))
        cols = list(rows[0].keys()) if rows else []
        rows = fn(rows)
        with p.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)
    return m


def edit_env(**kv):
    """Mutate the fake tree's batch_env.txt (key=value lines)."""
    def m(root):
        p = root / "batch_env.txt"
        lines = dict(ln.split("=", 1) for ln in p.read_text().splitlines() if "=" in ln)
        lines.update(kv)
        p.write_text("".join(f"{k}={v}\n" for k, v in lines.items()))
    return m


def run_summary(box, root) -> tuple:
    """The summary through main(), as the launcher runs it: (exit code, QUALIFICATION word). Round 13: a frozen driver
    reads the tree in its own naming (legacy_tree)."""
    import contextlib
    import io
    if is_legacy(box):
        root = legacy_tree(root)
    buf = io.StringIO()
    sys.argv = ["m0_box.py", "summary", "--results", str(root)]
    with contextlib.redirect_stdout(buf):
        rc = box.main()
    hits = re.findall(r"M0QUAL QUALIFICATION (\w+)", buf.getvalue())   # round 10: a local run carries a label after the word
    return rc, (hits[-1] if hits else "?")


def nsyscheck(box, sd: Path) -> int:
    import contextlib
    import io
    sys.argv = ["m0_box.py", "nsyscheck", "--results", str(sd)]
    with contextlib.redirect_stdout(io.StringIO()):
        return box.main()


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
        ("partial request (stages 1,2) clean", edit_env(stages="1,2"), 0, "PARTIAL"),
    ]
    if r6:
        cases += [
            ("timing per-round clock rule INVALID", set_json("04_timing", "timing", clock_rule={"verdict": "INVALID", "why": ["T8"]}),
             1, "FAIL"),
            ("timing JSON without a clock rule", set_json("04_timing", "timing", clock_rule=None), 1, "FAIL"),
            ("timing shapes miss serving T256 (R-S B-R6-2, summary re-check)",
             set_json("04_timing", "timing", shapes=[good_shape(t) for t in (8, 32, 128)]), 1, "FAIL"),
            ("timing shapes duplicate T8", set_json("04_timing", "timing", shapes=[good_shape(t) for t in (8, 8, 32, 128, 256)]), 1, "FAIL"),
            ("timing T32 with too few clean rounds (499 of 1000)", set_json("04_timing", "timing", shapes=[
                {**good_shape(t), "clean_rounds": 499 if t == 32 else 1000} for t in (8, 32, 128, 256)]), 1, "FAIL"),
        ]
    if MODE == "current":  # round 9 (B-R8-1 summary side, B-R8-2 record, nsys content); each must-FAIL is one defect

        def shape_edit(t, fn):
            def f(d):
                for sh in d["shapes"]:
                    if sh["T"] == t:
                        fn(sh)
            return edit_json("04_timing", "timing", f)

        def nsys_rows(fn):
            return edit_csv("stats_nvtx_kern_sum.csv", fn)

        def no_cand_kernel(rows):
            out = []
            for r in rows:
                if r["NVTX Range"] == ":m0q/m0d/T32":
                    r = {**r, "Kernel Name": STOCK_KERNEL}   # the candidate's range ran stock Marlin: a fallback
                out.append(r)
            return out
        cases += [
            ("[r9] timing: every serving T clock-valid but NO medians or ratios (Kimi B-R8-1 reproduction 4)",
             set_json("04_timing", "timing", shapes=[{"T": t, "rounds": 1000, "clean_rounds": 1000, "clock": "VALID"}
                                                     for t in (8, 32, 128, 256)]), 1, "FAIL"),
            ("[r9] timing: no m0d/stock ratio at T128 only (clean and all rounds)",
             shape_edit(128, lambda sh: (sh["paired_ratio"].clear(), sh["all_rounds"]["paired_ratio"].clear())), 1, "FAIL"),
            ("[r9] timing: no m0d/stock ratio at T128 in the clean rounds only",
             shape_edit(128, lambda sh: sh["paired_ratio"].clear()), 1, "FAIL"),
            ("[r9] timing: stock median 0 at T32", shape_edit(32, lambda sh: sh["median_ns"].update(stock=0.0)), 1, "FAIL"),
            ("[r9] timing: stock median negative at T8", shape_edit(8, lambda sh: sh["median_ns"].update(stock=-5.0)), 1, "FAIL"),
            ("[r9] timing: stock median missing at T256", shape_edit(256, lambda sh: sh["median_ns"].pop("stock")), 1, "FAIL"),
            ("[r9] timing: m0d median NaN at T8 (all rounds)",
             shape_edit(8, lambda sh: sh["all_rounds"]["median_ns"].update(m0d=float("nan"))), 1, "FAIL"),
            ("[r9] timing: recorded bad stock durations at T32",
             shape_edit(32, lambda sh: sh["all_rounds"]["bad_durations"].update(stock="3 of 1000 durations not finite positive")), 1, "FAIL"),
            ("[r9] timing: m0d/stock ratio p10 zero at T8",
             shape_edit(8, lambda sh: sh["paired_ratio"]["m0d/stock"].update(p10=0.0)), 1, "FAIL"),
            ("[r9] timing: no gate evidence at T8", shape_edit(8, lambda sh: sh.update(gate={})), 1, "FAIL"),
            ("[r9] timing: NaN stock captured at T32 (recorded stock:vs_cand NaN)",
             shape_edit(32, lambda sh: sh["gate"].update({"stock:vs_cand": float("nan")})), 1, "FAIL"),
            ("[r9] timing: stock 2e-3 from m0d at T128 (above the 1.5e-3 floor)",
             shape_edit(128, lambda sh: sh["gate"].update({"stock:vs_cand": 2e-3})), 1, "FAIL"),
            ("[r9] timing: stock bit share 0.85 vs the oracle at T256",
             shape_edit(256, lambda sh: sh["gate"].update({"stock:vs_oracle_bit": 0.85})), 1, "FAIL"),
            ("[r9] timing: m0d 1.3e-3 from its oracle at T8", shape_edit(8, lambda sh: sh["gate"].update({"m0d:oracle": 1.3e-3})), 1, "FAIL"),
            ("[r9] timing: no pooled small-T record", edit_json("04_timing", "timing", lambda d: d.pop("small_t_gate")), 1, "FAIL"),
            ("[r9] timing: pooled small-T record with m0d at 1.1e-3",
             edit_json("04_timing", "timing", lambda d: d["small_t_gate"]["arms"]["m0d"].update(pooled=1.1e-3)), 1, "FAIL"),
            ("[r9] timing: pooled small-T record over 20 rows", edit_json("04_timing", "timing",
                                                                         lambda d: d["small_t_gate"]["arms"]["m0d"].update(rows=20)), 1, "FAIL"),
            ("[r9] nsys: an EMPTY report (0 bytes)", lambda r: (r / "04b_nsys/m0qual.nsys-rep").write_bytes(b""), 1, "FAIL"),
            ("[r9] nsys: empty stats CSVs (MEASURED outcome of an older nsys on a newer report)",
             lambda r: [(r / f"04b_nsys/stats_{n}.csv").write_text("") for n in ("cuda_gpu_kern_sum", "nvtx_gpu_proj_sum", "nvtx_kern_sum")],
             1, "FAIL"),
            ("[r9] nsys: only the per-range kernel summary empty", lambda r: (r / "04b_nsys/stats_nvtx_kern_sum.csv").write_text(""), 1, "FAIL"),
            ("[r9] nsys: the m0d T32 range holds stock Marlin and no WGS kernel (a fallback)", nsys_rows(no_cand_kernel), 1, "FAIL"),
            ("[r9] nsys: no stock range at T256", nsys_rows(lambda rows: [r for r in rows if r["NVTX Range"] != ":m0q/stock/T256"]),
             1, "FAIL"),
            ("[r9] nsys: m0d T8 range replayed 29 of 30 times",
             nsys_rows(lambda rows: [{**r, "NVTX Inst": "29"} if r["NVTX Range"] == ":m0q/m0d/T8" else r for r in rows]), 1, "FAIL"),
            ("[r9] nsys: stock left unprofiled at T8 (ranges record)",
             edit_json("04b_nsys", "nsys", lambda d: d["ranges"][0].update(arms=["m0", "m0b", "m0d"])), 1, "FAIL"),
            ("[r9] nsys: gate evidence missing at T32", edit_json("04b_nsys", "nsys", lambda d: d["gates"][1].pop("stock:vs_oracle")),
             1, "FAIL"),
            ("[r9] nsys: no pooled small-T record", edit_json("04b_nsys", "nsys", lambda d: d.pop("small_t_gate")), 1, "FAIL"),
            ("[r9] nsys: the launcher's content check failed",
             lambda r: (r / "04b_nsys/nsys_check.json").write_text(json.dumps({"ok": False, "problems": ["x"]})), 1, "FAIL"),
            ("[r9] nsys: no launcher content check", lambda r: (r / "04b_nsys/nsys_check.json").unlink(), 1, "FAIL"),
        ]
    for name, mutate, want_rc, want_q in cases:
        rc, qual = run_summary(box, fake_results(mutate))
        check(f"summary: {name} -> exit {want_rc}, QUALIFICATION {want_q}", rc == want_rc and qual == want_q, f"(got {rc}, {qual})")
    if MODE == "current":  # round 9: the local tree (stub candidate, T 8 / 32) needs the same evidence
        for name, mutate, want_rc, want_q in (
                ("[r9] local clean (stub candidate values beyond the box bounds are not gated locally)",
                 edit_json("04_timing", "timing", lambda d: [sh["gate"].update({"m0d:oracle": 3.0, "stock:vs_cand": 3.0}) for sh in d["shapes"]]),
                 0, "PASS"),
                ("[r9] local: no clean-round medians or ratios, all rounds complete (the real local case: a consumer card has "
                 "no clean rounds)", edit_json("04_timing", "timing", lambda d: [sh.update(median_ns={}, paired_ratio={}, clean_rounds=0)
                                                                                for sh in d["shapes"]]), 0, "PASS"),
                ("[r9] local: no all-round m0d/stock ratio at T32", edit_json("04_timing", "timing", lambda d: [
                    sh["all_rounds"]["paired_ratio"].clear() for sh in d["shapes"] if sh["T"] == 32]), 1, "FAIL"),
                ("[r9] local: shapes without medians or ratios", set_json("04_timing", "timing", shapes=[
                    {"T": t, "rounds": 30, "clean_rounds": 30, "clock": "VALID"} for t in (8, 32)]), 1, "FAIL"),
                ("[r9] local: no timing shapes at all", set_json("04_timing", "timing", shapes=[]), 1, "FAIL"),
                ("[r9] local: stock 2e-3 from its oracle (real stock vs the real oracle is gated locally too)",
                 edit_json("04_timing", "timing", lambda d: d["shapes"][0]["gate"].update({"stock:vs_oracle": 2e-3})), 1, "FAIL"),
                ("[r9] local: the m0d range holds stock Marlin", edit_csv("stats_nvtx_kern_sum.csv", lambda rows: [
                    {**r, "Kernel Name": STOCK_KERNEL} if r["NVTX Range"] == ":m0q/m0d/T8" else r for r in rows]), 1, "FAIL")):
            rc, qual = run_summary(box, fake_results(mutate, local=True))
            check(f"summary: {name} -> exit {want_rc}, QUALIFICATION {want_q}", rc == want_rc and qual == want_q, f"(got {rc}, {qual})")
        root = fake_results()
        rc = nsyscheck(box, root / "04b_nsys")
        d = json.loads((root / "04b_nsys/nsys_check.json").read_text())
        check("[r9] nsyscheck on the clean nsys stage -> exit 0, ok, 36 planned ranges (round 13: 4 T x 9 arms, + the M0c control)",
              rc == 0 and d["ok"] is True and len(d["ranges"]) == 36, f"(rc {rc}, {d['problems'][:2]})")
        (root / "04b_nsys/m0qual.nsys-rep").write_bytes(b"")
        rc = nsyscheck(box, root / "04b_nsys")
        d = json.loads((root / "04b_nsys/nsys_check.json").read_text())
        check("[r9] nsyscheck on an empty report -> exit 1, not ok", rc == 1 and d["ok"] is False, f"(rc {rc}, {d['problems'][:2]})")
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
                   build_arms=lambda w, norm, lo, res: {a: (a, None, None, None) for a in ALL_ARMS},
                   gate_captured=lambda *a, **k: {}, admit_small_t=lambda *a, **k: good_small_t())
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
    c = {"variant": "m0d", "config": "default", "kind": "board", "lo": 96, "case": "T8", "T": 8, "class": "std", "nonfinite": 0,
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
    prep = [{"variant": "m0d", "config": "default", "kind": "board@96", "path_ok": True}]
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
    ns = {"stock": [100.0, 100.0, 200.0], "m0d": [50.0, 50.0, 50.0]}
    st, al = box.timing_stats(ns, [True, True, False]), box.timing_stats(ns)
    check("timing stats: clean-round medians drop the dirty round; all-round stats kept",
          st["median_ns"]["stock"] == 100.0 and st["paired_ratio"]["m0d/stock"]["median"] == 0.5 and al["n"] == 3)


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
                   gate_captured=lambda *a, **k: good_gate(), admit_small_t=lambda *a, **k: good_small_t(),
                   serving_input=lambda *a, **k: (None, None, None),
                   build_arms=lambda w, norm, lo, res: {a: (a, None, None, None) for a in ALL_ARMS})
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


H = 64


def ref_rows(t: int, salt: int = 0):
    """A deterministic FP64 (t, H) reference: the oracle of the stubbed arms at T = t."""
    g = realtorch.Generator().manual_seed(7919 * t + salt)
    return realtorch.randn((t, H), generator=g, dtype=realtorch.float64)


def perturb(ref, errs, frac: float = 0.05):
    """ref with row r's first ceil(frac x H) columns scaled so that row r's rel L2 error is exactly errs[r]; every other
    element stays bit-identical (bit-identical share 1 - frac, like a correct kernel's BF16 output vs stock)."""
    out = ref.clone()
    m = max(1, math.ceil(frac * ref.shape[1]))
    for r, e in enumerate(errs):
        if e:
            out[r, :m] *= 1.0 + e * float(ref[r].norm()) / float(ref[r, :m].norm())
    return out


def row_errs(t: int, spec):
    """None: every row 5e-4; a float: row 0 at it, the rest 5e-4; (e,): every row at e."""
    if spec is None:
        return [5e-4] * t
    if isinstance(spec, tuple):
        return [spec[0]] * t
    return [spec] + [5e-4] * (t - 1)


def bit_equal64(a, b) -> float:
    """The box's bit_equal on the FP64 fixture tensors (it requires BF16 on the box)."""
    if a.shape != b.shape or a.numel() == 0:
        return math.nan
    return float((a == b).double().mean())


MODNS = types.SimpleNamespace(_ROW_TOL=5.2e-3, _SELFTEST_TOL=1.2e-3, _POOLED_SMALL_TOL=1.0e-3)


def fixture_gate_captured():
    box = load_box()
    box.bit_equal = bit_equal64

    def run_gate(t_rows, errs, names=("stock", "m0", "m0b", "m0d"), stock=None, outs_edit=None, row0_scale=None):
        ref = ref_rows(t_rows)
        if row0_scale:
            ref[0] *= row0_scale   # a low-norm row: its own error barely moves the batch aggregate
        outs = {"stock": stock(ref) if stock else ref.clone()}
        arms = {"stock": ("stock", None, None, None)}
        for n in names[1:]:
            outs[n] = perturb(ref, row_errs(t_rows, errs.get(n)))
            arms[n] = (n if n in box.CONTROLS else box.CAND, None, MODNS, (None, None))
        if outs_edit:
            outs_edit(outs)
        box.oracle = lambda mod, layer, fast, x, ids, tw: ref
        res, nm = {}, list(names)
        try:
            gate = box.gate_captured(arms, nm, outs, None, None, None, t_rows, res)
            return "OK", nm, {**res, "gate": gate}
        except RuntimeError as exc:
            return "INVALID", nm, {"error": str(exc)}
    st, nm, res = run_gate(1, {"m0b": 1.24e-3, "m0d": 1.24e-3})
    check("pre-timing gate: the round-7 failure (M0b and M0c at 1.24e-3 on one T = 1 row) -> OK, every arm kept",
          st == "OK" and nm == ["stock", "m0", "m0b", "m0d"], f"({st}, {nm})")
    st, nm, res = run_gate(1, {"m0b": 1e-2})
    check("pre-timing gate: a CONTROL with a 1e-2 row at T = 1 -> UNAVAILABLE (removed), the candidate kept",
          st == "OK" and nm == ["stock", "m0", "m0d"] and "m0b" in res.get("unavailable_arms", {}), f"({st}, {nm}, {str(res)[:80]})")
    st, nm, res = run_gate(1, {"m0d": 1e-2})
    check("pre-timing gate: the CANDIDATE with a 1e-2 row at T = 1 -> INVALID", st == "INVALID" and "[path] gate" in res["error"],
          str(res)[:120])
    st, nm, res = run_gate(8, {"m0d": (1.3e-3,)})
    check("pre-timing gate: the candidate's T = 8 batch above 1.2e-3 -> INVALID (batch bound from 8 rows on)",
          st == "INVALID", str(res)[:120])
    st, nm, res = run_gate(8, {"m0": (1.3e-3,)})
    check("pre-timing gate: a control's T = 8 batch above 1.2e-3 -> UNAVAILABLE", st == "OK" and nm == ["stock", "m0b", "m0d"],
          f"({nm})")
    # round 9
    st, nm, res = run_gate(8, {})
    g = res.get("gate", {})
    check("[r9] gate: clean T = 8 -> OK with the stock evidence recorded (vs m0d 5e-4-level, bit share 0.95, vs oracle 0, bit 1)",
          st == "OK" and all(k in g for k in box.STOCK_EVIDENCE + ("m0d:oracle", "m0d:oracle_row")) and g["stock:vs_oracle"] == 0.0
          and g["stock:vs_oracle_bit"] == 1.0
          and 0.9 < g["stock:vs_cand_bit"] < 1.0, f"({st}, {({k: round(v, 5) for k, v in g.items() if k.startswith('stock')})})")
    st, nm, res = run_gate(8, {"m0d": 6e-3}, row0_scale=0.05)
    batch = float(re.search(r"batch ([0-9.e+-]+)", res.get("error", "batch nan")).group(1))
    check("[r10] gate: the candidate with one 6e-3 row at T = 8, its batch 5e-4 (a low-norm row; Sol r9: the r9 fixture's batch "
          "was 2.06e-3) -> INVALID on the row bound alone (as the module's _gate)",
          st == "INVALID" and "worst row 6.00e-03" in res.get("error", "") and batch < 1.2e-3, str(res)[:140])
    st, nm, res = run_gate(8, {"m0d": 5.1e-3}, row0_scale=0.05)
    check("[r10] gate: the same with the row at 5.1e-3 (within 5.2e-3) -> OK", st == "OK", str(res)[:120])

    def nan_at(v):
        def f(ref):
            o = ref.clone()
            o[0, 3] = v
            return o
        return f
    for tag, t_rows, stock in (("one NaN", 8, nan_at(float("nan"))), ("one +Inf", 32, nan_at(float("inf"))),
                               ("one NaN at T = 1", 1, nan_at(float("nan"))),
                               ("all zeros (a gross finite error)", 8, lambda ref: realtorch.zeros_like(ref)),
                               ("all zeros at T = 1", 1, lambda ref: realtorch.zeros_like(ref)),
                               ("one row short", 8, lambda ref: ref[:-1].clone()),
                               ("every row 1.6e-3 off (beyond the 1.5e-3 batch floor)", 8, lambda ref: perturb(ref, [1.6e-3] * 8)),
                               ("one row 8e-3 off (beyond the 7.5e-3 row floor)", 32, lambda ref: perturb(ref, [8e-3] + [0.0] * 31)),
                               ("15 % of elements 1e-5 off (bit share 0.84 < 0.90)", 8, lambda ref: perturb(ref, [1e-5] * 8, frac=0.15))):
        st, nm, res = run_gate(t_rows, {}, stock=stock)
        check(f"[r9] gate: stock with {tag} -> INVALID ([path] gate naming stock)",
              st == "INVALID" and "[path] gate: stock" in res.get("error", ""), str(res)[:150])
    st, nm, res = run_gate(8, {}, outs_edit=lambda o: o["m0d"].__setitem__((2, 5), float("nan")))
    check("[r9] gate: a NaN in the candidate's output -> INVALID", st == "INVALID" and "non-finite" in res.get("error", ""), str(res)[:120])
    st, nm, res = run_gate(8, {}, outs_edit=lambda o: o["m0b"].__setitem__((2, 5), float("nan")))
    check("[r9] gate: a NaN in a control's output -> UNAVAILABLE", st == "OK" and nm == ["stock", "m0", "m0d"], f"({st}, {nm})")


class StubReader:
    expected, expected_source = 1980, "stub"

    def read(self):
        return time.monotonic(), 1980, 0

    def info(self):
        return {"stub": True}


def stage_harness(box, *, errs=None, small_errs=None, stock=None, durations=None, arms=FAST_ARMS):
    """The REAL timing / nsys stages on inert CUDA: per (arm, T) captured outputs perturbed from ref_rows(T) (errs: arm ->
    row_errs spec at T >= 8, small_errs at T < 8 (default errs)); stock(ref, t) -> the stock output (default ref);
    durations(arm, t) -> ns (default m0d 9000, others 10000); a stub NVML reader on its expected clock."""
    errs = errs or {}
    small = errs if small_errs is None else small_errs
    box.bit_equal = bit_equal64
    if is_legacy(box):   # round 13: the frozen driver's own arm names (its candidate M0c, no M0c control)
        arms = tuple(a for a in box.ARMS if a != "stock")
        errs, small = to_legacy(errs), to_legacy(small)
        if durations is not None:
            durations = (lambda f: (lambda a, t: f(a.replace("m0c", "m0d"), t)))(durations)

    def capture(fn, sx, sids, stw, stream=None):
        t = sx.shape[0]
        ref = ref_rows(t)
        if fn == "stock":
            out = stock(ref, t) if stock else ref.clone()
        else:
            out = perturb(ref, row_errs(t, (small if t < 8 else errs).get(fn)))
        return types.SimpleNamespace(arm=fn, t=t, replay=lambda: None), out

    def time_graph(g):
        return durations(g.arm, g.t) if durations else (9000.0 if g.arm == box.CAND else 10000.0)

    sys.modules["replica_core"] = types.SimpleNamespace(Timer=lambda **k: types.SimpleNamespace(
        overhead=lambda: {}, time_graph=time_graph, flush=lambda: None))
    table = {"stock": ("stock", "stock", None, None)}
    for n in arms:
        table[n] = (n if n in box.CONTROLS else box.CAND, n, MODNS, (None, None))
    patches = dict(env_check=lambda: {}, publish_config=lambda **k: {}, layer_weights=lambda *a, **k: {"post_norm_w": None},
                   make_norm=lambda *a, **k: None, capture=capture, ClockReader=StubReader,
                   serving_input=lambda t, offset, seed, dist="normal": (realtorch.zeros(t, 4), None, None),
                   oracle=lambda mod, layer, fast, x, ids, tw: ref_rows(x.shape[0]),
                   build_arms=lambda w, norm, lo, res: dict(table))
    for k, v in patches.items():
        setattr(box, k, v)


def run_stage(box, stage: str, sizes: str) -> tuple:
    """(exit code, stage JSON) of the real stage through main()."""
    import contextlib
    import io
    out = Path(tempfile.mkdtemp(prefix=f"m0fix_{stage}_")) / "run"
    sys.argv = ["m0_box.py", stage, "--out", str(out), "--sizes", sizes, "--rounds", "30", "--rounds-other", "10",
                "--prefill-rounds", "0", "--nsys-reps", "2"]
    saved = sys.modules.get("torch")
    sys.modules["torch"] = fake_torch()
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            rc = box.main()
    finally:
        sys.modules["torch"] = saved
    return rc, json.loads((out / f"stage_{stage}.json").read_text())


SERVING = "8,32,128,256"


def ratio_ts(d) -> list:
    cand = "m0d" if "m0d" in (d.get("arms") or ["m0d"]) else "m0c"   # round 13: a frozen driver's candidate was m0c
    return sorted(sh["T"] for sh in d.get("shapes", []) if f"{cand}/stock" in (sh.get("paired_ratio") or {}))


def fixture_timing_control_unavailable():
    """The real stage_timing: an M0b control failing its pre-timing gate is UNAVAILABLE; M0c vs stock is still timed and
    the stage REPORTs; the record keeps the clock info when a candidate failure makes it INVALID."""
    for name, errs, want_rc, want in (("M0b control fails its gate -> UNAVAILABLE, M0c vs stock still timed, REPORT",
                                       {"m0b": 1e-2}, 0, "REPORT"),
                                      ("the candidate fails its gate -> INVALID, exit 3, clock info kept in the record",
                                       {"m0d": 1e-2}, 3, "INVALID")):
        box = load_box()
        stage_harness(box, errs=errs, small_errs={})
        rc, d = run_stage(box, "timing", SERVING)
        if want == "REPORT":
            pairs = {k for sh in d.get("shapes", []) for k in sh.get("paired_ratio", {})}
            ok = rc == 0 and d["verdict"] == "REPORT" and "m0b" in d.get("unavailable_arms", {}) and "m0d/stock" in pairs \
                and "m0b/stock" not in pairs
        else:
            ok = rc == 3 and d["verdict"] == "INVALID" and d.get("gpu_clock_info", {}).get("expected_sm_mhz") == 1980
        check(f"timing stage: {name}", ok, f"(rc {rc}, verdict {d['verdict']}, unavailable {list(d.get('unavailable_arms', {}))}, "
                                         f"clock info kept {'gpu_clock_info' in d}, {str(d.get('why') or d.get('error'))[:100]})")


def fixture_r9_stock_and_durations():
    """Round 9 (B-R8-1): the real timing and nsys stages fail closed on the mandatory stock capture and on durations;
    reviewed_r8's driver REPORTs the same inputs (the defect)."""
    r8 = M0 / "reviewed_r8/box/m0_box.py"
    box = load_box()
    stage_harness(box)
    rc, d = run_stage(box, "timing", SERVING)
    check("[r9] timing: clean positive control -> REPORT, exit 0, an m0d/stock ratio at every serving T, no evidence problem",
          rc == 0 and d["verdict"] == "REPORT" and ratio_ts(d) == [8, 32, 128, 256] and not d["timing_evidence"]["problems"]
          and d["small_t_gate"]["arms"]["m0d"]["rows"] == 28, f"(rc {rc}, {d['verdict']}, ratios at {ratio_ts(d)}, {str(d.get('why'))[:100]})")
    rc, d = run_stage(box, "nsys", SERVING)
    check("[r9] nsys: clean positive control -> REPORT, exit 0, gates and the small-T record kept",
          rc == 0 and d["verdict"] == "REPORT" and len(d["gates"]) == 4 and d["small_t_gate"]["stock"]["rows"] == 28,
          f"(rc {rc}, {d['verdict']}, {str(d.get('error'))[:100]})")

    def nan_stock(at_t, v=float("nan")):
        def f(ref, t):
            o = ref.clone()
            if t == at_t:
                o[0, 0] = v
            return o
        return f
    for tag, stage, stock in (("NaN stock at T32", "timing", nan_stock(32)), ("+Inf stock at T128", "timing", nan_stock(128, float("inf"))),
                              ("all-zero stock at T8", "timing", lambda ref, t: realtorch.zeros_like(ref) if t == 8 else ref.clone()),
                              ("NaN stock at T3 (the small-T admission)", "timing", nan_stock(3)),
                              ("NaN stock at T8", "nsys", nan_stock(8)), ("all-zero stock at T256", "nsys",
                                                                          lambda ref, t: realtorch.zeros_like(ref) if t == 256 else ref.clone())):
        box = load_box()
        stage_harness(box, stock=stock)
        rc, d = run_stage(box, stage, SERVING)
        line = f"(rc {rc}, {d['verdict']}, {str(d.get('error'))[:110]})"
        ok = rc == 3 and d["verdict"] == "INVALID" and "[path] gate: stock" in str(d.get("error"))
        if tag.startswith("NaN stock at T32") or tag.startswith("NaN stock at T8"):
            old = load_box_path(r8)
            stage_harness(old, stock=stock)
            orc, od = run_stage(old, stage, SERVING)
            line += f" | reviewed_r8: rc {orc}, {od['verdict']}"
            ok = ok and orc == 0 and od["verdict"] == "REPORT"
        check(f"[r9] {stage}: {tag} -> INVALID, exit 3", ok, line)

    def dur(stock=None, cand=None, at=None):
        def f(arm, t):
            if at is not None and t != at:
                return 9000.0 if arm == "m0d" else 10000.0
            if arm == "stock" and stock is not None:
                return stock
            if arm == "m0d" and cand is not None:
                return cand
            return 9000.0 if arm == "m0d" else 10000.0
        return f
    for tag, fn, r8_report in (("stock durations all zero", dur(stock=0.0), True), ("stock durations negative", dur(stock=-10.0), False),
                               ("stock durations NaN", dur(stock=float("nan")), False), ("stock durations missing (None)", lambda arm, t: None if arm == "stock" else 9000.0, False),
                               ("stock duration zero at T128 only (no m0d/stock ratio for one serving T)", dur(stock=0.0, at=128), True),
                               ("m0d durations zero", dur(cand=0.0), False)):
        box = load_box()
        stage_harness(box, durations=fn)
        rc, d = run_stage(box, "timing", SERVING)
        line = f"(rc {rc}, {d['verdict']}, ratios at {ratio_ts(d)}, {str(d.get('why'))[:120]})"
        ok = rc == 3 and d["verdict"] == "INVALID"
        if r8_report:
            old = load_box_path(r8)
            stage_harness(old, durations=fn)
            orc, od = run_stage(old, "timing", SERVING)
            line += f" | reviewed_r8: rc {orc}, {od['verdict']}, ratios at {ratio_ts(od)}"
            ok = ok and orc == 0 and od["verdict"] == "REPORT"
        check(f"[r9] timing: {tag} -> INVALID, exit 3", ok, line)


def fixture_r9_small_t_pool():
    """Round 9 (Kimi B-R8-2): the pooled small-T rule before timing, as the module's _self_test."""
    r8 = M0 / "reviewed_r8/box/m0_box.py"
    for tag, small, want in (("every candidate row at 1.1e-3 on T = 1..7 (each row within 5.2e-3; pooled 1.1e-3 > 1.0e-3)",
                              {"m0d": (1.1e-3,)}, "INVALID"),
                             ("every m0d_aa (candidate A/A arm) row at 1.1e-3", {"m0d_aa": (1.1e-3,)}, "INVALID"),
                             ("every M0b control row at 1.1e-3", {"m0b": (1.1e-3,)}, "UNAVAILABLE"),
                             ("the observed 1.24e-3 on row 0 of EVERY T = 1..7 batch (m0b, m0d: 7 of 28 rows, stronger than the one "
                              "observed T = 1 row; pooled 7.8e-4)", {"m0b": 1.24e-3, "m0d": 1.24e-3}, "REPORT")):
        box = load_box()
        stage_harness(box, small_errs=small)
        rc, d = run_stage(box, "timing", "1,4," + SERVING)
        line = f"(rc {rc}, {d['verdict']}, unavailable {list(d.get('unavailable_arms', {}))}, {str(d.get('error') or d.get('why'))[:120]})"
        if want == "INVALID":
            ok = rc == 3 and d["verdict"] == "INVALID" and "pooled" in str(d.get("error"))
            if "candidate row" in tag:
                old = load_box_path(r8)
                stage_harness(old, small_errs=small)
                orc, od = run_stage(old, "timing", "1,4," + SERVING)
                line += f" | reviewed_r8 (timed T = 1 and 4): rc {orc}, {od['verdict']}"
                ok = ok and orc == 0 and od["verdict"] == "REPORT"
        elif want == "UNAVAILABLE":
            ok = rc == 0 and d["verdict"] == "REPORT" and "pooled" in d.get("unavailable_arms", {}).get("m0b", "") \
                and all("m0b" not in sh["median_ns"] for sh in d["shapes"])
        else:
            pool = d.get("small_t_gate", {}).get("arms", {}).get("m0d", {})
            ok = rc == 0 and d["verdict"] == "REPORT" and not d.get("unavailable_arms") and pool.get("rows") == 28 \
                and 4e-4 < pool.get("pooled", 0) < 1e-3
            line += f" pooled m0d {pool.get('pooled')}"
        check(f"[r9] timing pre-pass: {tag} -> {want}", ok, line)
    box = load_box()
    stage_harness(box, small_errs={"m0d": (1.1e-3,)})
    rc, d = run_stage(box, "nsys", SERVING)
    check("[r9] nsys pre-pass: every candidate small-T row at 1.1e-3 -> INVALID (nsys profiles no small T, admits arms as timing)",
          rc == 3 and d["verdict"] == "INVALID" and "pooled" in str(d.get("error")), f"(rc {rc}, {str(d.get('error'))[:100]})")


def fixture_r9_report_only():
    """Round 9, item 4 (report only) and the module mirror."""
    box = load_box()
    s = box.small_t_margin("T1:r1.0e-03 T2:r9.0e-04 T3:r8.0e-04 T4:r7.0e-04 T5:r6.0e-04 T6:r5.0e-04 T7:r2.6e-03 "
                           "T8:5.0e-04/r1.1e-03 T16:5.0e-04/r1.0e-03 T<8x28:6.5e-04 iso32:5e-04/r1e-03/e9e-04 empty:0")
    check("[r9] small-T margin parser: worst row T7 2.6e-3 (headroom x2.0), pooled 6.5e-4 over 28 rows (headroom x1.54)",
          s["ran"] and s["row_max"] == 2.6e-3 and s["row_max_T"] == 7 and s["row_headroom"] == 2.0 and s["pooled"] == 6.5e-4
          and s["pooled_rows"] == 28 and s["pooled_headroom"] == 1.54 and len(s["rows"]) == 7, str(s))
    s2 = box.small_t_margin("T16:5.0e-04/r1.0e-03 T128:6.0e-04/r2.0e-03 iso32:5e-04/r1e-03/e9e-04 iso128:5e-04/r1e-03/e9e-04 empty:0")
    s3 = box.small_t_margin(None)
    check("[r9] small-T margin parser: the short sweep and a missing self-test are recorded as not run",
          not s2["ran"] and "short sweep" in s2["note"] and not s3["ran"], f"({s2}, {s3})")
    rel = "overlay/python/sglang/srt/layers/moe/muse_spark_fast_moe.py"
    cur = load_module(M0 / "out_m0c" / rel, "m0c_fixture_r9")
    got, msg = selftest_with(cur, lambda n, r: 5e-4)
    s4 = box.small_t_margin(msg)
    check("[r9] small-T margin parser on the REAL M0c module self-test summary: 7 small-T rows, pooled over 28",
          got == "PASS" and s4["ran"] and len(s4["rows"]) == 7 and s4["pooled_rows"] == 28, f"({s4})")
    errs = []
    for v, path in (("m0", "out"), ("m0b", "out_m0b"), ("m0c", "out_m0c")):
        mod = load_module(M0 / path / rel, f"{v}_fixture_gates")
        try:
            box.module_gates_check(mod, v)
        except RuntimeError as exc:
            errs.append(str(exc))
    check("[r9] MODULE_GATES equals the self-test bounds of all three modules", not errs, str(errs)[:120])
    cur._POOLED_SMALL_TOL = 1.5e-3
    try:
        box.module_gates_check(cur, "m0c")
        ok = False
    except RuntimeError as exc:
        ok = "[path] gate" in str(exc)
    check("[r9] a module whose pooled bound differs from the box's mirror -> [path] gate", ok)


# ---------------------------------------------------------------------------------------------- 20-22. round 10 (Sol r9)
FAKE_SMI = """#!/usr/bin/env bash
case "$*" in
  *compute_cap*) [[ -n "{cc}" ]] && echo "{cc}" | tr ';' '\\n' || exit 6 ;;
  *mig.mode*) echo "{names}" | tr ';' '\\n' | sed 's/$/, Disabled, 143771 MiB/' ;;
  *--query-gpu=name*) echo "{names}" | tr ';' '\\n' ;;
  *) exit 0 ;;
esac
"""


def launcher(args, names, cc, env_local=None) -> tuple:
    """The real launcher with a fake nvidia-smi (name list / compute capabilities, ';'-separated) first on PATH."""
    d = Path(tempfile.mkdtemp(prefix="m0fix_smi_"))
    (d / "nvidia-smi").write_text(FAKE_SMI.format(names=names, cc=cc))
    (d / "nvidia-smi").chmod(0o755)
    env = {**os.environ, "PATH": f"{d}:{os.environ['PATH']}"}
    env.pop("M0_BOX_LOCAL", None)
    if env_local is not None:
        env["M0_BOX_LOCAL"] = env_local
    r = subprocess.run(["bash", str(M0 / "box/run_m0_qual.sh"), *args], capture_output=True, text=True, timeout=120, env=env)
    return r.returncode, r.stdout + r.stderr


def load_box_env(local: str = "", force: str = ""):
    """The box driver imported with M0_BOX_LOCAL / M0_BOX_FORCE_FAIL set (its import-time mode)."""
    saved = {k: os.environ.pop(k, None) for k in ("M0_BOX_LOCAL", "M0_BOX_FORCE_FAIL")}
    try:
        if local:
            os.environ["M0_BOX_LOCAL"] = local
        if force:
            os.environ["M0_BOX_FORCE_FAIL"] = force
        spec = importlib.util.spec_from_file_location("m0_box_fixture_env", BOX)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        for k, v in saved.items():
            os.environ.pop(k, None)
            if v is not None:
                os.environ[k] = v


H200 = [("NVIDIA H200", (9, 0))]
LOCAL_GPU = [("NVIDIA GeForce RTX 5070 Ti", (12, 0))]


def fixture_r10_mode():
    """Round 10 (Sol B-R9-1): local plumbing mode follows the detected hardware; on box hardware every entry refuses."""
    before = set((REPO / "h200/results").glob("m0qual_*"))
    for tag, args, names, cc, env_local, want_rc, needle in (
            ("--local on an H200 (cc 9.0), no --inject-fail, a REAL run (no --mode-check)", ["--local"], "NVIDIA H200", "9.0", None, 2,
             "REFUSED"),
            ("M0_BOX_LOCAL=1 inherited on an H200", ["--mode-check"], "NVIDIA H200", "9.0", "1", 2, "REFUSED"),
            ("--local --inject-fail timing on an H200", ["--local", "--inject-fail", "timing", "--mode-check"], "NVIDIA H200", "9.0", None,
             2, "REFUSED"),
            ("--local on an H100 whose compute capability nvidia-smi does not report", ["--local", "--mode-check"],
             "NVIDIA H100 80GB HBM3", "", None, 2, "REFUSED"),
            ("--local on a host with an RTX 5070 Ti AND an H200", ["--local", "--mode-check"], "NVIDIA GeForce RTX 5070 Ti;NVIDIA H200",
             "12.0;9.0", None, 2, "REFUSED"),
            ("--local on a host without a visible GPU", ["--local", "--mode-check"], "", "", None, 2, "REFUSED"),
            ("M0_BOX_LOCAL=true (neither 0 nor 1)", ["--mode-check"], "NVIDIA H200", "9.0", "true", 2, "must be 0 or 1"),
            ("positive control: --local on an RTX 5070 Ti (cc 12.0) -> local plumbing", ["--local", "--mode-check"],
             "NVIDIA GeForce RTX 5070 Ti", "12.0", None, 0, "mode: local plumbing"),
            ("positive control: the box command on an H200 -> box", ["--mode-check"], "NVIDIA H200", "9.0", None, 0, "mode: box")):
        rc, out = launcher(args, names, cc, env_local)
        check(f"[r10] launcher: {tag} -> exit {want_rc}", rc == want_rc and needle in out, f"(rc {rc}: {out.strip().splitlines()[-1][:120]})")
    check("[r10] launcher: no results directory allocated by any refused or mode-check run",
          set((REPO / "h200/results").glob("m0qual_*")) == before)
    # the Python stage entry (mode_gate, before the stage directory), for each local entry point
    for tag, ids, force, want in (("H200", H200, "", 2), ("H100 (sm_90)", [("NVIDIA H100 80GB HBM3", (9, 0))], "", 2),
                                  ("no visible GPU", [], "", 2), ("an RTX 5070 Ti and an H200", LOCAL_GPU + H200, "", 2),
                                  ("H200 with --inject-fail's hook", H200, "timing", 2)):
        box = load_box_env(local="1", force=force)
        box.gpu_identity = lambda ids=ids: list(ids)
        out = Path(tempfile.mkdtemp(prefix="m0fix_mode_")) / "run"
        sys.argv = ["m0_box.py", "timing", "--out", str(out)]
        try:
            box.main()
            rc = 0
        except SystemExit as exc:
            rc = exc.code
        check(f"[r10] stage entry with M0_BOX_LOCAL=1 on {tag} -> refused, exit {want}, before any stage directory",
              rc == want and not out.exists(), f"(rc {rc}, out exists {out.exists()})")
    box = load_box_env(force="timing")
    box.gpu_identity = lambda: list(H200)
    out = Path(tempfile.mkdtemp(prefix="m0fix_mode_")) / "run"
    sys.argv = ["m0_box.py", "timing", "--out", str(out)]
    try:
        box.main()
        rc = 0
    except SystemExit as exc:
        rc = exc.code
    check("[r10] stage entry with the failure hook in box mode -> refused, exit 2", rc == 2 and not out.exists(), f"(rc {rc})")
    box = load_box_env(local="1")
    box.gpu_identity = lambda: list(LOCAL_GPU)
    try:
        box.mode_gate("timing")
        ok = True
    except SystemExit:
        ok = False
    check("[r10] positive control: M0_BOX_LOCAL=1 on an RTX 5070 Ti passes the stage entry", ok)
    # env_check (inside every stage), independent of FORCE_FAIL
    box = load_box_env(local="1")
    ft = fake_torch()
    ft.cuda.get_device_capability = lambda *a: (9, 0)
    ft.cuda.get_device_name = lambda *a: "NVIDIA H200"
    saved = sys.modules.get("torch")
    sys.modules["torch"] = ft
    try:
        box.env_check()
        msg = "returned"
    except SystemExit as exc:
        msg = str(exc)
    finally:
        sys.modules["torch"] = saved
    check("[r10] env_check: M0_BOX_LOCAL=1 on an H200 with FORCE_FAIL empty -> refused (Sol's r9 probe accepted it)",
          "refused on box hardware" in msg, f"({msg[:100]})")
    # the stub and the opened bounds are unreachable on the box
    box = load_box()
    for tag, fn, modes in (("stub_install", lambda b: b.stub_install(types.SimpleNamespace()), ("box", "local-H200")),
                           ("stub_source", lambda b: b.stub_source("m0c"), ("box", "local-H200")),
                           ("the opened self-test bounds (tol)", lambda b: b.tol(MODNS, "_ROW_TOL"), ("local-H200",))):
        for mode in modes:
            b = load_box() if mode == "box" else load_box_env(local="1")
            b.gpu_identity = lambda: list(H200)
            try:
                fn(b)
                got = "reached"
            except RuntimeError as exc:
                got = str(exc)
            check(f"[r10] {tag} in {'box mode' if mode == 'box' else 'M0_BOX_LOCAL=1 on an H200'} -> refused ([path] gate)",
                  "[path] gate" in got, f"({got[:90]})")
    check("[r10] box mode: tol() returns the module's real bound (no opened bound)", box.tol(MODNS, "_ROW_TOL") == 5.2e-3)
    b = load_box_env(local="1")
    b.gpu_identity = lambda: list(LOCAL_GPU)
    src = b.stub_source("m0c")
    check("[r10] positive control: verified local plumbing mode reaches the stub source and opens the bounds",
          src.exists() and "out.zero_()" in src.read_text() and b.tol(MODNS, "_ROW_TOL") == math.inf, str(src))
    # the summary and nsyscheck: the recorded mode must match the recorded hardware
    box = load_box()
    for tag, mutate, local, want_rc, want_q in (
            ("local=1 recorded on an H200 (batch_env)", edit_env(gpu="NVIDIA H200, Disabled, 143771 MiB", gpu_all="NVIDIA H200", gpu_cc="9.0"),
             True, 1, "FAIL"),
            ("local=1 recorded with compute capability 9.0 only", edit_env(gpu_cc="9.0"), True, 1, "FAIL"),
            ("local=1 with a stage env on SM90", edit_json("02_numerics", "numerics", lambda d: d["env"].update(
                device="NVIDIA H200", capability=[9, 0])), True, 1, "FAIL"),
            ("Sol's r9 tree: H200 / local, INVALID clocks, no clean medians, candidate error 0.1",
             lambda r: (edit_env(gpu="NVIDIA H200, Disabled, 143771 MiB", gpu_all="NVIDIA H200", gpu_cc="9.0")(r),
                        edit_json("04_timing", "timing", lambda d: (d.update(clock_rule={"verdict": "INVALID", "why": ["x"]}), [
                            (sh.update(median_ns={}, paired_ratio={}, clean_rounds=0), sh["gate"].update({"m0d:oracle": 0.1}))
                            for sh in d["shapes"]]))(r)), True, 1, "FAIL"),
            ("local=0 with a stage env saying local", edit_json("03_soak", "soak", lambda d: d["env"].update(local=True)), False, 1, "FAIL"),
            ("local=0 with a stage env on an RTX 5070 Ti", edit_json("06_startup", "startup", lambda d: d["env"].update(
                device="NVIDIA GeForce RTX 5070 Ti", capability=[12, 0])), False, 1, "FAIL"),
            ("local=0 recorded on an RTX 5070 Ti (batch_env)", edit_env(gpu="NVIDIA GeForce RTX 5070 Ti, [N/A], 16303 MiB"), False, 1, "FAIL"),
            ("a PASS stage without its hardware record", edit_json("05_controls", "controls", lambda d: d.pop("env")), False, 1, "FAIL"),
            ("local=yes in batch_env", edit_env(local="yes"), False, 1, "FAIL"),
            ("positive control: the clean box tree", None, False, 0, "PASS"),
            ("positive control: the clean local tree (RTX 5070 Ti)", None, True, 0, "PASS")):
        import contextlib
        import io
        root = fake_results(mutate, local=local)
        buf = io.StringIO()
        sys.argv = ["m0_box.py", "summary", "--results", str(root)]
        with contextlib.redirect_stdout(buf):
            rc = box.main()
        q = re.findall(r"M0QUAL QUALIFICATION (\w+)(.*)", buf.getvalue())
        label = q[-1][1] if q else ""
        ok = rc == want_rc and q and q[-1][0] == want_q
        if tag.startswith("positive control: the clean local"):
            ok = ok and "LOCAL PLUMBING ONLY" in label and "LOCAL PLUMBING" in (root / "REPORT.md").read_text()
        if tag.startswith("positive control: the clean box"):
            ok = ok and "LOCAL" not in label
        check(f"[r10] summary: {tag} -> exit {want_rc}, QUALIFICATION {want_q}", ok, f"(rc {rc}, {q[-1] if q else '?'})")
    root = fake_results(edit_env(gpu="NVIDIA H200, Disabled, 143771 MiB", gpu_all="NVIDIA H200", gpu_cc="9.0"), local=True)
    rc9, q9 = run_summary(load_box_path(M0 / "reviewed_r9/box/m0_box.py"), root)
    rc10, q10 = run_summary(box, root)
    check("[r10] a local tree recorded on an H200: reviewed_r9's summary PASSes it (Sol B-R9-1), round 10's FAILs",
          rc9 == 0 and q9 == "PASS" and rc10 == 1 and q10 == "FAIL", f"(r9 {rc9} {q9}, r10 {rc10} {q10})")
    rc = nsyscheck(box, root / "04b_nsys")
    d = json.loads((root / "04b_nsys/nsys_check.json").read_text())
    check("[r10] nsyscheck: a local tree recorded on an H200 -> exit 1 (mode problem)", rc == 1 and any("mode:" in w for w in d["problems"]),
          str(d["problems"][:1])[:120])


def fixture_r10_nsys_inventory():
    """Round 10 (Sol B-R9-2): nsys covers exactly the plan; the summary and nsyscheck agree on every case."""
    box = load_box()
    rows = lambda fn: edit_csv("stats_nvtx_kern_sum.csv", fn)   # noqa: E731

    def marlin_in(arm, t=None):
        def fn(rs):
            out = []
            for r in rs:
                if r["NVTX Range"].lstrip(":").split("/")[1] == arm and (t is None or r["NVTX Range"].endswith(f"/T{t}")):
                    r = {**r, "Kernel Name": STOCK_KERNEL}
                out.append(r)
            return out
        return fn

    def drop(pred):
        return lambda rs: [r for r in rs if not pred(r["NVTX Range"].lstrip(":"))]

    def nsys_json(fn):
        return edit_json("04b_nsys", "nsys", fn)

    def wgs_in_stock_t32(rs):
        extra = [{**r, "NVTX Range": ":m0q/stock/T32"} for r in rs if r["NVTX Range"] == ":m0q/m0d/T32"]
        return rs + extra   # the copied rows carry the WGS kernel's name into the stock range

    def unavailable_m0b(keep_ranges=False, keep_rows=False):
        def m(root):
            def f(d):
                d["unavailable_arms"] = {"m0b": "pooled small-T gate (T<8): rel L2 2.00e-03 over 28 rows vs its oracle"}
                d["small_t_gate"]["arms"]["m0b"] = small_t_rows([2e-3] * 28)
                if not keep_ranges:
                    for r in d["ranges"]:
                        r["arms"] = [a for a in r["arms"] if a != "m0b"]
            nsys_json(f)(root)
            if not keep_rows:
                rows(drop(lambda tag: tag.startswith("m0q/m0b/")))(root)
        return m
    cases = [
        ("a whole serving T (T256) omitted from the JSON ranges, the gates and the kernel summary",
         lambda r: (nsys_json(lambda d: (d.update(ranges=[x for x in d["ranges"] if x["T"] != 256],
                                                  gates=[x for x in d["gates"] if x["T"] != 256])))(r),
                    rows(drop(lambda tag: tag.endswith("/T256")))(r)), 1, "FAIL"),
        ("the m0d_on ranges hold stock Marlin and no WGS kernel", rows(marlin_in("m0d_on")), 1, "FAIL"),
        ("the m0d_swapped T32 range holds stock Marlin and no WGS kernel", rows(marlin_in("m0d_swapped", 32)), 1, "FAIL"),
        ("the m0d_off T128 range holds stock Marlin and no WGS kernel", rows(marlin_in("m0d_off", 128)), 1, "FAIL"),
        ("the m0d_aa T8 range holds stock Marlin and no WGS kernel", rows(marlin_in("m0d_aa", 8)), 1, "FAIL"),
        ("the m0d_swapped T32 range omitted", rows(drop(lambda tag: tag == "m0q/m0d_swapped/T32")), 1, "FAIL"),
        ("the m0d_on ranges omitted, JSON and kernel summary alike",
         lambda r: (nsys_json(lambda d: [x.update(arms=[a for a in x["arms"] if a != "m0d_on"]) for x in d["ranges"]])(r),
                    rows(drop(lambda tag: tag.startswith("m0q/m0d_on/")))(r)), 1, "FAIL"),
        ("the m0d T8 range recorded twice (60 NVTX instances)",
         rows(lambda rs: [{**r, "NVTX Inst": "60", "Kern Inst": "60"} if r["NVTX Range"] == ":m0q/m0d/T8" else r for r in rs]), 1, "FAIL"),
        ("a duplicated T8 range record in the stage JSON", nsys_json(lambda d: d["ranges"].append(dict(d["ranges"][0]))), 1, "FAIL"),
        ("an available control's ranges omitted (m0b)", rows(drop(lambda tag: tag.startswith("m0q/m0b/"))), 1, "FAIL"),
        ("positive control: M0b recorded UNAVAILABLE (failed its small-T pool), its ranges absent", unavailable_m0b(), 0, "PASS"),
        ("M0b recorded UNAVAILABLE but its ranges still in the kernel summary", unavailable_m0b(keep_rows=True), 1, "FAIL"),
        ("M0b recorded UNAVAILABLE but still in the JSON ranges", unavailable_m0b(keep_ranges=True, keep_rows=True), 1, "FAIL"),
        ("a candidate configuration recorded UNAVAILABLE", nsys_json(lambda d: d.update(unavailable_arms={"m0d_off": "x"})), 1, "FAIL"),
        ("an unplanned T64 range",
         rows(lambda rs: rs + [{**r, "NVTX Range": r["NVTX Range"].replace("/T8", "/T64")} for r in rs if r["NVTX Range"].endswith("/T8")]),
         1, "FAIL"),
        ("an unplanned T64 record in the stage JSON", nsys_json(lambda d: d["ranges"].append({**d["ranges"][0], "T": 64})), 1, "FAIL"),
        ("29 replays recorded instead of the planned 30", nsys_json(lambda d: [x.update(reps=29) for x in d["ranges"]]), 1, "FAIL"),
        ("the stock T32 range holds the WGS kernel too", rows(wgs_in_stock_t32), 1, "FAIL"),
        ("the m0d_on T128 gate evidence missing", nsys_json(lambda d: d["gates"][2].pop("m0d_on:oracle_row")), 1, "FAIL"),
    ]
    for tag, mutate, want_rc, want_q in cases:
        root = fake_results(mutate)
        rc, qual = run_summary(box, root)
        nrc = nsyscheck(box, root / "04b_nsys")
        check(f"[r10] nsys plan: {tag} -> summary exit {want_rc} {want_q}, nsyscheck exit {want_rc}",
              rc == want_rc and qual == want_q and nrc == want_rc, f"(summary {rc} {qual}, nsyscheck {nrc})")
    old = load_box_path(M0 / "reviewed_r9/box/m0_box.py")   # the frozen r9 driver accepts Sol's r9 reproductions
    for tag, mutate in (("the m0d_on ranges hold stock Marlin", rows(marlin_in("m0d_on"))),
                        ("T256 omitted", lambda r: (nsys_json(lambda d: d.update(ranges=[x for x in d["ranges"] if x["T"] != 256],
                                                                              gates=[x for x in d["gates"] if x["T"] != 256]))(r),
                                                    rows(drop(lambda tag: tag.endswith("/T256")))(r))),
                        ("m0d recorded worst small-T row 2e-2", lambda r: (
                            edit_json("04_timing", "timing", lambda d: d["small_t_gate"]["arms"]["m0d"].update(row_max=2e-2))(r),
                            nsys_json(lambda d: d["small_t_gate"]["arms"]["m0d"].update(row_max=2e-2))(r)))):
        root = fake_results(mutate)
        rc9, q9 = run_summary(old, root)
        rc, q = run_summary(box, root)
        check(f"[r10] {tag}: reviewed_r9's summary PASSes it (the defect), round 10's FAILs", rc9 == 0 and q9 == "PASS" and rc == 1
              and q == "FAIL", f"(r9 {rc9} {q9}, r10 {rc} {q})")
    root = fake_results(local=True)
    rc = nsyscheck(box, root / "04b_nsys")
    d = json.loads((root / "04b_nsys/nsys_check.json").read_text())
    check("[r10] nsys plan, local tree: the launcher's reduced plan (T8, 3 replays), 9 planned ranges (round 13) -> exit 0", rc == 0 and
          len(d["ranges"]) == 9, f"(rc {rc}, {d['problems'][:2]})")
    launcher_text = (M0 / "box/run_m0_qual.sh").read_text()
    m = re.search(r"A_NSYS=\(([^)]*)\)", launcher_text)
    check("[r10] the launcher's local nsys arguments equal the driver's local NSYS_PLAN (T 8, 3 replays); box default 30 replays",
          m and m.group(1).split() == ["--sizes", "8", "--nsys-reps", "3"] and box.NSYS_PLAN == {"box": {"T": (8, 32, 128, 256), "reps": 30},
                                                                                         "local": {"T": (8,), "reps": 3}},
          f"({m.group(1) if m else None}, {box.NSYS_PLAN})")


def fixture_r10_small_t_summary():
    """Round 10 (Sol B-R9-3): the summary re-derives every candidate's small-T rows and pool from the recorded norms."""
    box = load_box()
    low = [0.05] + [1.0 + 0.01 * i for i in range(1, 28)]   # a low-norm first row: its error barely moves the pool

    def st(stage, rec_fn):
        return edit_json(stage, stage.split("_", 1)[1], lambda d: rec_fn(d["small_t_gate"]))

    def forged(rec):
        rec["arms"]["m0d"] = small_t_rows([2e-2] + [5e-4] * 27, low)
        rec["arms"]["m0d"]["row_max"] = 1.2e-3   # the recorded worst row hides what the norms show
    cases = [
        ("m0d: one T = 1 row at 2e-2 (row bound 5.2e-3), its pool 5.5e-4 within 1.0e-3",
         lambda rec: rec["arms"].update(m0d=small_t_rows([2e-2] + [5e-4] * 27, low))),
        ("m0d: recorded worst row 2e-2 over clean norms (Sol's r9 reproduction: PASS on r9)",
         lambda rec: rec["arms"]["m0d"].update(row_max=2e-2)),
        ("m0d: a recorded worst row of 1.2e-3 hiding a 2e-2 row in its norms", forged),
        ("m0d: the recorded pool disagrees with its norms", lambda rec: rec["arms"]["m0d"].update(pooled=1e-4)),
        ("m0d: no per-row norms", lambda rec: rec["arms"]["m0d"].pop("norms")),
        ("m0d: a NaN norm", lambda rec: rec["arms"]["m0d"]["norms"]["err"].__setitem__(3, float("nan"))),
        ("m0d: 27 rows of norms", lambda rec: [rec["arms"]["m0d"]["norms"][k].pop() for k in ("err", "ref")]),
        ("m0d_on: every row at 2e-2 (pool 2e-2)", lambda rec: rec["arms"].update(m0d_on=small_t_rows([2e-2] * 28))),
        ("m0d_off: every row at 1.1e-3 (pool 1.1e-3 > 1.0e-3)", lambda rec: rec["arms"].update(m0d_off=small_t_rows([1.1e-3] * 28))),
        ("m0d_aa: no record", lambda rec: rec["arms"].pop("m0d_aa")),
        ("m0d_swapped: sizes T = 1..6", lambda rec: rec["arms"]["m0d_swapped"].update(T=[1, 2, 3, 4, 5, 6])),
        ("M0b: a failing record while M0b is still measured and not UNAVAILABLE",
         lambda rec: rec["arms"].update(m0b=small_t_rows([2e-3] * 28))),
        ("stock: one row 8e-3 from the oracle (row floor 7.5e-3)", lambda rec: rec["stock"].update(
            norms_vs_oracle=small_t_rows([8e-3] + [4e-4] * 27, low)["norms"], row_max_vs_oracle=8e-3,
            vs_oracle=small_t_rows([8e-3] + [4e-4] * 27, low)["pooled"])),
        ("stock: pooled 2e-3 from m0d (batch floor 1.5e-3)", lambda rec: rec["stock"].update(
            norms_vs_cand=small_t_rows([2e-3] * 28)["norms"], vs_cand=small_t_rows([2e-3] * 28)["pooled"], row_max_vs_cand=2e-3)),
        ("stock: no per-row norms vs the oracle", lambda rec: rec["stock"].pop("norms_vs_oracle")),
    ]
    for tag, fn in cases:
        for stage in ("04_timing", "04b_nsys"):
            root = fake_results(st(stage, fn))
            rc, qual = run_summary(box, root)
            extra = ""
            ok = rc == 1 and qual == "FAIL"
            if stage == "04b_nsys":
                nrc = nsyscheck(box, root / "04b_nsys")
                ok = ok and nrc == 1
                extra = f", nsyscheck {nrc}"
            check(f"[r10] small-T re-derivation ({stage.split('_', 1)[1]}): {tag} -> FAIL", ok, f"(summary {rc} {qual}{extra})")

    def m0b_unavailable(timing_measured: bool):
        def m(root):
            def f(d):
                d["unavailable_arms"] = {"m0b": "pooled small-T gate (T<8): rel L2 2.00e-03 over 28 rows vs its oracle"}
                d["small_t_gate"]["arms"]["m0b"] = small_t_rows([2e-3] * 28)
                d["arms"] = [a for a in d["arms"] if a != "m0b"]
                if not timing_measured:
                    for sh in d["shapes"]:
                        for scope in (sh, sh["all_rounds"]):
                            scope["median_ns"].pop("m0b")
                            scope["paired_ratio"].pop("m0b/stock")
                            scope["paired_ratio"].pop("m0d/m0c")
            edit_json("04_timing", "timing", f)(root)
        return m
    for tag, mutate, want_rc, want_q in (
            ("positive control: M0b failed its pool, recorded UNAVAILABLE, never timed", m0b_unavailable(False), 0, "PASS"),
            ("M0b failed its pool and is UNAVAILABLE, yet timed", m0b_unavailable(True), 1, "FAIL")):
        rc, qual = run_summary(box, fake_results(mutate))
        check(f"[r10] small-T reconciliation (timing): {tag} -> exit {want_rc}, {want_q}", rc == want_rc and qual == want_q,
              f"(got {rc}, {qual})")
    # the real stage's own record re-derives cleanly (and with a failed control)
    for tag, small in (("clean", {}), ("M0b failing its pool (UNAVAILABLE)", {"m0b": (1.1e-3,)})):
        b = load_box()
        stage_harness(b, small_errs=small)
        rc, d = run_stage(b, "timing", SERVING)
        probs = b.small_t_evidence_problems(d.get("small_t_gate"), False, unavailable=set(d.get("unavailable_arms") or {}),
                                            measured=b.timing_measured(d))
        check(f"[r10] the real timing stage's small-T record re-derives in the summary's check ({tag}) -> no problem",
              rc == 0 and not probs and all("norms" in a for a in d["small_t_gate"]["arms"].values()), f"(rc {rc}, {probs[:2]})")


# ---------------------------------------------------------------------------------------------- 23. round 11 (Sol r10)
def fixture_r11_mandatory_timing():
    """Round 11 (Sol B-R10-1): every candidate configuration and its A/A arm carry mandatory timing evidence at every
    serving T: invalid durations, missing medians and missing / invalid configuration or A/A ratios make the real stage
    INVALID and the summary FAIL. The frozen r10 driver REPORTs / PASSes the same inputs (the defect)."""
    r10 = M0 / "reviewed_r10/box/m0_box.py"

    def dur(arm, value, at=None):
        def f(a, t):
            if a == arm and (at is None or t == at):
                return value
            return 9000.0 if a.startswith("m0d") else 10000.0
        return f
    for tag, fn in (("m0d_on durations all zero", dur("m0d_on", 0.0)),
                    ("m0d_swapped durations negative", dur("m0d_swapped", -5.0)),
                    ("m0d_off durations NaN", dur("m0d_off", float("nan"))),
                    ("m0d_aa (A/A) durations missing (None)", dur("m0d_aa", None)),
                    ("m0d_aa (A/A) durations zero at T128 only", dur("m0d_aa", 0.0, at=128))):
        box = load_box()
        stage_harness(box, durations=fn)
        rc, d = run_stage(box, "timing", SERVING)
        old = load_box_path(r10)
        stage_harness(old, durations=fn)
        orc, od = run_stage(old, "timing", SERVING)
        arm = tag.split()[0]
        named = any(arm in w for w in d.get("why") or [])
        check(f"[r11] timing stage: {tag} -> INVALID, exit 3 (reviewed_r10: REPORT, exit 0)",
              rc == 3 and d["verdict"] == "INVALID" and named and orc == 0 and od["verdict"] == "REPORT",
              f"(r11 rc {rc} {d['verdict']}, names {arm}: {named}; r10 rc {orc} {od['verdict']})")
    box = load_box()
    old = load_box_path(r10)

    def shapes(fn, ts=(8, 32, 128, 256), scopes=("clean", "all")):
        def f(d):
            for sh in d["shapes"]:
                if sh["T"] in ts:
                    for scope in scopes:
                        fn(sh if scope == "clean" else sh["all_rounds"])
        return edit_json("04_timing", "timing", f)

    def bad_arm(arm):
        def fn(sc):
            sc["bad_durations"][arm] = "30 of 30 durations not finite positive (first 0.0)"
            for k in ("median_ns", "p10_ns", "p90_ns"):
                sc[k].pop(arm, None)
            for key in [k for k in sc["paired_ratio"] if arm in k.split("/")]:
                sc["paired_ratio"].pop(key)
        return fn
    cases = [(f"{arm}: bad durations recorded, no medians or ratios, every serving T", shapes(bad_arm(arm)))
             for arm in ("m0d_on", "m0d_swapped", "m0d_off", "m0d_aa")]
    cases += [
        ("m0d_aa/m0d (A/A) ratio missing in the clean rounds at T32", shapes(lambda sc: sc["paired_ratio"].pop("m0d_aa/m0d"), ts=(32,),
                                                                            scopes=("clean",))),
        ("m0d_aa/m0d (A/A) ratio p10 zero in all rounds at T8", shapes(lambda sc: sc["paired_ratio"]["m0d_aa/m0d"].update(p10=0.0),
                                                                      ts=(8,), scopes=("all",))),
        ("m0d_aa/m0d (A/A) ratio median NaN at T256", shapes(lambda sc: sc["paired_ratio"]["m0d_aa/m0d"].update(median=float("nan")),
                                                            ts=(256,))),
        ("m0d_swapped/m0d ratio absent at every serving T", shapes(lambda sc: sc["paired_ratio"].pop("m0d_swapped/m0d"))),
        ("m0d_on median missing at T128 (no bad_durations entry)", shapes(lambda sc: sc["median_ns"].pop("m0d_on"), ts=(128,))),
        ("m0d_off p90 duration zero in the clean rounds", shapes(lambda sc: sc["p90_ns"].update(m0d_off=0.0), scopes=("clean",))),
    ]
    for tag, mutate in cases:
        root = fake_results(mutate)
        rc, q = run_summary(box, root)
        rc10, q10 = run_summary(old, root)
        check(f"[r11] summary re-check: {tag} -> FAIL (reviewed_r10: PASS)", rc == 1 and q == "FAIL" and rc10 == 0 and q10 == "PASS",
              f"(r11 {rc} {q}, r10 {rc10} {q10})")
    rc, q = run_summary(box, fake_results(shapes(lambda sc: [sc["paired_ratio"].pop(k) for k in ("m0/stock", "m0b/stock", "m0c/stock", "m0d/m0c")])))
    check("[r11] positive control: the control pairs (M0, M0b) stay report only -> PASS without them", rc == 0 and q == "PASS",
          f"(got {rc} {q})")
    check("[r11] the mandatory pairs are exactly M0c / stock, A/A / default and each configuration / default",
          set(box.MANDATORY_PAIRS) == {"m0d/stock", "m0d_aa/m0d", "m0d_on/m0d", "m0d_swapped/m0d", "m0d_off/m0d"}
          and box.MANDATORY_ARMS == ("stock",) + CAND_ARMS, f"({box.MANDATORY_PAIRS}, {box.MANDATORY_ARMS})")


# ---------------------------------------------------------------------------------------------- 24. round 12 (chain test)
class ToyChain:
    """A CPU stand-in for the startup chain: n random 'MoE' maps with a per-layer gain (each output row RMS-normalized,
    BF16), the box's raw and residual structures, and a nondeterministic kernel (+-1-ulp flips at a given rate on every
    layer's output, fresh per replay)."""

    def __init__(self, n=24, t=8, h=256, gain=2.5, seed=0):
        g = realtorch.Generator().manual_seed(seed)
        self.n, self.t, self.h = n, t, h
        self.W = [realtorch.randn((h, h), generator=g, dtype=realtorch.float64) * gain / math.sqrt(h) for _ in range(n)]
        self.x0 = realtorch.randn((t, h), generator=g, dtype=realtorch.float64).to(realtorch.bfloat16)
        self.norm = load_box().rmsnorm_bf16

    def layer(self, l, x):
        y = realtorch.tanh(x.double() @ self.W[l].T) * 2.0
        return (y / y.pow(2).mean(-1, keepdim=True).sqrt()).to(realtorch.bfloat16)

    @staticmethod
    def one_flip(y, target):
        """One rare event: +1 ulp on the single element whose change is closest to `target` rel L2."""
        bits = y.view(realtorch.int16).clone().flatten()
        up = (bits + 1).view(realtorch.bfloat16).double()
        size = (up - y.double().flatten()).abs() / float(y.double().norm())
        i = int((size - target).abs().argmin())
        bits[i] += 1
        return bits.view(realtorch.bfloat16).view(y.shape)

    @staticmethod
    def flip(y, p, g):
        bits = y.view(realtorch.int16).clone()
        m = (realtorch.rand(y.shape, generator=g) < p) & (y != 0)
        step = realtorch.where(realtorch.rand(y.shape, generator=g) < 0.5, -1, 1).to(realtorch.int16)
        return realtorch.where(m, bits + step, bits).view(realtorch.bfloat16)

    def replay(self, kind, seed, p=0.0, race=None, events=None):
        """One replay's kept tensors in the box's layout (raw [y..]; residual [h_0..h_n, y..]). race = (layer, fn) corrupts
        that layer's output; events = {layer: rel} adds one rare 1-ulp event of about that size there."""
        g = realtorch.Generator().manual_seed(seed)
        ys, hs, y, h = [], [self.x0], self.x0, self.x0
        for l in range(self.n):
            out = self.layer(l, y if kind == "raw" else self.norm(h))
            if p:
                out = self.flip(out, p, g)
            if events and l in events:
                out = self.one_flip(out, events[l])
            if race and race[0] == l:
                out = race[1](out)
            if kind == "raw":
                y = out
                ys.append(y)
            else:
                h = (h.float() + out.float()).to(realtorch.bfloat16)
                hs.append(h)
                ys.append(out)
        return ys if kind == "raw" else hs + ys


def zero_slice(out):
    o = out.clone()
    o[0, 64:96] = 0
    return o


def fixture_r12_chain_rules():
    """Round 12 item 2: the chain rules tell a race from nondeterminism. Rule A (per layer: queued spread <= 4 x
    max(synced spread, 1e-3)) and rule B (each queued layer output vs an eager rerun on its own input <= 1e-3)."""
    box = load_box()
    toy = ToyChain()
    P = 1e-3   # flip rate: about 3e-4 rel L2 per layer (the T8 kernel MEASURED 1.3e-4; T1 4.3e-4)
    for kind in ("raw", "residual"):
        lay = box.chain_layout(kind, toy.n)
        outs = [lay["out"](l) for l in range(toy.n)]
        synced = [toy.replay(kind, 100 + i, P) for i in range(20)]

        def rule_b(queued, p_eager=P):
            seeds = iter(range(9000, 9000 + 100000))

            def run_layer(l, x):
                return ToyChain.flip(toy.layer(l, x), p_eager, realtorch.Generator().manual_seed(next(seeds)))
            return box.recompute_rule(queued, lay, toy.n, toy.x0, run_layer)
        cases = [
            ("pure nondeterminism (flips on every layer, fresh per replay)", [toy.replay(kind, 200 + j, P) for j in range(20)], True),
            ("a race: one queued replay's layer-2 output loses a 32-column slice of a row",
             [toy.replay(kind, 300 + j, P, race=(1, zero_slice) if j == 7 else None) for j in range(20)], False),
            ("a race at the LAST layer", [toy.replay(kind, 400 + j, P, race=(toy.n - 1, zero_slice) if j == 3 else None) for j in range(20)],
             False),
            ("a NaN in one queued output", [toy.replay(kind, 500 + j, P, race=(5, lambda o: o.index_fill(1, realtorch.tensor([0]),
                                                                                                      float("nan"))) if j == 0 else None)
                                            for j in range(20)], False),
        ]
        for tag, queued, want in cases:
            a = box.chain_rule(synced, queued, outs)
            b = rule_b(queued)
            got = b["pass"] and (a["pass"] or kind not in box.CHAIN_A_GATED)
            check(f"[r12] chain {kind}: {tag} -> {'PASS' if want else 'FAIL'}", got == want,
                  f"(rule A max ratio {fmt6(a['max_ratio'])}, first bad layer {a['first_bad_layer']}; rule B worst {fmt6(b['max'])} at "
                  f"layer {b['worst_layer']}; last-layer synced spread {fmt6(a['synced_spread'][-1])})")
        if kind == "raw":
            a = box.chain_rule(synced, [toy.replay(kind, 400 + j, P, race=(toy.n - 1, zero_slice) if j == 3 else None) for j in range(20)],
                               outs)
            check("[r12] chain raw: amplification saturates the synced spread (> 0.1 at the last layer), so rule A alone cannot see "
                  "a last-layer race there; rule B does (the case above)", a["synced_spread"][-1] > 0.1 and a["pass"],
                  f"(last-layer synced spread {fmt6(a['synced_spread'][-1])}, rule A pass {a['pass']})")
    # a deterministic chain: rare nondeterminism in one queued replay only (the T256 regime) passes through the floor
    kind = "residual"
    lay = box.chain_layout(kind, toy.n)
    outs = [lay["out"](l) for l in range(toy.n)]
    synced = [toy.replay(kind, 1)] * 20
    # rare event at the MEASURED T256 size: single-layer queued-vs-synced <= 2.5e-5 (H200 soak); here ~3e-5 at layer 1
    queued = [toy.replay(kind, 2, events={0: 2.5e-5} if j == 5 else None) for j in range(20)]
    a = box.chain_rule(synced, queued, outs)
    b = box.recompute_rule(queued, lay, toy.n, toy.x0, lambda l, x: toy.layer(l, x))
    check("[r12] deterministic residual chain, one rare event of the MEASURED T256 size (2.5e-5) in one queued replay, none in "
          "the synced ones: amplified but under 4 x the 1e-3 floor -> PASS", a["pass"] and b["pass"] and a["synced_spread"][0] == 0.0
          and a["queued_spread"][0] > 0, f"(queued spread at layer 1 {fmt6(a['queued_spread'][0])}, last layer "
                                         f"{fmt6(a['queued_spread'][-1])}, rule A max ratio {fmt6(a['max_ratio'])}, rule B {fmt6(b['max'])})")
    queued = [toy.replay(kind, 2, events={0: 3e-4} if j == 5 else None) for j in range(20)]
    a = box.chain_rule(synced, queued, outs)
    check("[r12] documented limit: a ten-times larger rare event (3e-4, in no synced replay) amplified by this toy's residual "
          "chain fails rule A (why rule A needs the MEASURED event size and amplification, and is reported on the raw chain)",
          not a["pass"], f"(rule A max ratio {fmt6(a['max_ratio'])})")
    raw_lay = box.chain_layout("raw", toy.n)
    raw_outs = [raw_lay["out"](l) for l in range(toy.n)]
    rsync = [toy.replay("raw", 1)] * 20
    rq = [toy.replay("raw", 2, events={0: 2.5e-5} if j == 5 else None) for j in range(20)]
    a = box.chain_rule(rsync, rq, raw_outs)
    b = box.recompute_rule(rq, raw_lay, toy.n, toy.x0, lambda l, x: toy.layer(l, x))
    check("[r12] raw chain, the same MEASURED-size rare event: amplified to O(1), rule A fails (reported only on the raw chain), "
          "rule B passes -> chain PASS", (not a["pass"]) and b["pass"] and "raw" not in box.CHAIN_A_GATED,
          f"(last-layer queued spread {fmt6(a['queued_spread'][-1])}, rule A {a['pass']}, rule B {fmt6(b['max'])})")
    queued = [toy.replay(kind, 2, race=(2, lambda o: (o.float() * (1 + 5e-3)).to(realtorch.bfloat16)) if j == 9 else None)
              for j in range(20)]
    a = box.chain_rule(synced, queued, outs)
    check("[r12] deterministic chain, a queued-only 5e-3 error at layer 3 (above 4 x the 1e-3 floor) -> FAIL (rule A)",
          not a["pass"] and a["first_bad_layer"] == 3, f"(first bad layer {a['first_bad_layer']}, max ratio {fmt6(a['max_ratio'])})")
    check("[r12] fewer than 2 synced replays -> FAIL", not box.chain_rule(synced[:1], queued, outs)["pass"])


def fmt6(v):
    return f"{v:.3e}" if isinstance(v, float) else str(v)


def fixture_r12_run_chain():
    """Round 12: the real run_chain (capture, synced / queued replays, both rules) with a fake graph whose replays run the
    toy chain; a replay issued without a host sync since the previous one is 'queued' and may carry a race."""
    box = load_box()
    toy = ToyChain(n=12)
    state = {"synced_since": True, "replay": 0}

    class Graph:
        def __init__(self, kind, kept, race):
            self.kind, self.kept, self.race = kind, kept, race

        def replay(self):
            queued = not state["synced_since"]
            state["synced_since"] = False
            state["replay"] += 1
            new = toy.replay(self.kind, 7000 + state["replay"], 1e-3, race=self.race if queued else None)
            for k, v in zip(self.kept, new):
                k.copy_(v)

    def sync():
        state["synced_since"] = True
    for race, want in ((None, True), ((3, zero_slice), False)):   # want: round 12's rules (reported only since round 13)
        for kind in ("raw", "residual"):
            def capture(fn, sx, sids, stw, stream=None, kind=kind, race=race):
                kept = [t.clone() for t in toy.replay(kind, 1, 1e-3)]
                return Graph(kind, kept, race), kept
            box.capture = capture
            ft = fake_torch()
            ft.cuda.synchronize = sync
            mod = types.SimpleNamespace(_run=lambda f, x, ids, tw: ToyChain.flip(toy.layer(f.l, x), 1e-3,
                                                                                    realtorch.Generator().manual_seed(int(f.l) * 7 + 1)))
            keep = [types.SimpleNamespace(l=l, local_start=0) for l in range(toy.n)]
            saved = sys.modules.get("torch")
            sys.modules["torch"] = ft
            try:
                rec = box.run_chain(mod, keep, kind, toy.x0, realtorch.zeros((toy.t, 8), dtype=realtorch.int32),
                                    realtorch.ones((toy.t, 8)), 10, 10)
            finally:
                sys.modules["torch"] = saved
            check(f"[r12] run_chain {kind}: {'no race' if race is None else 'a race in queued replays only (layer 4)'} -> round 12's "
                  f"rules {'PASS' if want else 'FAIL'} (reported); round 13 verdict FAIL (the toy is nondeterministic, 1e-3 flips)",
                  rec["r12_rules_pass"] == want and rec["pass"] is False and rec["exact"]["pass"] is False
                  and rec["synced"] == 10 and rec["queued"] == 10,
                  f"(rule A {fmt6(rec['rule_a']['max_ratio'])} bad layer {rec['rule_a']['first_bad_layer']}, rule B "
                  f"{fmt6(rec['rule_b']['max'])} at {rec['rule_b']['worst_layer']}; bit-exact first differing layer "
                  f"{rec['exact']['first_bad_layer']})")


# ---------------------------------------------------------------------------------------------- 25. round 13 (bit-exact)
def local_race(rel_target, seed=5):
    """A queued-only corruption of one layer output of about rel_target rel L2 (Gaussian, BF16), Kimi's B-R12-1 shape."""
    def f(out):
        g = realtorch.Generator().manual_seed(seed)
        o = out.double()
        noise = realtorch.randn(o.shape, generator=g, dtype=realtorch.float64)
        return (o + noise * (rel_target * float(o.norm()) / float(noise.norm()))).to(realtorch.bfloat16)
    return f


def fixture_r13_chain_exact():
    """Round 13 (T3 item 6): the bit-exact chain rule. A deterministic toy PASSes; any nondeterminism (synced spread > 0)
    FAILs; Kimi's 5e-4 and 9e-4 early queued-only races FAIL on both structures, with and without the background
    nondeterminism of his B-R12-1 setup (where round 12's rules A / B PASS them: the documented hole, now reported only)."""
    box = load_box()
    toy = ToyChain()
    P = 1e-3
    for kind in ("raw", "residual"):
        lay = box.chain_layout(kind, toy.n)
        outs = [lay["out"](l) for l in range(toy.n)]
        extra = (toy.n,) if kind == "residual" else ()
        det_synced = [toy.replay(kind, 1) for _ in range(20)]
        det_queued = [toy.replay(kind, 1) for _ in range(20)]
        e = box.chain_exact(det_synced, det_queued, outs, extra)
        check(f"[r13] chain {kind}: deterministic toy, 20 synced + 20 queued replays -> PASS", e["pass"] and e["final_identical"]
              and e["first_bad_layer"] is None, f"(first bad layer {e['first_bad_layer']})")
        nd_synced = [toy.replay(kind, 100 + i, P) for i in range(20)]
        nd_queued = [toy.replay(kind, 200 + j, P) for j in range(20)]
        e = box.chain_exact(nd_synced, nd_queued, outs, extra)
        check(f"[r13] chain {kind}: a nondeterministic candidate (1e-3 flips, fresh per replay; no race) -> FAIL", not e["pass"]
              and e["first_bad_layer"] == 1, f"(first bad layer {e['first_bad_layer']})")
        rare = [toy.replay(kind, 1, events={toy.n // 2: 2.5e-5} if i == 4 else None) for i in range(20)]
        e = box.chain_exact(rare, det_queued, outs, extra)
        check(f"[r13] chain {kind}: one rare 1-ulp event in ONE synced replay only (synced spread > 0, queued identical) -> FAIL",
              not e["pass"] and e["synced_differ"][toy.n // 2] == 1 and not any(e["queued_differ"]),
              f"(synced differ at layer {toy.n // 2 + 1}: {e['synced_differ'][toy.n // 2]})")
        for size in (5e-4, 9e-4):
            for bg, tag in ((0.0, "deterministic background"), (P, "Kimi's B-R12-1 background (1e-3 flips)")):
                synced = nd_synced if bg else det_synced
                queued = [toy.replay(kind, (200 + j) if bg else 1, bg, race=(0, local_race(size)) if j == 6 else None) for j in range(20)]
                e = box.chain_exact(synced, queued, outs, extra)
                r12 = box.chain_rule(synced, queued, outs)
                seeds = iter(range(9000, 100000))
                b = box.recompute_rule(queued, lay, toy.n, toy.x0, (lambda l, x: ToyChain.flip(toy.layer(l, x), bg, realtorch.Generator()
                                                                                                 .manual_seed(next(seeds)))) if bg else
                                       (lambda l, x: toy.layer(l, x)))
                r12_pass = b["pass"] and (r12["pass"] or kind not in box.CHAIN_A_GATED)
                ok = not e["pass"] and e["queued_differ"][0] >= 1
                note = ""
                if bg:   # Kimi's executable counterexample: round 12's gate PASSes it; round 13 FAILs it
                    ok = ok and r12_pass
                    note = f"; round 12's rules PASS it (rule A {fmt6(r12['max_ratio'])}, rule B {fmt6(b['max'])})"
                check(f"[r13] chain {kind}: a {size:.0e} queued-only race at layer 1, {tag} -> FAIL", ok,
                      f"(first differing layer {e['first_bad_layer']}, queued replays differing at layer 1: {e['queued_differ'][0]}{note})")
        last = [r if j != 3 else r[:outs[-1]] + [r[outs[-1]].clone().view(realtorch.int16).add_(1).view(realtorch.bfloat16)] + r[outs[-1] + 1:]
                for j, r in enumerate(det_queued)]
        e = box.chain_exact(det_synced, last, outs, extra)
        check(f"[r13] chain {kind}: deterministic chain, +1 ulp on every element of the LAST layer of one queued replay -> FAIL "
              f"(final output not identical)", not e["pass"] and not e["final_identical"] and e["first_bad_layer"] == toy.n,
              f"(first bad layer {e['first_bad_layer']})")
        zero = [[t.clone() for t in r] for r in det_queued]
        z = zero[2][outs[3]]
        flat = z.view(-1)
        idx = int((flat == 0).nonzero()[0]) if bool((flat == 0).any()) else 0
        if not bool((flat == 0).any()):
            flat[0] = 0.0
            for r in det_synced + zero:
                r[outs[3]].view(-1)[0] = 0.0
        flat[idx] = -0.0
        e = box.chain_exact(det_synced, zero, outs, extra)
        check(f"[r13] chain {kind}: -0 instead of +0 in one element of one queued layer output (equal as numbers) -> FAIL",
              not e["pass"] and e["queued_differ"][3] == 1, f"(queued differ at layer 4: {e['queued_differ'][3]})")
    lay = box.chain_layout("residual", toy.n)
    outs = [lay["out"](l) for l in range(toy.n)]
    det = [toy.replay("residual", 1) for _ in range(20)]
    q = [[t.clone() for t in r] for r in det]
    q[5][toy.n] = q[5][toy.n].clone().view(realtorch.int16).add_(1).view(realtorch.bfloat16)   # h_L only (every y identical)
    e = box.chain_exact(det, q, outs, (toy.n,))
    check("[r13] residual chain: every layer output identical, the final residual stream h_L differs in one queued replay -> FAIL",
          not e["pass"] and e["first_bad_layer"] is None and not e["final_identical"], f"(extra differ {e['extra_differ']})")
    nan = [[t.clone() for t in r] for r in det]
    for r in nan:
        r[outs[2]].view(-1)[7] = float("nan")   # the SAME NaN in every replay (bit for bit equal patterns)
    e = box.chain_exact(nan, nan[:10], outs, (toy.n,))
    check("[r13] a NaN at the same element of every replay (identical bit patterns) -> FAIL (NaN never counts as equal)",
          not e["pass"] and e["first_bad_layer"] == 3, f"(first bad layer {e['first_bad_layer']})")
    check("[r13] fewer than 2 synced replays -> FAIL", not box.chain_exact(det[:1], det, outs)["pass"])
    check("[r13] no queued replay -> FAIL", not box.chain_exact(det, [], outs)["pass"])
    check("[r13] the chain T: T1, T8, T32, T256 (T3 item 3), rules A / B not gated",
          box.CHAIN_T == (1, 8, 32, 256) and box.CHAIN_RULES_AB_GATED is False, f"({box.CHAIN_T}, {box.CHAIN_RULES_AB_GATED})")


def fixture_r13_run_chain():
    """Round 13: the real run_chain (fake graph over the toy chain, as fixture 24): deterministic -> PASS; a queued-only
    5e-4 / 9e-4 race at layer 1 -> FAIL; nondeterminism -> FAIL; the stock path (layer_fn, no recompute) records."""
    box = load_box()
    toy = ToyChain(n=12)
    state = {"synced_since": True, "replay": 0}

    class Graph:
        def __init__(self, kind, kept, race, p):
            self.kind, self.kept, self.race, self.p = kind, kept, race, p

        def replay(self):
            queued = not state["synced_since"]
            state["synced_since"] = False
            state["replay"] += 1
            new = toy.replay(self.kind, 7000 + state["replay"] if self.p else 1, self.p, race=self.race if queued else None)
            for k, v in zip(self.kept, new):
                k.copy_(v)

    def sync():
        state["synced_since"] = True
    for tag, race, p, want in (("deterministic kernel, no race", None, 0.0, True),
                               ("deterministic kernel, a 5e-4 race at layer 1 in queued replays only", (0, local_race(5e-4)), 0.0, False),
                               ("deterministic kernel, a 9e-4 race at layer 1 in queued replays only", (0, local_race(9e-4)), 0.0, False),
                               ("a nondeterministic kernel (1e-3 flips), no race", None, 1e-3, False)):
        for kind in ("raw", "residual"):
            def capture(fn, sx, sids, stw, stream=None, kind=kind, race=race, p=p):
                kept = [t.clone() for t in toy.replay(kind, 1)]
                return Graph(kind, kept, race, p), kept
            box.capture = capture
            ft = fake_torch()
            ft.cuda.synchronize = sync
            mod = types.SimpleNamespace(_run=lambda f, x, ids, tw: toy.layer(f.l, x))
            keep = [types.SimpleNamespace(l=l, local_start=0) for l in range(toy.n)]
            saved = sys.modules.get("torch")
            sys.modules["torch"] = ft
            try:
                rec = box.run_chain(mod, keep, kind, toy.x0, realtorch.zeros((toy.t, 8), dtype=realtorch.int32),
                                    realtorch.ones((toy.t, 8)), 10, 10)
                stock = box.run_chain(None, keep, kind, toy.x0, None, None, 10, 10, layer_fn=lambda l, x: toy.layer(l, x),
                                      recompute=False)
            finally:
                sys.modules["torch"] = saved
            check(f"[r13] run_chain {kind}: {tag} -> {'PASS' if want else 'FAIL'}", rec["pass"] == want
                  and rec["exact"]["pass"] == want and rec["rule_a_gated"] is False,
                  f"(bit-exact first differing layer {rec['exact']['first_bad_layer']}; reported: rule A {fmt6(rec['rule_a']['max_ratio'])}, "
                  f"rule B {fmt6(rec['rule_b']['max'])})")
            if tag.startswith("deterministic kernel, no race"):
                check(f"[r13] run_chain {kind}, the stock path (layer_fn, rule B not run): records bit-exactness without a gate role",
                      stock["exact"]["pass"] is True and stock["rule_b"]["pass"] is None, f"({stock['exact']['pass']}, {stock['rule_b']})")


def fixture_r13_soak_exact():
    """Round 13: soak_one / soak_mixed / soak_prefill gate the candidate bit for bit on top of the round-3 bounds."""
    box = load_box()
    k, synced = 3, 3

    def ulp(t):
        t.view(-1)[1:2].view(realtorch.int32).add_(1)

    def make(inject):
        state = {"n": 0}

        def capture(fn, sx, sids, stw, stream=None):
            gout = realtorch.empty_like(sx)

            class G:
                def replay(self):
                    state["n"] += 1
                    gout.copy_(sx)
                    inject(state["n"], gout)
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
        for name, inject, want, field in (
                ("deterministic", lambda n, g: None, True, None),
                ("+1 ulp on one element of one synced repeat (rel 6e-8, inside every round-3 bound)",
                 lambda n, g: ulp(g) if n == synced + 2 else None, False, "synced_bits_differ"),
                ("+1 ulp on one element of one queued output (rel 6e-8)", lambda n, g: ulp(g) if n == synced * k + 5 else None, False,
                 "queued_bits_differ"),
                ("-0 in the no-local input's queued output (abs max 0: the round-3 rule passes it)",
                 lambda n, g: g.view(-1).__setitem__(0, -0.0) if n == synced * k + 1 else None, False, "queued_bits_differ")):
            box.capture = make(inject)
            r = box.soak_one(None, types.SimpleNamespace(local_start=96), None, 2, args, rc, {}, "default",
                             Path(tempfile.mkdtemp(prefix="m0fix_soak13_")))
            ok = bool(r["pass"]) == want and (field is None or r[field] == 1) and r["bit_exact_rule"] is True
            check(f"[r13] soak_one: {name} -> {'PASS' if want else 'FAIL'}", ok,
                  f"(pass={r['pass']}, synced bits differ {r['synced_bits_differ']}, queued {r['queued_bits_differ']}, "
                  f"max vs synced {r['max_vs_synced']:.1e})")
        box.no_local_input = lambda t, lo, seed: (realtorch.zeros(t, 4), realtorch.zeros(t, 8, dtype=realtorch.int32), realtorch.ones(t, 8))
        box.serving_input = lambda t, lo, seed, dist="normal": (realtorch.full((t, 4), 1.0 + seed % 7), realtorch.zeros(t, 8, dtype=realtorch.int32),
                                                               realtorch.ones(t, 8))
        class MGraph:   # a graph replay recomputes its slot from the static inputs into the captured output
            def __init__(self, fn, args):
                self.fn, self.args = fn, args
                self.out = fn(*args)

            def replay(self):
                self.out.copy_(self.fn(*self.args))
        for name, poison, want in (("deterministic", None, True), ("+1 ulp on one queued output (call 90: inside the queued steps)", 90, False)):
            calls = {"n": 0}

            def run(fast, x, ids, tw, poison=poison):
                calls["n"] += 1
                y = x.clone()
                if poison is not None and calls["n"] == poison:
                    ulp(y)
                return y

            def mcap(fn, sx, sids, stw, stream=None):
                g = MGraph(fn, (sx, sids, stw))
                return g, g.out
            box.capture = mcap
            mod = types.SimpleNamespace(_run=run)
            fasts = [types.SimpleNamespace(local_start=96), types.SimpleNamespace(local_start=160)]
            margs = types.SimpleNamespace(flush_mb=512, replays=40, ring=8)
            r = box.soak_mixed(mod, fasts, margs, rc, Path(tempfile.mkdtemp(prefix="m0fix_mixed13_")))
            check(f"[r13] soak_mixed: {name} -> {'PASS' if want else 'FAIL'}", bool(r["pass"]) == want and not r["synced_fail"]
                  and (want or r.get("bits_differ", 0) == 1), f"(pass={r['pass']}, bits differ {r.get('bits_differ')}, "
                                                              f"synced fail {len(r['synced_fail'])}, {calls['n']} calls)")
        for name, bad_rep, want in (("deterministic", None, True), ("+1 ulp on one eager repeat", 3, False)):
            cnt = {"n": 0}

            def run(fast, x, ids, tw, bad_rep=bad_rep):
                cnt["n"] += 1
                y = x.clone()
                if bad_rep is not None and cnt["n"] == bad_rep + 1:
                    ulp(y)
                return y
            pargs = types.SimpleNamespace(quick=True)
            rows = box.soak_prefill(types.SimpleNamespace(_run=run), types.SimpleNamespace(local_start=96), pargs,
                                    Path(tempfile.mkdtemp(prefix="m0fix_prefill13_")))
            first = rows[0]
            check(f"[r13] soak_prefill T{first['T']}: {name} -> {'PASS' if want else 'FAIL'}", bool(first["pass"]) == want
                  and (want or first["bits_differ"] == 1), f"(pass={first['pass']}, bits differ {first['bits_differ']}, "
                                                           f"max vs synced {first['max_vs_synced']:.1e})")
    finally:
        sys.modules["torch"] = saved


def fixture_r13_candidate_aa():
    """Round 13 (Kimi B-R12-2): the 8-GPU helper starts a second fresh candidate server and compares it with the first
    (report only): a candidate-only A/A mismatch is reported (exact share, flips) and cannot disappear inside the stock
    comparisons, which still PASS; a systematic candidate difference shows as candidate A/A 1.0 with no flips."""
    import contextlib
    import io
    fdc = load_fdc(FDC)
    sh = FD_SH.read_text()
    check("[r13] 8-GPU helper: a second candidate arm <variant>_2 after stock B, report only, and the pairs report",
          'serve "${VARIANT}_2" "$TREES/cand" fast' in sh and "REPORT_ONLY=1 NOTES=AA_NOTES.txt" in sh
          and "full_depth_client.py\" pairs" in sh and "VARIANT=m0d" in sh)
    good = full_rows()

    def edit(rows, keys, text="DIFF", token=0):
        out = []
        for r in rows:
            k = (r["concurrency"], r["cls"], r["conv"], r["turn"])
            if k in keys:
                toks = [dict(t) for t in r["tokens"]]
                toks[token] = {"t": "y", "lp": 0.0}
                out.append({**r, "text": r["text"] + " " + text, "tokens": toks})
            else:
                out.append(r)
        return out
    flip_keys = {(1, "short", 0, 1), (4, "long2k", 0, 0)}
    cand2 = edit(good, flip_keys, token=37)
    tmp = Path(tempfile.mkdtemp(prefix="m0fix_pairs_"))
    for name, rows in (("a", good), ("b", good), ("c1", good), ("c2", cand2), ("sys", edit(good, flip_keys | {(16, "short", 0, 0)}, token=5))):
        (tmp / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))

    def pairs(c1, c2):
        buf = io.StringIO()
        args = types.SimpleNamespace(reference=str(tmp / "a.jsonl"), stock_b=str(tmp / "b.jsonl"), cand1=str(tmp / f"{c1}.jsonl"),
                                     cand2=str(tmp / f"{c2}.jsonl"), rungs=None, json=str(tmp / f"{c1}_{c2}.json"))
        with contextlib.redirect_stdout(buf):
            rc = fdc.pairs(args)
        return rc, json.loads((tmp / f"{c1}_{c2}.json").read_text()), buf.getvalue()
    rc, rep, text = pairs("c1", "c2")
    r1, r4 = rep["rungs"]["1"], rep["rungs"]["4"]
    with contextlib.redirect_stdout(io.StringIO()):
        cmp_rc = fdc.compare(types.SimpleNamespace(reference=str(tmp / "a.jsonl"), runs=[str(tmp / "b.jsonl"), str(tmp / "c1.jsonl")],
                                                   rungs=None))
    check("[r13] pairs: candidate 2 differs on 2 requests (c=1, c=4) where stock A/A and candidate 1 match -> reported: "
          "candidate A/A below 1, 2 flips; the gated stock comparisons (stock B, candidate 1) still PASS",
          rc == 0 and cmp_rc == 0 and r1["cand1/cand2"]["exact"] == r1["cand1/cand2"]["requests"] - 1 and r1["flips"]["count"] == 1
          and r4["flips"]["count"] == 1 and r1["stock_a/stock_b"]["exact_share"] == 1.0 and r1["cand1/cand2"]["first_divergence_min"] == 37
          and "flips 2" in text, f"(rc {rc}, compare rc {cmp_rc}, c=1 {r1['cand1/cand2']}, flips {r1['flips']['count']} / {r4['flips']['count']})")
    rc, rep, text = pairs("c2", "c2")
    check("[r13] pairs: both candidate runs identical but different from stock A (systematic) -> candidate A/A 1.0, no flips",
          rc == 0 and all(r["cand1/cand2"]["exact_share"] == 1.0 and r["flips"]["count"] == 0 for r in rep["rungs"].values())
          and rep["rungs"]["1"]["stock_a/cand1"]["exact_share"] < 1.0, f"(rc {rc})")
    (tmp / "short.jsonl").write_text("".join(json.dumps(r) + "\n" for r in good[:-3]))
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = fdc.pairs(types.SimpleNamespace(reference=str(tmp / "a.jsonl"), stock_b=str(tmp / "b.jsonl"), cand1=str(tmp / "c1.jsonl"),
                                             cand2=str(tmp / "short.jsonl"), rungs=None, json=None))
    check("[r13] pairs: candidate 2 missing 3 required requests -> exit 1 (evidence problem printed)", rc == 1
          and "PAIRS PROBLEM" in buf.getvalue(), f"(rc {rc})")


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
        fixture_r9_stock_and_durations()
        fixture_r9_small_t_pool()
        fixture_r9_report_only()
        fixture_r10_mode()
        fixture_r10_nsys_inventory()
        fixture_r10_small_t_summary()
        fixture_r11_mandatory_timing()
        fixture_r12_chain_rules()
        fixture_r12_run_chain()
        fixture_r13_chain_exact()
        fixture_r13_run_chain()
        fixture_r13_soak_exact()
        fixture_r13_candidate_aa()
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
