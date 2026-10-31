#!/usr/bin/env python3
"""XP2 v2 CPU unit tests (no GPU, numpy only):  python3 -I -B -m unittest discover -s <xp2_v2 dir> -p 'test_xp2_*.py' -v
Covers, with VALID CONTROLS next to every reproduced bypass: the reference selftest (incl. the BF16-midpoint counterexample), the SASS gate (twin machine-code
claim), the analyzer's strict receipts and verdict rule (F1 profiler, F3 equivalence, F4 headline set, F5 finite/count/coverage, F7 identity), the windowed P4,
the strict nsys post-processor, the driver plumbing on a CPU mock rig, and the WHOLE job shell on fabricated sides (stub python / nsys / nvidia-smi): profiler
failure, P4 failure, shared deadline, process containment, valid control.
Hook: `python test_xp2_local.py --stub <script.py> <args...>` is the stub the job chain test puts in place of xp2_build.py / xp2_run.py."""
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import xp2_analyze as an  # noqa: E402
import xp2_ref as ref  # noqa: E402
import xp2_run as run  # noqa: E402

PY = sys.executable


def md5b(b: bytes) -> str:
    return hashlib.md5(b).hexdigest()


# ------------------------------------------------------------------------------------------------ fabricated receipts
def fake_sass(delta_ok=True, iso_ok=True, mutate_twin=False):
    lines = []
    for nb in run.NS:
        for g, tag in run.VARIANTS:
            lines.append(f"\tFunction : _ZN3xp211pair_kernelILi{nb}ELi{g}ELi{tag}EEEvPKf")
            ops = ["HMMA"] * 4 + ["LDSM"] * 2 + ["LDS"] * 3 + ["MUFU"] * ((5 if g == 1 else 4) if delta_ok else 3)
            ops += ["SHFL"] * (8 if g == 1 else 4) + ["FMUL"] * (20 if g == 1 else 4)
            if not iso_ok and g == 2:
                ops += ["LDS"]
            body = [f"        /*{i:04x}*/  {op}.X R1, R2 ;" for i, op in enumerate(ops)]
            body.append(f"        /*{len(ops):04x}*/  @!P0 MOV R7, 0x{nb}{g}{tag} ;")
            if mutate_twin and tag == 1 and g == 1 and nb == 1:
                body[0] = "        /*0000*/  HMMA.X R3, R2 ;"      # same opcode histogram, different operand
            lines += body
    return "\n".join(lines)


NUM_ROWS = [{"arm": run.aname(nb, g, t), "scenario": s, "chain": c, "ok": True, "ratio": 0.3, "K": 1024}
            for nb in run.NS for g in (1, 2) for t in (0, 1) for s in ref.SCENARIOS for c in ("A", "B")]


def fake_arms():
    return [{"name": run.aname(nb, g, tag), "occ": 2, "regs": 100, "NB": nb, "G": g, "TAG": tag} for nb in run.NS for g, tag in run.VARIANTS]


def smi_ts(t=None):
    return (t or datetime.now()).strftime("%Y/%m/%d %H:%M:%S.%f")[:-3]


def raw_block(b, ratio, twin_dev, base_scale, loss_nb, bad=None, reps=200, so="soB"):
    rnd = random.Random(5 + b)
    cells = {}
    ov = 7.0
    for nb in run.NS:
        for shape, base in (("short", 500.0), ("long", 1100.0)):
            net, gross = {}, {}
            for g, tag in run.VARIANTS:
                r = ratio if loss_nb != nb else 1 / ratio
                t0 = base * nb * base_scale * (1.0 if g == 1 else 1.0 / r) * ((1 + twin_dev) if tag else 1.0)
                sig = 0.004
                gs = [t0 * (1 + rnd.gauss(0, sig)) + ov for _ in range(reps)]
                gross[run.aname(nb, g, tag)] = gs
                net[run.aname(nb, g, tag)] = [x - ov for x in gs]
            cells[f"NB{nb}/{shape}"] = {"raw_net_us": net, "raw_gross_us": gross, "reps": reps}
    t = {"cells": cells, "arms": fake_arms(), "so_md5": so, "so_minb": 2, "block": b, "reps": reps, "overhead_us_before": ov, "overhead_us_after": ov,
         "windows": [{"cell": k, "start": "", "end": ""} for k in cells], "graph_numeric_errors": [],
         "graph_numerics": [{"arm": a["name"], "shape": s, "ok": True} for a in fake_arms() for s in ("short", "long")]}
    return t


def write_results(d: Path, pkg: Path, ratio=1.0, twin_dev=0.0, base_scale=1.0, loss_nb=None, hdl_iso=True, nb4_iso=False, p4_clock=1830.0,
                  mutate=None, alternating=None):
    """full valid receipt set (controls) with one-line mutations; `pkg` = the package dir whose MD5SUMS/kernel the analyzer re-hashes (monkeypatched)."""
    shutil.copy(pkg / "MD5SUMS", d / "MD5SUMS.pinned")
    kmd5 = md5b((pkg / "xp2_kernels.cu").read_bytes())
    for m, so in ((2, "soB"), (1, "soS")):
        (d / f"build_pins_minb{m}.json").write_text(json.dumps({"build": {"so_md5": so, "src_md5": kmd5, "minb": m}, "tools": {}}))
    iso = {nb: (nb in (1, 2) and hdl_iso) or (nb == 4 and nb4_iso) for nb in run.NS}
    sass_cfg = {str(nb): {"isolated": iso[nb], "reasons": [] if iso[nb] else ["STG differs"], "delta_g1_minus_g2": {"_total": 24 * nb}} for nb in run.NS}
    stat_cfg = {str(nb): {"static_isolated": True, "reasons": []} for nb in run.NS}
    for n, so, minb in (("static_gate_warm.json", "soB", 2), ("static_gate_measure1.json", "soB", 2), ("static_gate_measure2.json", "soB", 2),
                        ("static_gate_static_minb1.json", "soS", 1)):
        (d / n).write_text(json.dumps({"static": {"errors": [], "configs": stat_cfg}, "sass": {"pass": True, "fatal": [], "configs": sass_cfg}, "so_md5": so, "minb": minb}))
    for n in ("numerics_warm.json", "numerics_measure1.json", "numerics_measure2.json"):
        (d / n).write_text(json.dumps({"rows": NUM_ROWS, "errors": []}))
    t0 = datetime.now()
    for b in (1, 2):
        blk = raw_block(b, ratio, twin_dev, base_scale, loss_nb)
        if alternating:
            for cell in blk["cells"].values():
                for nm in list(cell["raw_gross_us"]):
                    if "_G2" in nm:
                        base = cell["raw_gross_us"][nm.replace("G2", "G1")]
                        cell["raw_gross_us"][nm] = [x / (1.2 if i % 2 else 0.8) for i, x in enumerate(base)]     # ratios alternate 1.2 / 0.8: wide CI
                        cell["raw_net_us"][nm] = [x - 7.0 for x in cell["raw_gross_us"][nm]]
        if mutate:
            mutate(b, blk)
        (d / f"raw_B{b}.json").write_text(json.dumps(blk))
        (d / f"p4_B{b}.json").write_text(json.dumps({"expect_sm": 1830.0, "expect_mem": 3201.0, "logs": [{"verdict": "VALID", "sm_max": p4_clock, "reason": "t"}]}))
        (d / f"clean_window_B{b}.json").write_text(json.dumps({"windows": [{"cell": k, "start": "", "end": ""} for k in blk["cells"]]}))
    ev = [{"nb": nb, "shape": sh, "arm": run.aname(nb, g, t), "rep": r} for r in range(6) for nb in run.NS for g, t in run.VARIANTS for sh in ("short", "long")]
    (d / "nsys_schedule.json").write_text(json.dumps({"events": ev, "so_md5": "soB", "nrep": 6}))
    cells = {f"NB{nb}/{sh}/{run.aname(nb, g, t)}": {"n": 6, "kernel_us_med": 100.0, "wait_before_us_med": 2.0, "flush_us_med": 60.0, "wait_after_us_med": 3.0}
             for nb in run.NS for g, t in run.VARIANTS for sh in ("short", "long")}
    (d / "nsys_kernels.json").write_text(json.dumps({"sequence_check": "PASS", "trace_errors": [], "cells": cells, "so_md5": "soB"}))


def make_pkg(root: Path) -> Path:
    pkg = root / "pkg"
    pkg.mkdir()
    for f in ("xp2_kernels.cu",):
        shutil.copy(HERE / f, pkg / f)
    (pkg / "MD5SUMS").write_text(f"{md5b((pkg / 'xp2_kernels.cu').read_bytes())}  xp2_kernels.cu\n")
    return pkg


class Analyzer(unittest.TestCase):
    def verdict(self, nsys_mut=None, file_mut=None, **kw):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            pkg = make_pkg(root)
            d = root / "res"
            d.mkdir()
            old = an.HERE
            an.HERE = pkg
            try:
                write_results(d, pkg, **kw)
                if nsys_mut:
                    p = d / "nsys_kernels.json"
                    j = json.loads(p.read_text())
                    nsys_mut(j)
                    p.write_text(json.dumps(j))
                if file_mut:
                    file_mut(d, pkg)
                out, cells, aa = an.analyze(d)
                an.write_outputs(d, out, cells, aa)
                self.assertTrue((d / "xp2_report.md").exists())
                return out
            finally:
                an.HERE = old

    # valid controls
    def test_control_gain(self):
        o = self.verdict(ratio=1.06)
        self.assertEqual(o["verdict"], "PAIR_GAIN", o["invalid"])

    def test_control_loss(self):
        self.assertEqual(self.verdict(ratio=0.93)["verdict"], "PAIR_LOSS")

    def test_control_equivalent_only_inside_band(self):
        o = self.verdict(ratio=1.003)
        self.assertEqual(o["verdict"], "PAIR_EQUIVALENT", o["invalid"])

    def test_control_mixed(self):
        self.assertEqual(self.verdict(ratio=1.06, loss_nb=2)["verdict"], "PAIR_MIXED")

    # F3: wide CI is never equivalence
    def test_wide_ci_unresolved_not_equivalent(self):
        o = self.verdict(alternating=True)
        self.assertEqual(o["verdict"], "PAIR_UNRESOLVED", o)

    # F4: headline set fixed, informational NB never decides, missing isolation is INVALID not neutral
    def test_nb4_only_gain_does_not_decide(self):
        def mut(b, blk):
            for sh in ("short", "long"):
                c = blk["cells"][f"NB4/{sh}"]
                for k in c["raw_gross_us"]:
                    if "_G2" in k:
                        c["raw_gross_us"][k] = [x / 1.1 for x in c["raw_gross_us"][k]]
                        c["raw_net_us"][k] = [x - 7.0 for x in c["raw_gross_us"][k]]
        o = self.verdict(ratio=1.0, nb4_iso=True, mutate=mut)
        self.assertEqual(o["verdict"], "PAIR_EQUIVALENT", o)
        self.assertEqual(o["cell_class"]["NB4/long"], "GAIN")

    def test_headline_not_isolated_invalid(self):
        self.assertEqual(self.verdict(ratio=1.0, hdl_iso=False)["verdict"], "INVALID")

    # F1: mandatory profiler
    def test_missing_nsys_invalid(self):
        self.assertEqual(self.verdict(ratio=1.06, file_mut=lambda d, p: (d / "nsys_kernels.json").unlink())["verdict"], "INVALID")

    def test_nsys_sequence_fail_invalid(self):
        self.assertEqual(self.verdict(ratio=1.06, nsys_mut=lambda j: j.update(sequence_check="FAIL: 3 vs 192"))["verdict"], "INVALID")

    def test_nsys_incomplete_cells_invalid(self):
        self.assertEqual(self.verdict(ratio=1.06, nsys_mut=lambda j: j["cells"].pop(next(iter(j["cells"]))))["verdict"], "INVALID")

    def test_nsys_other_so_invalid(self):
        self.assertEqual(self.verdict(ratio=1.06, file_mut=lambda d, p: (d / "nsys_schedule.json").write_text(
            json.dumps({**json.loads((d / "nsys_schedule.json").read_text()), "so_md5": "other"})))["verdict"], "INVALID")

    # F5: finite / counts / coverage
    def test_inf_sample_invalid(self):
        def mut(b, blk):
            blk["cells"]["NB1/long"]["raw_gross_us"]["NB1_G1"][3] = float("inf")
        self.assertEqual(self.verdict(ratio=1.06, mutate=mut)["verdict"], "INVALID")

    def test_nan_sample_invalid(self):
        def mut(b, blk):
            blk["cells"]["NB2/short"]["raw_net_us"]["NB2_G2"][0] = float("nan")
        self.assertEqual(self.verdict(ratio=1.06, mutate=mut)["verdict"], "INVALID")

    def test_wrong_sample_count_invalid(self):
        def mut(b, blk):
            for c in blk["cells"].values():
                for k in c["raw_gross_us"]:
                    c["raw_gross_us"][k] = c["raw_gross_us"][k][:60]
                    c["raw_net_us"][k] = c["raw_net_us"][k][:60]
        self.assertEqual(self.verdict(ratio=1.06, mutate=mut)["verdict"], "INVALID")

    def test_missing_arm_invalid(self):
        def mut(b, blk):
            blk["cells"]["NB1/short"]["raw_gross_us"].pop("NB1_G1_twin")
        self.assertEqual(self.verdict(ratio=1.06, mutate=mut)["verdict"], "INVALID")

    def test_numerics_coverage_invalid(self):
        def fm(d, p):
            j = json.loads((d / "numerics_measure2.json").read_text())
            j["rows"] = j["rows"][:-1]
            (d / "numerics_measure2.json").write_text(json.dumps(j))
        self.assertEqual(self.verdict(ratio=1.06, file_mut=fm)["verdict"], "INVALID")

    def test_graph_rows_invalid(self):
        def mut(b, blk):
            blk["graph_numerics"] = blk["graph_numerics"][:-1]
        self.assertEqual(self.verdict(ratio=1.06, mutate=mut)["verdict"], "INVALID")

    # identity / seal
    def test_other_so_invalid(self):
        def mut(b, blk):
            blk["so_md5"] = "different"
        self.assertEqual(self.verdict(ratio=1.06, mutate=mut)["verdict"], "INVALID")

    def test_pinned_manifest_mismatch_invalid(self):
        self.assertEqual(self.verdict(ratio=1.06, file_mut=lambda d, p: (d / "MD5SUMS.pinned").write_text("x\n"))["verdict"], "INVALID")

    def test_package_changed_invalid(self):
        self.assertEqual(self.verdict(ratio=1.06, file_mut=lambda d, p: (p / "xp2_kernels.cu").write_text("// edited"))["verdict"], "INVALID")

    # controls
    def test_aa_violation(self):
        self.assertEqual(self.verdict(ratio=1.06, twin_dev=0.03)["verdict"], "INVALID")

    def test_floor_violation(self):
        self.assertEqual(self.verdict(ratio=1.0, base_scale=0.05)["verdict"], "INVALID")

    def test_wrong_clock_expectation_invalid(self):
        def fm(d, p):
            for b in (1, 2):
                j = json.loads((d / f"p4_B{b}.json").read_text())
                j["expect_sm"] = 1980.0
                (d / f"p4_B{b}.json").write_text(json.dumps(j))
        self.assertEqual(self.verdict(ratio=1.06, file_mut=fm)["verdict"], "INVALID")

    def test_net_gross_disagreement_is_unresolved(self):
        def mut(b, blk):
            for sh in ("short", "long"):
                c = blk["cells"][f"NB1/{sh}"]
                for k in c["raw_net_us"]:
                    c["raw_net_us"][k] = [x - 600.0 + 7.0 if "NB1_G2" in k else x for x in c["raw_net_us"][k]]
        # shifting only the net samples of G2 by a large constant (a bad overhead) must break the gross==net agreement; the gross-vs-net identity check catches it first
        o = self.verdict(ratio=1.06, mutate=mut)
        self.assertEqual(o["verdict"], "INVALID")


class SassGate(unittest.TestCase):
    def test_pass(self):
        r = run.sass_gate(fake_sass())
        self.assertTrue(r["pass"], r["fatal"])
        self.assertTrue(all(c["isolated"] for c in r["configs"].values()))

    def test_confounded_loads(self):
        r = run.sass_gate(fake_sass(iso_ok=False))
        self.assertTrue(r["pass"])
        self.assertFalse(any(c["isolated"] for c in r["configs"].values()))

    def test_direction_fatal(self):
        self.assertFalse(run.sass_gate(fake_sass(delta_ok=False))["pass"])

    def test_same_histogram_mutated_operand_is_fatal(self):
        r = run.sass_gate(fake_sass(mutate_twin=True))
        self.assertFalse(r["pass"])
        self.assertTrue(any("A/A twin differs" in f for f in r["fatal"]), r["fatal"])


class Ref(unittest.TestCase):
    def test_selftest(self):
        self.assertTrue(ref.selftest())

    def test_midpoint_counterexample(self):
        la = ref.make_case("midpoint", 8, "A", 1)
        out = ref.model_run(1, 1, la)
        refv, cond, K = ref.ref_fp64(la)
        e = float(__import__("numpy").max(__import__("numpy").abs(out.astype("float64") - refv) / cond))
        self.assertGreater(e, ref.tau_v1(K))
        self.assertLess(e, ref.tau_for(la))


class P4(unittest.TestCase):
    def go(self, rows, windows, esm=1830.0, emem=3201.0):
        import xp2_p4 as p4
        with tempfile.TemporaryDirectory() as t:
            f = Path(t) / "smi.csv"
            f.write_text("\n".join(rows) + "\n")
            return p4.verdict(p4.parse(f), windows, esm, emem)

    def rows(self, t0, n, sm=1830, mem=3201, util=90, bits="0x0000000000000000"):
        from datetime import timedelta
        return [f"{smi_ts(t0 + timedelta(milliseconds=100 * i))}, {sm} MHz, {mem} MHz, {bits}, 300.00 W, {util} %" for i in range(n)]

    def test_control_valid(self):
        from datetime import timedelta
        t0 = datetime(2026, 10, 31, 12, 0, 0)
        v = self.go(self.rows(t0, 60), [{"cell": "c", "start": smi_ts(t0), "end": smi_ts(t0 + timedelta(seconds=6))}])
        self.assertEqual(v["verdict"], "VALID", v)

    def test_busy_samples_outside_window_do_not_count(self):
        from datetime import timedelta
        t0 = datetime(2026, 10, 31, 12, 0, 0)
        v = self.go(self.rows(t0, 60), [{"cell": "c", "start": smi_ts(t0 + timedelta(seconds=30)), "end": smi_ts(t0 + timedelta(seconds=31))}])
        self.assertEqual(v["verdict"], "INSUFFICIENT")

    def test_wrong_locked_clock_invalid(self):
        from datetime import timedelta
        t0 = datetime(2026, 10, 31, 12, 0, 0)
        v = self.go(self.rows(t0, 60, sm=1980), [{"cell": "c", "start": smi_ts(t0), "end": smi_ts(t0 + timedelta(seconds=6))}])
        self.assertEqual(v["verdict"], "INVALID")

    def test_slowdown_bit_invalid(self):
        from datetime import timedelta
        t0 = datetime(2026, 10, 31, 12, 0, 0)
        v = self.go(self.rows(t0, 60, bits="0x0000000000000004"), [{"cell": "c", "start": smi_ts(t0), "end": smi_ts(t0 + timedelta(seconds=6))}])
        self.assertEqual(v["verdict"], "INVALID")

    def test_bad_window_invalid(self):
        t0 = datetime(2026, 10, 31, 12, 0, 0)
        self.assertEqual(self.go(self.rows(t0, 60), [{"cell": "c", "start": "", "end": ""}])["verdict"], "INVALID")


def trace_csv(d: Path, n_events=None, drop_flush=False, two_streams=False, zero_dur=False, short_flush=False):
    sched = json.loads((d / "nsys_schedule.json").read_text())["events"]
    if n_events is not None:
        sched = sched[:n_events]
    rows = ['"Start (ns)","Duration (ns)","Strm","Name"']
    t = 1000.0
    for i, e in enumerate(sched):
        if not drop_flush:
            rows.append(f'{t:.0f},{20000 if short_flush else 60000},7,"void at::native::reduce_kernel"')
        rows.append(f'{t + 62000:.0f},{0 if zero_dur and i == 3 else 80000},{8 if two_streams and i == 5 else 7},"void xp2::pair_kernel<{e["nb"]}, {int(e["arm"].split("_G")[1][0])}, {1 if "twin" in e["arm"] else 0}>(float const*)"')
        t += 200000
    (d / "nsys_cuda_gpu_trace.csv").write_text("\n".join(rows) + "\n")


class Nsys(unittest.TestCase):
    def run_report(self, **kw):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            ev = [{"nb": nb, "shape": sh, "arm": run.aname(nb, g, tg), "rep": r} for r in range(6) for nb in run.NS for g, tg in run.VARIANTS for sh in ("short", "long")]
            (d / "nsys_schedule.json").write_text(json.dumps({"events": ev, "so_md5": "soB", "nrep": 6}))
            trace_csv(d, **kw)
            r = subprocess.run([PY, "-I", "-B", str(HERE / "xp2_nsys_report.py"), str(d)], capture_output=True, text=True)
            return r.returncode, json.loads((d / "nsys_kernels.json").read_text()), (d / "nsys_lanes.svg").exists()

    def test_control_pass_and_real_stream_lanes(self):
        rc, k, svg = self.run_report()
        self.assertEqual(rc, 0)
        self.assertEqual(k["sequence_check"], "PASS")
        self.assertEqual(len(k["cells"]), 32)
        self.assertTrue(all(c["n"] == 6 for c in k["cells"].values()))
        self.assertAlmostEqual(next(iter(k["cells"].values()))["wait_before_us_med"], 2.0)
        self.assertTrue(svg)

    def test_short_trace_fails(self):
        self.assertNotEqual(self.run_report(n_events=190)[0], 0)

    def test_missing_flush_fails(self):
        self.assertNotEqual(self.run_report(drop_flush=True)[0], 0)

    def test_two_streams_fail(self):
        self.assertNotEqual(self.run_report(two_streams=True)[0], 0)

    def test_zero_duration_fails(self):
        self.assertNotEqual(self.run_report(zero_dur=True)[0], 0)

    def test_short_flush_fails(self):
        self.assertNotEqual(self.run_report(short_flush=True)[0], 0)


try:
    import torch
except Exception:  # noqa: BLE001
    torch = None


class MockRig:
    """CPU stand-in for run.Rig: 'launches' run the lane model, exercising the driver's plumbing without a GPU."""

    def __init__(self, bug=None):
        import types
        self.bug = bug
        self.sms = 132
        self.torch = types.SimpleNamespace(cuda=types.SimpleNamespace(synchronize=lambda: None))
        self._b, self._state = {}, {}
        self.arms = [{"idx": i, "NB": 1, "G": g, "TAG": tag, "name": run.aname(1, g, tag), "QG": 8, "GW": 1, "occ": 2, "grid": 3, "regs": 100, "local": 0,
                      "smem": 1, "threads": 256} for i, (g, tag) in enumerate(run.VARIANTS)]

    def buffers(self, arm):
        n = arm["name"]
        if n not in self._b:
            self._b[n] = {"out": torch.zeros(3 * 8 * 8 * 64, dtype=torch.bfloat16), "chk": torch.zeros(3 * 256, dtype=torch.int32),
                          "meta": torch.zeros(3, dtype=torch.int32), "st": [object(), object()]}
        return self._b[n]

    def upload(self, S, V):
        return S, V

    def launch(self, arm, dS, dV, nt, reps, st_in=None, st_out=None, stream=None):
        import numpy as np
        b = self.buffers(arm)
        bug = self.bug if arm["name"] == "NB1_G2" else None
        w = self._state[id(st_in)] if st_in is not None else None
        for _ in range(reps):
            if st_in is None:
                w = ref.WarpModel(1, arm["G"], 0, bug)
            w.run_launch(dS, dV, nt)
            out = w.finalize()
        if st_out is not None:
            self._state[id(st_out)] = w
        o = np.broadcast_to(out[None, None], (3, 8, 8, 64)).copy()
        b["out"] = torch.from_numpy(o.reshape(-1)).to(torch.bfloat16)
        bits = (np.ascontiguousarray(out).view(np.uint32) >> 16)
        qs, ds = run.thread_maps(1)
        ck = (bits[qs, ds].sum(axis=1).astype(np.uint64) * reps) & 0xFFFFFFFF
        b["chk"] = torch.from_numpy(np.tile(np.tile(ck.astype(np.uint32), 8), 3).view(np.int32))
        b["meta"] = torch.full((3,), (1 << 8) | (arm["G"] << 4) | arm["TAG"], dtype=torch.int32)


@unittest.skipIf(torch is None, "torch not installed")
class Plumbing(unittest.TestCase):
    def go(self, bug=None):
        rig = MockRig(bug)
        rows, errs = [], []
        for arm in rig.arms[:3]:
            run.numerics_arm(rig, arm, rows, errs)
        run.agree_arms(rows, errs)
        return rows, errs

    def test_clean(self):
        rows, errs = self.go()
        self.assertEqual(errs, [])
        self.assertEqual(len(rows), 3 * len(ref.SCENARIOS) * 2)

    def test_injected_bug_is_reported(self):
        rows, errs = self.go("drop_tile2")
        self.assertTrue(any("NB1_G2" in e for e in errs), errs)


class FakeGraph:
    def __init__(self, arm, shape):
        self.arm, self.shape = arm, shape

    def replay(self):
        pass


class FakeTimer:
    """deterministic stand-in for xu.Timer: time per arm = base(NB, shape) x (G2 faster by 4%); overhead 7 us."""
    n = 0

    def __init__(self):
        self.rnd = random.Random(3)

    def measure_overhead(self, reps=60):
        return 7.0

    def time_graph(self, g):
        nb = g.arm["NB"]
        base = (500.0 if g.shape == "short" else 1100.0) * nb * (1.0 if g.arm["G"] == 1 else 1 / 1.04)
        return base * (1 + self.rnd.gauss(0, 0.003)) + 7.0


class Producer(unittest.TestCase):
    """the REAL do_timing loop (rounds, rotation, gross/net, windows) on fake graphs; its output must be accepted by the real analyzer: producer == consumer schema."""

    def test_do_timing_receipt_is_accepted_by_analyzer(self):
        import types
        rig = types.SimpleNamespace(arms=[{**a, "occ": 2, "idx": i} for i, a in enumerate(fake_arms())], upload=lambda S, V: (S, V))
        saved = (run.xu.Timer, run.build_graph, run.check_graph_output, run.xu.smi_timestamp)
        run.xu.Timer = FakeTimer
        run.build_graph = lambda rg, arm, shape, dS, dV: FakeGraph(arm, shape)
        run.check_graph_output = lambda rg, arm, shape, g, S, V, errs, rows: rows.append({"arm": arm["name"], "shape": shape, "ok": True, "ratio": 0.1, "K": 1, "out": None})
        run.xu.smi_timestamp = lambda: smi_ts()
        try:
            blocks = {b: run.do_timing(rig, reps=200, block=b) for b in (1, 2)}
        finally:
            run.xu.Timer, run.build_graph, run.check_graph_output, run.xu.smi_timestamp = saved
        t = blocks[1]
        self.assertEqual(len(t["windows"]), 8)
        self.assertEqual(len(t["graph_numerics"]), 32)
        c = t["cells"]["NB2/long"]
        self.assertEqual({len(v) for v in c["raw_net_us"].values()} | {len(v) for v in c["raw_gross_us"].values()}, {200})
        self.assertAlmostEqual(c["raw_gross_us"]["NB2_G1"][0] - c["raw_net_us"]["NB2_G1"][0], 7.0)
        with tempfile.TemporaryDirectory() as tt:
            root = Path(tt)
            pkg = make_pkg(root)
            d = root / "res"
            d.mkdir()
            write_results(d, pkg)
            for b in (1, 2):
                blk = blocks[b]
                blk.update({"arms": fake_arms(), "so_md5": "soB", "so_minb": 2})
                (d / f"raw_B{b}.json").write_text(json.dumps(blk))
            old = an.HERE
            an.HERE = pkg
            try:
                out, _, _ = an.analyze(d)
            finally:
                an.HERE = old
            self.assertEqual(out["verdict"], "PAIR_GAIN", out["invalid"])


# ------------------------------------------------------------------------------------------------ job chain on fabricated sides
def stub_main(argv):
    """stand-in for xp2_build.py / xp2_run.py: fabricates the receipts a successful step would write. FAIL_STAGE / HANG_STAGE env choose a failing / hanging step."""
    script = Path(argv[0]).name
    args = argv[1:]
    stage = None
    d = Path(os.environ["STUB_PKG"])
    if script == "xp2_build.py":
        out, minb = Path(args[0]), int(args[1])
        stage = f"build{minb}"
        gate(stage)
        so = b"soB" if minb == 2 else b"soS"
        (out / f"xp2_minb{minb}.so").write_bytes(so)
        (out / f"build_pins_minb{minb}.json").write_text(json.dumps({"build": {"so_md5": "soB" if minb == 2 else "soS", "src_md5": md5b((d / "xp2_kernels.cu").read_bytes()),
                                                                     "minb": minb}, "tools": {}}))
        print(f"XP2 BUILD OK minb={minb}")
        return 0
    mode = args[args.index("--mode") + 1]
    out = Path(args[args.index("--out") + 1])
    block = int(args[args.index("--block") + 1]) if "--block" in args else 0
    gate(mode if mode != "measure" else f"measure{block}")
    iso = {nb: nb in (1, 2) for nb in run.NS}
    sass_cfg = {str(nb): {"isolated": iso[nb], "reasons": [], "delta_g1_minus_g2": {"_total": 24 * nb}} for nb in run.NS}
    stat_cfg = {str(nb): {"static_isolated": True, "reasons": []} for nb in run.NS}

    def gatefile(name, so, minb):
        (out / name).write_text(json.dumps({"static": {"errors": [], "configs": stat_cfg}, "sass": {"pass": True, "fatal": [], "configs": sass_cfg}, "so_md5": so, "minb": minb}))
    if mode == "warm":
        gatefile("static_gate_warm.json", "soB", 2)
        (out / "numerics_warm.json").write_text(json.dumps({"rows": NUM_ROWS, "errors": []}))
    elif mode == "static":
        gatefile("static_gate_static_minb1.json", "soS", 1)
    elif mode == "measure":
        gatefile(f"static_gate_measure{block}.json", "soB", 2)
        (out / f"numerics_measure{block}.json").write_text(json.dumps({"rows": NUM_ROWS, "errors": []}))
        t0 = datetime.now()
        time.sleep(3.6)
        from datetime import timedelta
        wins = [{"cell": f"w{k}", "start": smi_ts(t0 + timedelta(milliseconds=450 * k)), "end": smi_ts(t0 + timedelta(milliseconds=450 * (k + 1)))} for k in range(8)]
        blk = raw_block(block, float(os.environ.get("STUB_RATIO", "1.06")), 0.0, 1.0, None)
        blk["windows"] = wins
        (out / f"raw_B{block}.json").write_text(json.dumps(blk))
        (out / f"clean_window_B{block}.json").write_text(json.dumps({"windows": wins}))
    elif mode == "nsys":
        ev = [{"nb": nb, "shape": sh, "arm": run.aname(nb, g, t), "rep": r} for r in range(6) for nb in run.NS for g, t in run.VARIANTS for sh in ("short", "long")]
        (out / "nsys_schedule.json").write_text(json.dumps({"events": ev, "so_md5": "soB", "nrep": 6}))
    print(f"stub {mode} ok")
    return 0


def gate(stage):
    if os.environ.get("HANG_STAGE") == stage:
        os.execvp("bash", ["bash", "-c", "exec -a XP2TESTHANG sleep 1000"])
    if os.environ.get("FAIL_STAGE") == stage:
        sys.exit(9)


class JobChain(unittest.TestCase):
    """the real xp2_job.sh / xp2_warm.sh on fabricated sides; real analyzer, real windowed P4, real nsys post-processor."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.repo = self.tmp / "repo"
        self.pkg = self.repo / "dev/research/h200_explore_2026-10-31/xp2_v2"
        self.pkg.mkdir(parents=True)
        for f in HERE.iterdir():
            if f.is_file() and f.suffix in (".py", ".cu", ".sh"):
                shutil.copy(f, self.pkg / f.name)
        files = sorted(f.name for f in self.pkg.iterdir() if f.is_file())
        (self.pkg / "MD5SUMS").write_text("".join(f"{md5b((self.pkg / n).read_bytes())}  {n}\n" for n in files))
        self.manifest = md5b((self.pkg / "MD5SUMS").read_bytes())
        self.bin = self.tmp / "bin"
        self.bin.mkdir()
        (self.bin / "stubpy").write_text(f"""#!/usr/bin/env bash
case "$(basename "$1")" in
  xp2_build.py|xp2_run.py) exec {PY} {Path(__file__).resolve()} --stub "$@";;
  *) exec {PY} -I -B "$@";;
esac
""")
        (self.bin / "nvidia-smi").write_text("""#!/usr/bin/env bash
case "$*" in
  *-lms*) while true; do echo "$(date '+%Y/%m/%d %H:%M:%S.%3N'), ${SMI_SM:-1830} MHz, 3201 MHz, 0x0000000000000000, 300.00 W, 90 %"; sleep 0.1; done;;
  *--query-gpu=timestamp\\ *|*--query-gpu=timestamp) date '+%Y/%m/%d %H:%M:%S.%3N';;
  *) echo fake-smi;;
esac
""")
        (self.bin / "nsys").write_text(f"""#!/usr/bin/env bash
[ "$FAIL_STAGE" = nsys_profile ] && [ "$1" = profile ] && exit 9
[ "$FAIL_STAGE" = nsys_stats ] && [ "$1" = stats ] && exit 9
if [ "$1" = profile ]; then
  while [ "$1" != "-o" ]; do shift; done; shift; rep="$1.nsys-rep"; shift; "$@"; rc=$?; echo rep > "$rep"; exit $rc
elif [ "$1" = stats ]; then
  while [ "$1" != "-o" ]; do shift; done; shift; pref="$1"; exec {PY} -I -B {Path(__file__).resolve()} --fake-trace "$pref"
fi
""")
        for f in self.bin.iterdir():
            f.chmod(0o755)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def job(self, script="xp2_job.sh", env=None, manifest=None, timeout=240):
        out = self.tmp / "out"
        e = dict(os.environ, PATH=f"{self.bin}:{os.environ['PATH']}", PY=str(self.bin / "stubpy"), NSYS=str(self.bin / "nsys"), OUT=str(out),
                 XP2_MANIFEST_MD5=manifest or self.manifest, STUB_PKG=str(self.pkg))
        e.update(env or {})
        r = subprocess.run(["bash", str(self.pkg / script)], capture_output=True, text=True, env=e, timeout=timeout)
        return r, out

    def test_control_full_chain(self):
        r, out = self.job()
        self.assertEqual(r.returncode, 0, r.stdout[-1500:] + r.stderr[-800:])
        self.assertIn("XP2 VERDICT PAIR_GAIN", (out / "verdict_line.txt").read_text())
        self.assertTrue((out / "JOB_STATUS").read_text().startswith("COMPLETE"))
        self.assertTrue((out / "nsys_lanes.svg").exists())

    def test_profiler_failure_is_not_success(self):                      # F1: the exact bypass Sol reproduced
        r, out = self.job(env={"FAIL_STAGE": "nsys_profile"})
        self.assertEqual(r.returncode, 3, r.stdout[-800:])
        self.assertFalse((out / "verdict_line.txt").exists())
        self.assertTrue((out / "JOB_STATUS").read_text().startswith("INVALID"))

    def test_nsys_stats_failure_is_not_success(self):
        r, out = self.job(env={"FAIL_STAGE": "nsys_stats"})
        self.assertEqual(r.returncode, 3)
        self.assertFalse((out / "verdict_line.txt").exists())

    def test_missing_nsys_binary_is_invalid(self):
        r, out = self.job(env={"NSYS": "nsys-does-not-exist"})
        self.assertEqual(r.returncode, 3)
        self.assertFalse((out / "verdict_line.txt").exists())

    def test_p4_invalid_stops_before_next_stage(self):                   # F7
        r, out = self.job(env={"SMI_SM": "1980"})
        self.assertEqual(r.returncode, 3)
        self.assertTrue((out / "measure_B1.log").exists())
        self.assertFalse((out / "measure_B2.log").exists(), "a later timing stage ran after an INVALID P4")

    def test_manifest_pin_required_and_checked(self):
        r, _ = self.job(manifest="0" * 32)
        self.assertEqual(r.returncode, 3)
        r2, _ = self.job(env={"XP2_MANIFEST_MD5": ""})
        self.assertEqual(r2.returncode, 3)

    def test_shared_deadline_budget_invalid(self):                       # F6
        r, out = self.job(env={"XP2_TOTAL_CAP": "70", "XP2_ANALYSIS_RESERVE": "60", "XP2_MIN_STAGE": "20"})
        self.assertEqual(r.returncode, 3)
        self.assertIn("left of the shared deadline", r.stdout + (out / "build2.log").read_text() if (out / "build2.log").exists() else r.stdout)

    def test_hung_step_is_killed_with_its_children(self):                # F6: containment
        t0 = time.time()
        r, out = self.job(env={"HANG_STAGE": "warm", "XP2_TOTAL_CAP": "70", "XP2_ANALYSIS_RESERVE": "62", "XP2_MIN_STAGE": "3"}, timeout=120)
        self.assertEqual(r.returncode, 3)
        self.assertLess(time.time() - t0, 60)
        left = subprocess.run(["pgrep", "-f", "XP2TESTHANG"], capture_output=True, text=True).stdout.strip()
        self.assertEqual(left, "", f"stray hung process survived the job: {left}")
        self.assertTrue((out / "JOB_STATUS").read_text().startswith("INVALID"))

    def test_signal_leaves_incomplete_and_no_strays(self):
        out = self.tmp / "out"
        e = dict(os.environ, PATH=f"{self.bin}:{os.environ['PATH']}", PY=str(self.bin / "stubpy"), NSYS=str(self.bin / "nsys"), OUT=str(out),
                 XP2_MANIFEST_MD5=self.manifest, STUB_PKG=str(self.pkg), HANG_STAGE="warm")
        p = subprocess.Popen(["bash", str(self.pkg / "xp2_job.sh")], env=e, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        time.sleep(6)
        p.terminate()
        p.wait(timeout=40)
        self.assertEqual(subprocess.run(["pgrep", "-f", "XP2TESTHANG"], capture_output=True, text=True).stdout.strip(), "")
        self.assertTrue((out / "JOB_STATUS").read_text().startswith(("INVALID", "INCOMPLETE")))

    def test_warm_only_control_and_failures(self):
        r, out = self.job("xp2_warm.sh")
        self.assertEqual(r.returncode, 0, r.stdout[-800:])
        self.assertIn("COMPLETE warm-only PASS", (out / "JOB_STATUS").read_text())
        shutil.rmtree(out)
        r, out = self.job("xp2_warm.sh", env={"FAIL_STAGE": "warm"})
        self.assertEqual(r.returncode, 3)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--stub":
        sys.exit(stub_main(sys.argv[2:]))
    if len(sys.argv) > 1 and sys.argv[1] == "--fake-trace":
        pref = Path(sys.argv[2])
        assert pref.name == "nsys", pref
        trace_csv(pref.parent)                      # writes <dir>/nsys_cuda_gpu_trace.csv = what `nsys stats -o <dir>/nsys` writes
        sys.exit(0)
    unittest.main()
