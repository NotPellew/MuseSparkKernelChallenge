#!/usr/bin/env python3
"""XP2 CPU unit tests (no GPU, numpy only):  python3 -I -m unittest discover -s <xp2 dir> -p 'test_xp2_*.py' -v
Covers: the reference selftest, the SASS gate on fabricated SASS, the analyzer's verdict rule on fabricated raw timing
(gain / loss / neutral / A-A violation / floor violation / bad clock / confounded config), and the nsys post-processor on a fabricated trace."""
import json
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import xp2_analyze as an  # noqa: E402
import xp2_ref as ref  # noqa: E402
import xp2_run as run  # noqa: E402


def fake_sass(delta_ok=True, iso_ok=True):
    lines = []
    for nb in run.NS:
        for g, tag in run.VARIANTS:
            lines.append(f"\tFunction : _ZN3xp211pair_kernelILi{nb}ELi{g}ELi{tag}EEEvPKf")
            ops = ["HMMA"] * 4 + ["LDSM"] * 2 + ["LDS"] * 3 + ["MUFU"] * (5 if g == 1 else 4) * (1 if delta_ok else 0) + ["MUFU"] * (0 if delta_ok else 3)
            ops += ["SHFL"] * (8 if g == 1 else 4) + ["FMUL"] * (20 if g == 1 else 4)
            if not iso_ok and g == 2:
                ops += ["LDS"]
            for i, op in enumerate(ops):
                lines.append(f"        /*{i:04x}*/  {op}.X R1, R2 ;")
    return "\n".join(lines)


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
        r = run.sass_gate(fake_sass(delta_ok=False))
        self.assertFalse(r["pass"])


def write_results(d: Path, ratio=1.0, twin_dev=0.0, nb_iso=(1, 2), clk_valid=True, base_scale=1.0, loss_nb=None):
    rnd = random.Random(5)
    arms = []
    for nb in run.NS:
        for g, tag in run.VARIANTS:
            arms.append({"name": run.aname(nb, g, tag), "occ": 2, "regs": 100, "NB": nb, "G": g, "TAG": tag})
    for b in (1, 2):
        cells = {}
        for nb in run.NS:
            for shape, base in (("short", 500.0), ("long", 1100.0)):
                raw = {}
                for g, tag in run.VARIANTS:
                    t0 = base * nb * base_scale * (1.0 if g == 1 else 1.0 / (ratio if loss_nb != nb else 1 / ratio))
                    if tag:
                        t0 *= 1 + twin_dev
                    raw[run.aname(nb, g, tag)] = [t0 * (1 + rnd.gauss(0, 0.004)) for _ in range(60)]
                cells[f"NB{nb}/{shape}"] = {"raw_net_us": raw, "reps": 60}
        (d / f"raw_B{b}.json").write_text(json.dumps({"cells": cells, "arms": arms, "so_md5": "x" * 32, "graph_numeric_errors": []}))
        (d / f"p4_B{b}.json").write_text(json.dumps({"logs": [{"verdict": "VALID" if clk_valid else "INVALID", "sm_max": 1830.0, "reason": "t"}]}))
    sass_cfg = {str(nb): {"isolated": nb in nb_iso, "reasons": [] if nb in nb_iso else ["STG differs"],
                          "delta_g1_minus_g2": {"_total": 24 * nb}} for nb in run.NS}
    stat_cfg = {str(nb): {"static_isolated": True, "reasons": []} for nb in run.NS}
    for n in ("static_gate_warm.json", "static_gate_measure1.json", "static_gate_measure2.json", "static_gate_static_minb1.json"):
        (d / n).write_text(json.dumps({"static": {"errors": [], "configs": stat_cfg}, "sass": {"pass": True, "fatal": [], "configs": sass_cfg},
                                       "so_md5": "x" * 32}))
    for n in ("numerics_warm.json", "numerics_measure1.json", "numerics_measure2.json"):
        (d / n).write_text(json.dumps({"rows": [{"ratio": 0.5}], "errors": []}))


class Analyzer(unittest.TestCase):
    def verdict(self, **kw):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            write_results(d, **kw)
            out, cells, aa = an.analyze(d)
            an.write_outputs(d, out, cells, aa)
            self.assertTrue((d / "xp2_report.md").exists())
            return out

    def test_gain(self):
        self.assertEqual(self.verdict(ratio=1.06)["verdict"], "PAIR_GAIN")

    def test_neutral(self):
        self.assertEqual(self.verdict(ratio=1.005)["verdict"], "PAIR_NEUTRAL")

    def test_loss(self):
        self.assertEqual(self.verdict(ratio=0.93)["verdict"], "PAIR_LOSS")

    def test_mixed(self):
        o = self.verdict(ratio=1.06, loss_nb=2)
        self.assertEqual(o["verdict"], "PAIR_MIXED")

    def test_confounded_excluded(self):
        o = self.verdict(ratio=1.06, nb_iso=())
        self.assertEqual(o["verdict"], "PAIR_NEUTRAL")           # all configs confounded: no isolated cell, so no gain/loss claim

    def test_aa_violation(self):
        self.assertEqual(self.verdict(ratio=1.06, twin_dev=0.03)["verdict"], "INVALID")

    def test_floor_violation(self):
        self.assertEqual(self.verdict(ratio=1.0, base_scale=0.05)["verdict"], "INVALID")

    def test_bad_clock(self):
        self.assertEqual(self.verdict(ratio=1.06, clk_valid=False)["verdict"], "INVALID")


class Ref(unittest.TestCase):
    def test_selftest(self):
        self.assertTrue(ref.selftest())

    def test_tau_monotone(self):
        self.assertLess(ref.tau(128), ref.tau(65536))
        self.assertGreater(ref.tau(128), 2 ** -8)


class Nsys(unittest.TestCase):
    def test_sequence(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            sched = [{"nb": 1, "shape": "long", "arm": "NB1_G1", "rep": 0}, {"nb": 1, "shape": "long", "arm": "NB1_G2", "rep": 0}]
            (d / "nsys_schedule.json").write_text(json.dumps({"events": sched}))
            rows = ['"Start (ns)","Duration (ns)","Name"']
            t0 = 1000
            for g in (1, 2):
                rows.append(f'{t0},50000,"void at::native::reduce_kernel"')
                rows.append(f'{t0 + 52000},800000,"void xp2::pair_kernel<1, {g}, 0>(float const*, __nv_bfloat16 const*)"')
                t0 += 900000
            (d / "nsys_cuda_gpu_trace.csv").write_text("\n".join(rows) + "\n")
            r = subprocess.run([sys.executable, "-I", str(HERE / "xp2_nsys_report.py"), str(d)], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            k = json.loads((d / "nsys_kernels.json").read_text())
            self.assertEqual(k["sequence_check"], "PASS")
            self.assertAlmostEqual(k["cells"]["NB1/long/NB1_G1"]["wait_before_us_med"], 2.0)


try:
    import torch
except Exception:  # noqa: BLE001
    torch = None


class MockRig:
    """CPU stand-in for run.Rig: 'launches' run the lane model, so the driver's plumbing (state chain, identity stamp, cross-CTA / cross-warp
    invariants, per-thread checksum vs the host's thread map, bound check, arm agreement) is exercised without a GPU."""

    def __init__(self, bug=None):
        import types
        self.bug = bug
        self.sms = 132
        self.torch = types.SimpleNamespace(cuda=types.SimpleNamespace(synchronize=lambda: None))
        self._b, self._state = {}, {}
        self.arms = []
        for nb in (1,):
            for i, (g, tag) in enumerate(run.VARIANTS):
                self.arms.append({"idx": i, "NB": nb, "G": g, "TAG": tag, "name": run.aname(nb, g, tag), "QG": 8, "GW": 1, "occ": 2,
                                  "grid": 3, "regs": 100, "local": 0, "smem": 1, "threads": 256})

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
        w = ref.WarpModel(1, arm["G"], 0, self.bug if arm["name"] == "NB1_G2" else None)
        if st_in is not None:
            w = self._state[id(st_in)]
        for _ in range(reps):
            if st_in is None:
                w = ref.WarpModel(1, arm["G"], 0, self.bug if arm["name"] == "NB1_G2" else None)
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
        for arm in rig.arms[:3]:                      # G1, G1 twin, G2
            run.numerics_arm(rig, arm, rows, errs)
        run.agree_arms(rows, errs)
        return rows, errs

    def test_clean(self):
        rows, errs = self.go()
        self.assertEqual(errs, [])
        self.assertEqual(len(rows), 3 * 12)

    def test_injected_bug_is_reported(self):
        rows, errs = self.go("drop_tile2")
        self.assertTrue(any("NB1_G2" in e for e in errs), errs)


if __name__ == "__main__":
    unittest.main()
