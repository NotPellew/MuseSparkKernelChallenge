"""CPU-only tests for XP1 v2: (1) the v1 bypasses the review found are REPRODUCED against the pinned v1 code, (2) the v2 code rejects each one,
(3) valid controls give the intended verdicts. No GPU, no compiler, no network."""
import json
import math
import os
import random
import subprocess
import sys
import tempfile
import time
import unittest
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "xp1_alu_headroom"))
import xp1v2_analyze as an  # noqa: E402
import xp1v2_common as c  # noqa: E402
import xp1v2_nsys_report as nr  # noqa: E402
import test_xp1_local as v1t  # noqa: E402  (the pinned v1 test file: fab() builds a v1-schema result dir)
import xp1_analyze as v1an  # noqa: E402  (the pinned v1 analyzer)

PY = sys.executable
T0 = 1_800_000_000.0                      # a fixed epoch; smi files are written in the local timezone of THIS host, like the box


def sass_text(mut_twin=False):
    out = []
    for u in (2, 4, 8):
        for tag in (0, 1):
            imm = "0xff" if (mut_twin and tag == 1 and u == 4) else "0x3c"
            out.append(f"\t\tFunction : _ZN3xp110alu_streamILi{u}ELi0ELi0ELi{tag}EEEvPK4int4xPj\n"
                       f"        /*0000*/                   LDC R1, c[0x0][0x28] ;                 /* 0x00000a00ff017b82 */\n"
                       f"                                                                          /* 0x000fe20000000800 */\n"
                       f"        /*0010*/                   LOP3.LUT R0, R1, R2, RZ, {imm}, !PT ;   /* 0x0000000201007212 */\n"
                       f"                                                                          /* 0x000fe200078e3cff */\n")
    return "".join(out)


def smi_lines(t0, t1, sm=1830, mem=3201, util=95, reasons=0, gap_at=None):
    lines, t = [], t0
    while t <= t1:
        if gap_at is None or not (gap_at[0] <= t <= gap_at[1]):
            ts = datetime.fromtimestamp(t).strftime("%Y/%m/%d %H:%M:%S.%f")[:-3]
            lines.append(f"{ts}, {sm} MHz, {mem} MHz, {reasons:#018x}, 300.00 W, {util} %")
        t += 0.1
    return "\n".join(lines) + "\n"


def fab2(res: Path, shape="hidden", short=False, nan_twin=False, only10=False, no_profile=False, bad_clock=None, bad_contract=False, aa=1.0,
         prof_contradict=False, so_swap=False, mut_twin=False, seed=1, drift=1.0, baseline=3.0):
    rnd = random.Random(seed)
    res.mkdir(exist_ok=True)
    (res / "build_pins.json").write_text(json.dumps({"build": {"so_md5": "aaa"}}))
    for nm in ("pre", "post"):
        (res / f"closure_{nm}.json").write_text(json.dumps({"ok": True, "manifest_md5": "m", "why": None}))
    arms_meta = [{"name": n, "regs": 32, "occ": 4, "grid": 528} for n in c.ARM_NAMES]
    for t in ("warm", "B1", "B2", "profile"):
        (res / f"proc_{t}.json").write_text(json.dumps({"so_md5_at_load": "bbb" if (so_swap and t == "B2") else "aaa", "mapped_in_process": True,
                                                        "sass_full_md5": "s", "emulation": {"torch_vs_numpy": "ok", "steps_checked": 32},
                                                        "t_process_start": T0 - 40}))
        (res / f"sass_gate_{t}.json").write_text(json.dumps({"pass": True, "errors": [], "rows": [{}] * 90}))
        rows = [{"size": "s", "ok": True}] * 540 + [{"pattern": p, "arms": 90, "ok": True} for p in "abcde"]
        (res / f"numerics_{t}.json").write_text(json.dumps({"rows": rows, "errors": []}))
        (res / f"sass_full_{t}.txt").write_text(sass_text(mut_twin and t == "B1"))
    names = c.ARM_NAMES[:10] if only10 else c.ARM_NAMES
    for b in (1, 2):
        sizes = {}
        for s, nb in c.SIZES:
            base = nb / 4.0e12 * 1e6 + 5.0
            raw = {}
            for n in names:
                u = int(n.split("_")[0][1:])
                N = int(n.split("_")[1][1:])
                f = 1.0
                if N and shape == "exposed" and N >= 9:
                    f = 1 + 0.01 * N
                if n.endswith("twin"):
                    f = aa
                raw[n] = [baseline + base * f * (1 + rnd.gauss(0, 0.003)) for _ in range(c.REPS)]
                if short:
                    raw[n] = raw[n][:1]
                if nan_twin and n.endswith("twin"):
                    raw[n] = [float("nan")] * c.REPS
            sizes[s] = {"bytes": nb, "gross_us": raw}
        w0 = T0 + (b - 1) * 100
        d = {"block": b, "reps": c.REPS, "sizes": sizes, "arms": [m for m in arms_meta if m["name"] in names], "so_md5": "aaa",
             "baseline_null_node_us": {"before": [baseline * (1 + rnd.gauss(0, .01)) for _ in range(c.BASE_BEFORE)],
                                       "mid": {s: [baseline] * c.BASE_MID for s, _ in c.SIZES},
                                       "after": [baseline * drift * (1 + rnd.gauss(0, .01)) for _ in range(c.BASE_BEFORE)]},
             "window": {"t0": w0, "t1": w0 + 30}}
        (res / f"raw_B{b}.json").write_text(json.dumps(d))
        sm, mem = bad_clock if bad_clock else (1830, 3201)
        (res / f"smi_B{b}.csv").write_text(smi_lines(w0 - 1, w0 + 31, sm, mem))
    (res / "smi_profile.csv").write_text(smi_lines(T0 - 41, T0 + 5, *(bad_clock or (1830, 3201))))
    ex = {"events": c.profile_schedule(), "window": {"t0": T0, "t1": T0 + 1}, "grids": {}}
    (res / "profile_executed.json").write_text(json.dumps(ex))
    cells = {}
    for e in c.profile_schedule():
        u, n, m, tg = e["idsig"]
        v = 1000.0 * (1 + rnd.gauss(0, 0.002))
        if n == 9 and prof_contradict:
            v *= 1.2
        elif n == 9 and shape == "exposed":
            v *= 1.09
        cells.setdefault(f"{e['size']}/{e['arm']}", []).append(v)
    if not no_profile:
        (res / "profile_contract.json").write_text(json.dumps({"pass": not bad_contract, "errors": ["x"] if bad_contract else [], "groups": 384}))
        (res / "profile_cells.json").write_text(json.dumps({"cells": cells}))


class TestV1BypassesThenV2(unittest.TestCase):
    def v2(self, **kw):
        with tempfile.TemporaryDirectory() as d:
            res = Path(d)
            fab2(res, **kw)
            out, cells = an.analyze(res, 1830, 3201)
            return out

    # ---------------- valid controls
    def test_control_hidden(self):
        o = self.v2()
        self.assertEqual(o["verdict"], "ALU9_HIDDEN", o["invalid"])
        self.assertEqual(o["h1_counts"]["cells"], 16)

    def test_control_exposed(self):
        self.assertEqual(self.v2(shape="exposed")["verdict"], "ALU9_EXPOSED")

    def test_profile_contradicting_timing_makes_cell_ambiguous(self):
        o = self.v2(prof_contradict=True)
        self.assertEqual(o["verdict"], "ALU9_MIXED")

    # ---------------- F3: completeness / finiteness / unrounded A/A  (v1 bypasses reproduced first)
    def test_f3_short_lists(self):
        with tempfile.TemporaryDirectory() as d:                      # v1: one sample per arm, metadata still says 100 -> verdict
            res = Path(d)
            v1t.fab(res)
            for b in (1, 2):
                j = json.loads((res / f"raw_B{b}.json").read_text())
                for sz in j["sizes"].values():
                    sz["raw_net_us"] = {k: v[:1] for k, v in sz["raw_net_us"].items()}
                (res / f"raw_B{b}.json").write_text(json.dumps(j))
            out, _ = v1an.analyze(res)
            self.assertEqual(out["verdict"], "ALU9_HIDDEN")           # BYPASS reproduced
        o = self.v2(short=True)
        self.assertEqual(o["verdict"], "INVALID")
        self.assertTrue(any("exactly 100 finite positive" in x for x in o["invalid"]))

    def test_f3_nan_twin(self):
        with tempfile.TemporaryDirectory() as d:
            res = Path(d)
            v1t.fab(res)
            for b in (1, 2):
                j = json.loads((res / f"raw_B{b}.json").read_text())
                for sz in j["sizes"].values():
                    for k in sz["raw_net_us"]:
                        if k.endswith("twin"):
                            sz["raw_net_us"][k] = [float("nan")] * 100
                (res / f"raw_B{b}.json").write_text(json.dumps(j))
            out, _ = v1an.analyze(res)
            self.assertEqual(out["verdict"], "ALU9_HIDDEN")
        o = self.v2(nan_twin=True)
        self.assertEqual(o["verdict"], "INVALID")
        self.assertTrue(any("finite positive" in x for x in o["invalid"]))

    def test_f3_only_ten_arms(self):
        self.assertEqual(self.v2(only10=True)["verdict"], "INVALID")

    def test_f3_aa_unrounded_boundary(self):
        o = self.v2(aa=1.0159)
        self.assertEqual(o["verdict"], "INVALID")
        self.assertTrue(any("A/A" in x for x in o["invalid"]))

    def test_f7_so_identity_and_twin_body(self):
        o = self.v2(so_swap=True)
        self.assertTrue(any("loaded .so md5" in x for x in o["invalid"]), o["invalid"])
        o = self.v2(mut_twin=True)
        self.assertTrue(any("twin bodies differ" in x for x in o["invalid"]), o["invalid"])

    # ---------------- F2: profile mandatory
    def test_f2_missing_or_failed_profile(self):
        with tempfile.TemporaryDirectory() as d:                      # v1 produced a verdict with no nsys artifact at all
            res = Path(d)
            v1t.fab(res)
            self.assertEqual(v1an.analyze(res)[0]["verdict"], "ALU9_HIDDEN")
        self.assertEqual(self.v2(no_profile=True)["verdict"], "INVALID")
        self.assertEqual(self.v2(bad_contract=True)["verdict"], "INVALID")

    # ---------------- F4: baseline
    def test_f4_baseline_drift_and_overnegative_net(self):
        o = self.v2(drift=1.5)
        self.assertTrue(any("drift" in x for x in o["invalid"]), o["invalid"])
        self.assertEqual(self.v2(baseline=3.0)["verdict"], "ALU9_HIDDEN")

    # ---------------- F5: clocks
    def test_f5_clocks(self):
        with tempfile.TemporaryDirectory() as d:                      # v1/P4: constant but wrong clocks are VALID
            sys.path.insert(0, str(HERE.parents[1] / "timing_table" / "tools"))
            import p4_validity
            f = Path(d) / "x.csv"
            f.write_text("\n".join(f"t, 900 MHz, 1000 MHz, 0x0000000000000000, 300 W, 90 %" for _ in range(20)))
            self.assertEqual(p4_validity.verdict(f)["verdict"], "VALID")
        o = self.v2(bad_clock=(900, 1000))
        self.assertEqual(o["verdict"], "INVALID")
        self.assertTrue(any("not at 1830/3201" in x for x in o["invalid"]))
        with tempfile.TemporaryDirectory() as d:                      # logger dead for 3 s inside the window
            f = Path(d) / "s.csv"
            f.write_text(smi_lines(T0, T0 + 30, gap_at=(T0 + 10, T0 + 13)))
            errs = c.clock_window_errors(c.parse_smi(f), T0 + 1, T0 + 29, what="t")
            self.assertTrue(any("gap" in e for e in errs))
            f.write_text(smi_lines(T0 + 5, T0 + 30))                  # logger started late
            self.assertTrue(c.clock_window_errors(c.parse_smi(f), T0, T0 + 29, what="t"))
            f.write_text(smi_lines(T0, T0 + 30, reasons=0x20))
            self.assertTrue(any("slowdown" in e for e in c.clock_window_errors(c.parse_smi(f), T0 + 1, T0 + 29, what="t")))
            f.write_text(smi_lines(T0, T0 + 30))
            self.assertEqual(c.clock_window_errors(c.parse_smi(f), T0 + 1, T0 + 29, what="t"), [])


TRACE_HDR = '"Start (ns)","Duration (ns)","CorrId","GrdX","GrdY","GrdZ","BlkX","BlkY","BlkZ","Device","Ctx","Strm","Name"\n'


def trace(n=None, extra=None, stream="7", neg=False, flush_name="void at::native::reduce_kernel<512, 1>(x)"):
    sched = c.profile_schedule()
    rows, t = [], 1_000_000.0
    for i, e in enumerate(sched[: n or len(sched)]):
        u, N, m, tg = e["idsig"]
        rows.append(f'{t},{100000},1,64,1,1,512,1,1,0,1,{stream},"{flush_name}"')
        t += 103000
        rows.append(f'{t},{-5 if (neg and i == 3) else 9000},1,528,1,1,512,1,1,0,1,{stream},"void xp1::alu_stream<{u}, {N}, {m}, {tg}>(int4 const*, long long, unsigned int*)"')
        t += 12000
        if extra and i == 2:
            rows.insert(-1, extra)
    return TRACE_HDR + "\n".join(rows) + "\n"


class TestTrace(unittest.TestCase):
    def run_report(self, text, executed_ok=True):
        d = Path(tempfile.mkdtemp())
        (d / "nsys_cuda_gpu_trace.csv").write_text(text)
        sched = c.profile_schedule()
        grids = {e["arm"]: 528 for e in sched}
        (d / "profile_executed.json").write_text(json.dumps({"events": sched if executed_ok else sched[:-1], "window": {"t0": 0, "t1": 1}, "grids": grids}))
        p = subprocess.run([PY, str(HERE / "xp1v2_nsys_report.py"), str(d)], capture_output=True, text=True)
        return p.returncode, d

    def test_valid_trace_and_outputs(self):
        rc, d = self.run_report(trace())
        self.assertEqual(rc, 0)
        self.assertTrue((d / "profile_lanes.svg").exists() and (d / "profile_ops.csv").exists())
        import xml.dom.minidom
        xml.dom.minidom.parse(str(d / "profile_lanes.svg"))
        self.assertIn("kernel us", (d / "profile_report.md").read_text())

    def test_foreign_stream_memcpy_negative_duration_and_counts(self):
        # v1 reproduction: a one-event schedule whose trace has a foreign-stream memcpy before an alu kernel of NEGATIVE duration passes v1's report
        d = Path(tempfile.mkdtemp())
        (d / "nsys_schedule.json").write_text(json.dumps({"events": [{"size": "o_bf16", "arm": "U4_N0_M0", "bytes": 16777216, "rep": 0}]}))
        (d / "nsys_cuda_gpu_trace.csv").write_text('"Start (ns)","Duration (ns)","Name"\n100,500,"[CUDA memcpy Host-to-Device]"\n'
                                                   '1000,-100,"void xp1::alu_stream<4, 0, 0, 0>(int4 const*, long long, unsigned int*)"\n')
        p = subprocess.run([PY, str(HERE.parent / "xp1_alu_headroom" / "xp1_nsys_report.py"), str(d)], capture_output=True, text=True)
        self.assertEqual(p.returncode, 0)                              # BYPASS reproduced against the pinned v1 report
        self.assertEqual(self.run_report(trace(stream="7", extra='1500,500,1,,,,,,,0,1,99,"[CUDA memcpy Host-to-Device]"'))[0], 3)   # v2: foreign memcpy
        self.assertEqual(self.run_report(trace(neg=True))[0], 3)       # v2: negative duration
        self.assertEqual(self.run_report(trace(n=383))[0], 3)          # v2: wrong count
        self.assertEqual(self.run_report(trace(flush_name="void memset_kernel"))[0], 3)   # v2: unexpected flush op
        self.assertEqual(self.run_report(trace(), executed_ok=False)[0], 3)               # v2: executed list differs from the fixed schedule


class TestTimerAndSass(unittest.TestCase):
    def test_flush_call_shape_is_valid_on_cpu(self):
        import torch
        x = torch.ones((64, 16), dtype=torch.float32)
        sink = torch.zeros(16)
        torch.sum(x, dim=0, out=sink)                                  # the v2 call pattern (CPU stand-in for the 256 MiB CUDA buffer)
        self.assertEqual(float(sink[0]), 64.0)
        with self.assertRaises(TypeError):
            torch.sum(x, out=torch.zeros(1))                          # the v1 call pattern that raised on the box

    def test_twin_body_gate_catches_immediate_change_v1_misses(self):
        sys.path.insert(0, str(HERE.parent / "xp1_alu_headroom"))
        arms = [{"U": u, "N": 0, "MIX": 0, "TAG": t} for u in (4,) for t in (0, 1)]
        g = c.x1.sass_gate(sass_text(mut_twin=True), arms)          # v1 histogram-only gate: opcode counts are equal, so it cannot see the change
        self.assertFalse(any("twin SASS differs" in e for e in g["errors"]))
        self.assertEqual(c.twin_body_errors(sass_text()), [])
        self.assertTrue(c.twin_body_errors(sass_text(mut_twin=True)))

    def test_fixed_inventories_and_schedule(self):
        self.assertEqual(len(c.ARM_NAMES), 90)
        s = c.profile_schedule()
        self.assertEqual(len(s), 4 * 8 * c.PROFILE_REPS)
        self.assertEqual(len({(e["size"], e["arm"]) for e in s}), 32)


if __name__ == "__main__":
    unittest.main()


class TestLauncherEarlyStops(unittest.TestCase):
    """The v2 launcher itself (containment is the reviewed warm-v2 module; its process-tree proofs live in xp1_warm_v2/test_launcher_cpu.py)."""

    def run_l(self, *extra, smi_clocks="1830, 3201"):
        d = Path(tempfile.mkdtemp())
        fake = d / "fake_smi.sh"
        fake.write_text(f'#!/bin/bash\nfor a in "$@"; do [[ "$a" == "--format=csv,noheader,nounits" ]] && echo "{smi_clocks}" && exit 0; done\necho fake\n')
        fake.chmod(0o755)
        p = subprocess.run([PY, str(HERE / "xp1v2_launcher.py"), "--out", str(d / "o"), "--nvidia-smi", str(fake), *extra],
                           capture_output=True, text=True, timeout=120)
        return p.returncode, p.stdout, d / "o"

    def seal(self):
        import hashlib
        return hashlib.md5((HERE / "MD5SUMS").read_bytes()).hexdigest()

    def test_wrong_seal(self):
        rc, out, _ = self.run_l("--seal", "0" * 32)
        self.assertEqual(rc, 3)
        self.assertIn("closure before start", out)

    def test_clock_precondition(self):
        rc, out, o = self.run_l("--seal", self.seal(), smi_clocks="1980, 3201")
        self.assertEqual(rc, 3)
        self.assertIn("clock precondition", out)
        self.assertTrue((o / "launcher_receipt.json").exists())
        self.assertEqual(json.loads((o / "launcher_receipt.json").read_text())["descendants_at_exit"], [])
