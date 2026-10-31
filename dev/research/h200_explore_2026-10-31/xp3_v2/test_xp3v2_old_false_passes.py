"""CPU reproduction of the XP3 v1 FALSE PASSES (review xp3_review_sol.md) using the sealed, UNEDITED v1 / common code, each followed by the
v2 control that must reject it (and a valid control that must still pass). No GPU: torch device calls are patched to CPU where v1 asks for
cuda. v1 files are only imported / run, never edited. Run with the judge venv python (torch, numpy)."""
import gc
import inspect
import json
import subprocess
import sys
import tempfile
import unittest
import weakref
from pathlib import Path

HERE = Path(__file__).resolve().parent
X = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(X / "xp3_compression"))
sys.path.insert(0, str(X / "common"))
sys.path.insert(0, str(X / "xp1_alu_headroom"))
import torch  # noqa: E402

import test_xp3_local as v1t  # noqa: E402  (v1 fabricator `fab`)
import xp3_analyze as v1an  # noqa: E402
import xp3_run as v1run  # noqa: E402
import xp_common as v1xc  # noqa: E402
import xp3v2_analyze as an  # noqa: E402
import xp3v2_fixtures as fx  # noqa: E402
import xp3v2_run as R  # noqa: E402
import xp3v2_spec as S  # noqa: E402
import test_xp3v2_core as core  # noqa: E402


class TestV1Analyzer(unittest.TestCase):
    def v1(self, mutate):
        with tempfile.TemporaryDirectory() as d:
            res = Path(d)
            v1t.fab(res)
            for b in (1, 2):
                p = res / f"raw_B{b}.json"
                raw = json.loads(p.read_text())
                mutate(raw)
                p.write_text(json.dumps(raw))
            out, _ = v1an.analyze(res)
            return out

    def test_v1_accepts_nan_inf_one_rep_and_missing_numerics(self):
        nan = float("nan")
        o = self.v1(lambda r: [r["cells"][k]["cold_net_us"].__setitem__("U4_C", [nan] * 100) for k in r["cells"] if k.startswith("zeros")])
        self.assertEqual((o["verdict"], o["invalid"]), ("NO_ENGAGEMENT", []))        # v1 false pass: scientific verdict on NaN
        o = self.v1(lambda r: [r["cells"][k]["cold_net_us"].__setitem__(n, [float("inf")] * 100) for k in r["cells"] if k.startswith("random") for n in ("U4_O1", "U4_O2")])
        self.assertEqual(o["invalid"], [])
        o = self.v1(lambda r: [c.__setitem__(s, {n: v[:1] for n, v in c[s].items()}) for c in r["cells"].values() for s in ("cold_net_us", "warm_net_us")])
        self.assertEqual(o["invalid"], [])
        with tempfile.TemporaryDirectory() as d:
            res = Path(d)
            v1t.fab(res)
            (res / "numerics_B1.json").write_text(json.dumps({"errors": []}))        # no rows, no byte checks
            self.assertEqual(v1an.analyze(res)[0]["invalid"], [])

    def test_v2_rejects_the_same_and_passes_the_valid_control(self):
        with tempfile.TemporaryDirectory() as d:
            res = Path(d) / "ok"
            fx.fab_result(res)
            out, _ = an.analyze(res)
            self.assertEqual(out["verdict"], "COMP_EQUIVALENT")                      # valid control
            p = res / "raw_B1.json"
            raw = json.loads(p.read_text())
            raw["cells"]["zeros/qkv_bf16"]["cold_gross_us"]["U4_C"] = [float("nan")] * S.REPS
            p.write_text(json.dumps(raw))
            self.assertEqual(an.analyze(res)[0]["verdict"], "INVALID")


class TestV1TimerCalibration(unittest.TestCase):
    def test_v1_subtracts_a_real_kernel_and_flips_a_class(self):
        src = inspect.getsource(v1xc.Timer.measure_overhead)
        self.assertIn("self._tmp.add_(1)", src)                                     # SOURCE: the 'empty' graph is a real add kernel
        gross_o, gross_c, calib = 20.0, 19.5, 5.0                                    # arithmetic example from the review, not hardware data
        net_o = [gross_o - calib] * 100
        net_c = [gross_c - calib] * 100
        v = [c / o for c, o in zip(net_c, net_o)]
        self.assertEqual(v1an.cls(*v1xc.percentile_ci(v)), "FASTER")                 # v1: 14.5/15.0 = 0.9667 -> FASTER
        gross = S_units = an.unit_ratios([gross_c] * 100, [gross_o] * 100)
        lo, hi = an.boot_ci(gross)
        self.assertEqual(an.cls_c(lo, hi), "EQUIVALENT")                             # v2: gross 0.975 stays inside the band
        t = inspect.getsource(R.Timer)
        self.assertNotIn("add_", t)
        self.assertNotIn("overhead", t)


class TestV1Probe(unittest.TestCase):
    """the actual v1 probe() boundary with injected driver results (torch device calls redirected to CPU)"""

    def setUp(self):
        self.saved = (torch.zeros, torch.randint, torch.empty)
        strip = lambda f: (lambda *a, **k: f(*a, **{x: y for x, y in k.items() if x != "device"}))   # noqa: E731
        torch.zeros, torch.randint, torch.empty = strip(self.saved[0]), strip(self.saved[1]), strip(self.saved[2])
        self.addCleanup(lambda: (setattr(torch, "zeros", self.saved[0]), setattr(torch, "randint", self.saved[1]),
                                 setattr(torch, "empty", self.saved[2])))
        torch.cuda.get_device_name = lambda i=0: "FAKE"

    class V1Vmm:
        def __init__(self, query=(0, [1, 1, 2097152, 2097152, 2097152, 2097152, 0, 0]), comp_rc=0, ord_rc=0, free_rc=0, copy_raises=False):
            self.q, self.comp_rc, self.ord_rc, self.free_rc, self.copy_raises = query, comp_rc, ord_rc, free_rc, copy_raises
            self.freed, self.allocated = [], []

        def query(self, dev=0):
            return self.q

        def alloc(self, size, compress, dev=0):
            rc = self.comp_rc if compress else self.ord_rc
            b = {"rc": rc, "err": "E" if rc else "OK", "stage": 2 if rc else 0, "ptr": 1, "handle": 2 + int(compress), "granted": int(compress),
                 "rounded": size, "requested_compress": int(compress)}
            if rc == 0:
                self.allocated.append(b["handle"])
            return b

        def free(self, b):
            self.freed.append(b["handle"])
            return self.free_rc

        def copy(self, dst, src, n):
            if self.copy_raises:
                raise RuntimeError("copy failed")
            ctypes_ok = True  # noqa: F841

    def probe(self, vmm):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            return v1run.probe(vmm, Path(d))

    def test_v1_calls_oom_invalid_value_and_not_initialized_a_STOP(self):
        for rc in (2, 1, 3):
            rec = self.probe(self.V1Vmm(comp_rc=rc))
            self.assertEqual(rec["verdict"], "STOP", rc)                              # v1 false: reported as 'unsupported' hardware
            with self.assertRaises(R.Invalid):
                R.classify_alloc({"rc": rc, "stage": 2, "granted": -1, "rollback_failures": 0}, True, core.NAMES.get)   # v2: INVALID

    def test_v1_negative_attribute_is_unsupported_and_vmm_zero_with_ordinary_failure_raises(self):
        rec = self.probe(self.V1Vmm(query=(0, [-1, 1, 0, 0, 0, 0, 0, 0])))
        self.assertEqual(rec["verdict"], "STOP")
        with self.assertRaises(R.Invalid):                                            # v2: a query ERROR is not an attribute value
            R.classify_capability(core.FakeVmm(query={"vmm_rc": 1, "vmm_value": -1}).query(), core.NAMES.get)
        with self.assertRaises(RuntimeError):                                         # v1: VMM=0 + natural ordinary failure -> RuntimeError
            self.probe(self.V1Vmm(query=(0, [0, 1, 0, 0, 0, 0, 0, 0]), ord_rc=801))
        vmm = core.FakeVmm(query={"vmm_value": 0})
        saved = (S.NMAX, S.SIZES, S.FLUSH_BYTES)
        S.NMAX, S.SIZES, S.FLUSH_BYTES = 1 << 16, [("o_bf16", 1 << 14), ("qkv_bf16", 1 << 15), ("pooler_bf16", 1 << 16)], 1 << 18
        try:
            status, rec2 = core.run_block(vmm=vmm)[0]
        finally:
            S.NMAX, S.SIZES, S.FLUSH_BYTES = saved
        self.assertEqual((status, vmm.n_alloc), ("STOP", 0))                          # v2: informative STOP, no allocation attempted

    def test_v1_ignores_free_failure_and_leaks_on_copy_failure(self):
        saved_equal = torch.equal
        torch.equal = lambda a, b: True                                               # the fake driver moves no bytes; the round trip is not the subject here
        try:
            rec = self.probe(self.V1Vmm(free_rc=1))
        finally:
            torch.equal = saved_equal
        self.assertEqual(rec["verdict"], "GRANTED")                                   # v1 false pass with a failing free
        v = self.V1Vmm(copy_raises=True)
        with self.assertRaises(RuntimeError):
            self.probe(v)
        self.assertEqual(v.freed, [])                                                 # v1: neither successful allocation freed
        self.assertEqual(len(v.allocated), 2)


class TestV1NsysOwnership(unittest.TestCase):
    def test_v1_do_nsys_drops_the_output_owners(self):
        parts = []

        class P:
            pass

        class G:
            def replay(self):
                pass

        class Env:
            torch = torch

            def graph(self, ds, kind, u, nb):
                p = P()
                parts.append(weakref.ref(p))
                return G(), p

        class T:
            ev = [None, None]

            def measure_overhead(self, n=0):
                pass

            def time_graph(self, g):
                pass

            def flush_l2(self):
                pass

        saved = (v1run.xc.Timer, torch.cuda.profiler.start, torch.cuda.profiler.stop, torch.cuda.synchronize)
        alive_at_stop = []
        v1run.xc.Timer = T
        torch.cuda.profiler.start = lambda: None
        torch.cuda.profiler.stop = lambda: (gc.collect(), alive_at_stop.append(sum(1 for r in parts if r() is not None)))
        torch.cuda.synchronize = lambda: None
        try:
            with tempfile.TemporaryDirectory() as d:
                v1run.do_nsys(Env(), Path(d))
        finally:
            v1run.xc.Timer, torch.cuda.profiler.start, torch.cuda.profiler.stop, torch.cuda.synchronize = saved
        self.assertEqual((len(parts), alive_at_stop), (4, [0]))                       # v1: 0/4 output owners alive while graphs replay


class TestV1NsysReport(unittest.TestCase):
    def run_v1_report(self, names, flush_kind):
        PY = sys.executable
        with tempfile.TemporaryDirectory() as d:
            res = Path(d)
            sched, rows, t = [], [], 1000
            for i in range(32):
                ds, kind = [("zeros", "O1"), ("zeros", "C"), ("judge_bf16", "O1"), ("judge_bf16", "C")][i % 4]
                sched.append({"dataset": ds, "kind": kind, "bytes": 67108864, "rep": i // 4, "arm": "U4_N0_M0"})
                rows.append([t, 5000, flush_kind]); t += 6000
                rows.append([t, 20000, names]); t += 22000
            (res / "nsys_schedule.json").write_text(json.dumps({"events": sched}))
            lines = ['"Start (ns)","Duration (ns)","Name"'] + [f'{a},{b},"{c}"' for a, b, c in rows]
            (res / "nsys_cuda_gpu_trace.csv").write_text("\n".join(lines) + "\n")
            p = subprocess.run([PY, "-B", "-I", str(X / "xp3_compression/xp3_nsys_report.py"), str(res)], capture_output=True, text=True,
                               cwd=str(X / "xp3_compression"))
            return p

    def test_v1_report_passes_32_readers_preceded_by_a_memcpy_not_a_flush(self):
        p = self.run_v1_report("_ZN3xp110alu_streamILi4ELi0ELi0ELi0EEEvPK4int4xPj", "[CUDA memcpy Device-to-Device]")
        self.assertEqual((p.returncode, "NSYS REPORT PASS" in p.stdout), (0, True), p.stdout + p.stderr)    # v1 false pass

    def test_v1_name_pattern_misses_the_real_cast_spelling_and_v2_accepts_it(self):
        import xp1_nsys_report as n1
        real = "void xp1::alu_stream<(int)4, (int)0, (int)0, (int)0>(const int4 *, long long, unsigned int *)"
        self.assertIsNone(n1.NAME_M.search(real))
        import xp3v2_nsys_report as nr
        self.assertEqual(nr.classify(real), ("reader", 4))

    def test_v2_rejects_the_memcpy_predecessor_trace_and_passes_the_valid_control(self):
        import xp3v2_nsys_report as nr
        with tempfile.TemporaryDirectory() as d:
            res = Path(d)
            fx.fab_trace(res, flush_sig=("dtod",))
            self.assertEqual(nr.evaluate(res)["status"], "FAIL")
            fx.fab_trace(res)
            self.assertEqual(nr.evaluate(res)["status"], "PASS")


if __name__ == "__main__":
    unittest.main()
