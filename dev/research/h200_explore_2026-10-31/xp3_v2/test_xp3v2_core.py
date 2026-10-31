"""CPU-only tests of the XP3 v2 runner logic (no CUDA, no GPU): strict classification, ownership/cleanup, gross timing, graph/output retention,
numerics poison checks, schedule, balance. Run: CUDA_VISIBLE_DEVICES= python -B -I -m unittest test_xp3v2_core  (judge venv, torch+numpy)."""
import ctypes
import gc
import sys
import unittest
import weakref
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402
import torch  # noqa: E402

import xp3v2_run as R  # noqa: E402
import xp3v2_spec as S  # noqa: E402

NAMES = {0: "CUDA_SUCCESS", 1: "CUDA_ERROR_INVALID_VALUE", 2: "CUDA_ERROR_OUT_OF_MEMORY", 3: "CUDA_ERROR_NOT_INITIALIZED",
         801: "CUDA_ERROR_NOT_SUPPORTED", 999: "CUDA_ERROR_UNKNOWN"}


def small_spec(testcase):
    saved = (S.NMAX, S.SIZES, S.FLUSH_BYTES)
    S.NMAX, S.SIZES, S.FLUSH_BYTES = 1 << 16, [("o_bf16", 1 << 14), ("qkv_bf16", 1 << 15), ("pooler_bf16", 1 << 16)], 1 << 18
    testcase.addCleanup(lambda: (setattr(S, "NMAX", saved[0]), setattr(S, "SIZES", saved[1]), setattr(S, "FLUSH_BYTES", saved[2])))


class FakeVmm:
    def __init__(self, **kw):
        self.kw, self.live, self.freed, self.mem, self.n_alloc, self.n_copy, self.free_calls = kw, {}, [], {}, 0, 0, []
        self._next = 1

    def name(self, c):
        return NAMES.get(c, f"CODE_{c}")

    def query(self, dev=0):
        q = {"call_rc": 0, "vmm_rc": 0, "vmm_value": 1, "comp_rc": 0, "comp_value": 1, "gran_min_ord_rc": 0, "gran_min_ord": 4096,
             "gran_rec_ord_rc": 0, "gran_rec_ord": 4096, "gran_min_comp_rc": 0, "gran_min_comp": 4096, "gran_rec_comp_rc": 0, "gran_rec_comp": 4096}
        q.update(self.kw.get("query", {}))
        return q

    def alloc(self, size, compress, dev=0):
        self.n_alloc += 1
        base = {"rc": 0, "stage": 0, "ptr": 0, "handle": 0, "granted": 1 if compress else 0, "rounded": size, "gran": 4096,
                "requested": int(bool(compress)), "rollback_failures": 0}
        ov = self.kw.get("alloc_compress" if compress else "alloc_ordinary", {})
        base.update(ov)
        if base["rc"] == 0:
            t = torch.zeros(size, dtype=torch.uint8)
            h = self._next
            self._next += 1
            base.update(ptr=t.data_ptr(), handle=h)
            self.mem[h] = t
            self.live[h] = True
        return base

    def free(self, b):
        self.free_calls.append(b["handle"])
        rc = self.kw.get("free_rc", 0)
        if rc == 0:
            self.live.pop(b["handle"], None)
        return {"unmap": rc, "addrfree": 0, "release": 0}

    def copy(self, dst, src, n):
        self.n_copy += 1
        if self.kw.get("copy_fail_at") == self.n_copy:
            return {"copy": 1, "sync": 0}
        ctypes.memmove(dst, src, n)
        return {"copy": 0, "sync": 0}


class FakeGraph:
    def __init__(self, fn):
        self.fn, self.was_reset = fn, False

    def replay(self):
        self.fn()

    def reset(self):
        self.was_reset = True


class FakeGpu:
    def __init__(self, times=None, on_sync=None):
        self.times = times
        self.i = 0
        self.on_sync = on_sync
        self.prof = []

    def sync(self):
        if self.on_sync:
            self.on_sync()

    def stream(self):
        return 0

    def capture(self, fn):
        return FakeGraph(fn)

    def events(self):
        class E:
            def record(self_):
                pass
        return [E(), E()]

    def elapsed_us(self, a, b):
        if self.times is None:
            return 20.0
        v = self.times[self.i % len(self.times)]
        self.i += 1
        return v

    def profiler(self, on):
        self.prof.append(on)


class FakeRig:
    """emulates the reader: part[0] = XOR of all words read, the rest of the grid = 0 (so zeros-data partials are all 0)"""
    sms = 4

    def __init__(self, broken=None, dead=False):
        self.arm = {u: {"U": u, "grid": 8, "idx": u} for u in S.READERS}
        self.broken, self.dead = broken, dead

    def launch(self, u, ptr, n16, part_ptr, stream):
        if self.dead:
            return
        words = np.frombuffer(ctypes.string_at(ptr, n16 * 16), dtype=np.int32)
        x = int(np.bitwise_xor.reduce(words)) if words.size else 0
        if self.broken == "wrong":
            x ^= 1
        grid = self.arm[u]["grid"]
        arr = (ctypes.c_int32 * grid).from_address(part_ptr)
        for i in range(grid):
            arr[i] = 0
        arr[0] = x
        if self.broken == "zeros_partial" and x == 0:
            arr[3] = 5


def data_fn():
    g = torch.Generator().manual_seed(1)
    data = {"zeros": torch.zeros(S.NMAX, dtype=torch.uint8), "random": torch.randint(0, 256, (S.NMAX,), dtype=torch.uint8, generator=g),
            "judge_bf16": torch.randint(0, 256, (S.NMAX,), dtype=torch.uint8, generator=g)}
    return data, {k: {"md5": "x" * 32, "bytes": S.NMAX} for k in data}


def run_block(vmm=None, rig=None, gpu=None, mode="measure", block=1, reps=4, **kw):
    vmm = vmm or FakeVmm()
    return R.do_block(torch=torch, gpu=gpu or FakeGpu(), vmm=vmm, rig=rig or FakeRig(), device="cpu", mode=mode, block=block, reps=reps,
                      warm_rounds=1, nsys_reps=2, data_fn=data_fn, **kw), vmm


class TestFlushApi(unittest.TestCase):
    def test_v1_scalar_out_overload_is_a_typeerror_and_v2_works(self):
        x, out = torch.ones(1024), torch.zeros(1)
        with self.assertRaises(TypeError):
            torch.sum(x, out=out)                       # the XP1/XP2/XP3-v1 shared helper bug (reproduced on CPU)
        R.flush_sum(torch, x, out)
        self.assertEqual(float(out[0]), 1024.0)
        self.assertEqual(tuple(out.shape), (1,))


class TestClassification(unittest.TestCase):
    def cap(self, **kw):
        q = FakeVmm(query=kw).query()
        return R.classify_capability(q, NAMES.get)

    def test_valid(self):
        self.assertEqual(self.cap()["vmm_value"], 1)

    def test_unsupported_signals(self):
        for kw in ({"vmm_value": 0}, {"comp_value": 0}, {"vmm_rc": 801, "vmm_value": -1}, {"comp_rc": 801, "comp_value": -1},
                   {"gran_min_comp_rc": 801}, {"gran_rec_comp_rc": 801}):
            with self.assertRaises(R.Unsupported, msg=kw):
                self.cap(**kw)

    def test_everything_else_is_invalid(self):
        for kw in ({"call_rc": 1001}, {"call_rc": 1000}, {"vmm_rc": 1}, {"comp_rc": 3}, {"comp_rc": 2}, {"vmm_value": 2}, {"comp_value": 5},
                   {"gran_min_ord_rc": 801}, {"gran_rec_ord_rc": 1}, {"gran_rec_comp_rc": 2}, {"gran_min_ord": 0}, {"comp_rc": 999}):
            with self.assertRaises(R.Invalid, msg=kw):
                self.cap(**kw)

    def alloc(self, compress, **kw):
        b = {"rc": 0, "stage": 0, "granted": 1 if compress else 0, "rollback_failures": 0}
        b.update(kw)
        return R.classify_alloc(b, compress, NAMES.get)

    def test_alloc_matrix(self):
        self.assertIsNone(self.alloc(True))
        self.assertIsNone(self.alloc(False))
        for stage in (1, 2, 3, 4, 5):
            with self.assertRaises(R.Unsupported):
                self.alloc(True, rc=801, stage=stage)
        with self.assertRaises(R.Unsupported):
            self.alloc(True, granted=0)
        for rc in (1, 2, 3, 999):                       # INVALID_VALUE, OOM, NOT_INITIALIZED, unknown: v1 reported all of these as STOP
            with self.assertRaises(R.Invalid, msg=rc):
                self.alloc(True, rc=rc, stage=2)
        with self.assertRaises(R.Invalid):
            self.alloc(True, rc=801, stage=6)
        with self.assertRaises(R.Invalid):
            self.alloc(False, rc=801, stage=2)
        with self.assertRaises(R.Invalid):
            self.alloc(False, granted=1)                # ordinary buffer must read back type 0
        with self.assertRaises(R.Invalid):
            self.alloc(True, granted=2)
        with self.assertRaises(R.Invalid):
            self.alloc(True, rc=801, stage=2, rollback_failures=1)


class TestBlock(unittest.TestCase):
    def setUp(self):
        small_spec(self)

    def test_complete_block_counts_and_cleanup(self):
        (status, rec), vmm = run_block()
        self.assertEqual(status, "COMPLETE", rec["why"])
        self.assertEqual(len(rec["alloc"]), 9)
        self.assertEqual(len(rec["byte_checks_pre"]), 9)
        self.assertEqual(len(rec["byte_checks_post"]), 9)
        self.assertEqual(len(rec["numerics_pre"]), 54)
        self.assertEqual(len(rec["numerics_post"]), 54)
        self.assertEqual(set(rec["cells"]), set(S.cell_keys()))
        for c in rec["cells"].values():
            self.assertEqual(set(c["cold_gross_us"]), set(S.series_names()))
            self.assertTrue(all(len(v) == 4 for v in c["cold_gross_us"].values()))
        self.assertTrue(rec["cleanup"]["all_ok"])
        self.assertEqual(rec["cleanup"]["graphs_reset"], 54)
        self.assertEqual(vmm.live, {})
        self.assertEqual(vmm.free_calls, sorted(vmm.free_calls, reverse=True))     # reverse registration order

    def test_gross_samples_are_stored_untouched(self):
        times = [10.0 + i * 0.001 for i in range(7)]
        gpu = FakeGpu(times=times)
        (status, rec), _ = run_block(gpu=gpu)
        self.assertEqual(status, "COMPLETE", rec["why"])
        flat = [x for c in rec["cells"].values() for v in c["cold_gross_us"].values() for x in v]
        self.assertTrue(set(flat) <= set(times))       # nothing subtracted, nothing derived
        self.assertFalse(hasattr(R.Timer, "measure_overhead"))

    def test_copy_failure_still_frees_every_successful_allocation(self):
        vmm = FakeVmm(copy_fail_at=3)                  # fail on the third driver copy (third allocation, registered before its fill)
        (status, rec), vmm = run_block(vmm=vmm)
        self.assertEqual(status, "INVALID")
        self.assertIn("driver copy failed", rec["why"])
        self.assertEqual(vmm.live, {})
        self.assertEqual(len(rec["cleanup"]["vmm"]["buffers"]), 3)   # the allocation whose fill failed is owned too
        self.assertTrue(rec["cleanup"]["all_ok"])

    def test_property_mismatch_is_registered_then_freed(self):
        (status, rec), vmm = run_block(vmm=FakeVmm(alloc_ordinary={"granted": 1}))
        self.assertEqual(status, "INVALID")
        self.assertEqual(vmm.live, {})
        self.assertEqual(len(rec["cleanup"]["vmm"]["buffers"]), 1)

    def test_free_failure_is_invalid_and_reported(self):
        (status, rec), _ = run_block(vmm=FakeVmm(free_rc=1))
        self.assertEqual(status, "INVALID")
        self.assertFalse(rec["cleanup"]["all_ok"])
        self.assertIn("cleanup failure", rec["why"])

    def test_unsupported_compress_is_stop_and_ordinary_cleaned(self):
        (status, rec), vmm = run_block(vmm=FakeVmm(alloc_compress={"rc": 801, "stage": 2}))
        self.assertEqual(status, "STOP")
        self.assertEqual(rec["stop"]["boundary"], "alloc_stage_2")
        self.assertEqual(vmm.live, {})

    def test_not_granted_is_stop(self):
        (status, rec), _ = run_block(vmm=FakeVmm(alloc_compress={"granted": 0}))
        self.assertEqual((status, rec["stop"]["boundary"]), ("STOP", "not_granted"))

    def test_oom_is_invalid_not_stop(self):
        (status, _), _ = run_block(vmm=FakeVmm(alloc_compress={"rc": 2, "stage": 2}))
        self.assertEqual(status, "INVALID")

    def test_numerics_poison_and_checksum_gates(self):
        for broken in ("wrong", "zeros_partial"):
            (status, rec), _ = run_block(rig=FakeRig(broken=broken))
            self.assertEqual(status, "INVALID", broken)
            self.assertIn("NUMERICS", rec["why"])
        (status, rec), _ = run_block(rig=FakeRig(dead=True))      # a reader that never ran leaves the poison: even the zeros dataset fails
        self.assertEqual(status, "INVALID")

    def test_graph_and_output_owners_alive_at_every_sync(self):
        """F3: v1's nsys pass kept only graph[0]; here graph AND its output tensor stay referenced until teardown"""
        created = []
        orig = R.build_graph

        def tracking(*a, **k):
            g = orig(*a, **k)
            created.append((weakref.ref(g.g), weakref.ref(g.part)))
            return g

        live_counts = []
        gpu = FakeGpu(on_sync=lambda: live_counts.append(sum(1 for gr, pr in created if gr() is not None and pr() is not None) - len(created)))
        R.build_graph = tracking
        try:
            (status, rec), _ = run_block(gpu=gpu, mode="nsys")
        finally:
            R.build_graph = orig
        self.assertEqual(status, "COMPLETE", rec["why"])
        self.assertEqual(len(created), 36)
        body = live_counts[: -2]                          # the last syncs belong to teardown
        self.assertTrue(body and all(c == 0 for c in body[len(body) // 2:]), "owners died before the final sync")

    def test_profile_schedule_matches_spec(self):
        (status, rec), _ = run_block(mode="nsys")
        self.assertEqual(status, "COMPLETE", rec["why"])
        ident = [{k: e[k] for k in S.expected_schedule(2)[0]} for e in rec["schedule"]]
        self.assertEqual(ident, S.expected_schedule(2))
        self.assertEqual(len(rec["schedule"]), 18 * 2 * 2)
        gpu = FakeGpu()
        run_block(gpu=gpu, mode="nsys")
        self.assertEqual(gpu.prof, [True, False])          # profiler window opened once and closed

    def test_unclassified_exception_is_invalid(self):
        class Boom(FakeRig):
            def launch(self, *a, **k):
                raise ZeroDivisionError("x")
        (status, rec), vmm = run_block(rig=Boom())
        self.assertEqual(status, "INVALID")
        self.assertEqual(vmm.live, {})


class TestOrderAndFold(unittest.TestCase):
    def test_pairs_are_balanced_and_blocks_start_opposite(self):
        names = S.series_names()
        for block in (1, 2):
            for k in range(0, 10, 2):
                a, b = S.order_for(k, block, names), S.order_for(k + 1, block, names)
                self.assertEqual(a, b[::-1])
        self.assertNotEqual(S.order_for(0, 1, names), S.order_for(0, 2, names))
        pos = {n: [] for n in names}
        for r in range(2):
            for i, n in enumerate(S.order_for(r, 1, names)):
                pos[n].append(i)
        self.assertTrue(all(sum(v) == len(names) - 1 for v in pos.values()))

    def test_xor_fold_matches_numpy(self):
        for n in (1, 7, 64, 1001):
            w = torch.randint(-2**31, 2**31 - 1, (n,), dtype=torch.int32)
            self.assertEqual(R.xor_fold(torch, w), int(np.bitwise_xor.reduce(w.numpy())) & 0xFFFFFFFF)
        u8 = torch.randint(0, 256, (4096,), dtype=torch.uint8)
        self.assertEqual(R.xor_fold(torch, u8), int(np.bitwise_xor.reduce(u8.numpy().view(np.int32))) & 0xFFFFFFFF)


class TestHelperAbi(unittest.TestCase):
    """compiles the SAME xp3v2_vmm.cu as host C++ against the judge CUDA 13.0 header (no nvcc/cudart/GPU involved), loads it through the
    real Vmm ctypes wrapper and reads the struct-layout receipt; also pins the ctypes argtypes to the exported symbols"""

    def test_layout_receipt_and_symbols(self):
        import shutil
        import subprocess
        import tempfile
        inc = Path.home() / ".local/cuda13.0/venv/lib/python3.14/site-packages/nvidia/cu13/include"
        if not (inc / "cuda.h").exists() or not shutil.which("g++"):
            self.skipTest("judge CUDA 13.0 header or g++ not available")
        with tempfile.TemporaryDirectory() as d:
            so = Path(d) / "h.so"
            subprocess.run(["g++", "-std=c++17", "-shared", "-fPIC", "-x", "c++", f"-I{inc}", "-o", str(so), str(HERE / "xp3v2_vmm.cu"), "-ldl"],
                           check=True, capture_output=True)
            v = R.Vmm(so)
            self.assertEqual(v.layout(), {"sizeof_prop": 32, "alloc_flags_offset": 24, "comp_generic": 1, "cuda_error_not_supported": 801,
                                          "cuda_version_header": v.layout()["cuda_version_header"]})
            self.assertEqual(R.NOT_SUPPORTED, v.layout()["cuda_error_not_supported"])
            self.assertEqual(len(v.lib.xp3v2_alloc.argtypes), 10)
            self.assertEqual(len(v.lib.xp3v2_free.argtypes), 4)
            self.assertEqual(len(v.lib.xp3v2_copy.argtypes), 4)


if __name__ == "__main__":
    unittest.main()
