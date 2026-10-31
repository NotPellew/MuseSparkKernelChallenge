"""CPU tests of the ACTUAL scheduler block (pf_sched_block.py as the generator renders it). Fake builders, barriers and
events only: no sleeps, no polling-to-pass. A gate nobody opens fails after hub-safety seconds instead of hanging."""
import os
import sys
import threading
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pf_fixture as F  # noqa: E402

SAFETY = 30.0


def block_ns(workers=5, caps=None):
    src0 = F.Src.from_path(F.RNX2)
    text = F.pf_patch.render_block(src0, workers, (1,))
    cuda = F.FakeCuda(caps or {0: (9, 0), 3: (9, 0)})
    ns = {"torch": F.FakeTorch(cuda), "__cuda__": cuda}
    exec(compile(text, "<pf_block>", "exec"), ns)
    return ns


class Rig:
    """Named gated tasks: records start / finish order, blocks on a per-name gate."""

    def __init__(self):
        self.lock = threading.Lock()
        self.order, self.done = [], []
        self.started = {}
        self.gates = {}
        self.fail = {}
        self.extra = {}

    def ev(self, table, n):
        with self.lock:
            return table.setdefault(n, threading.Event())

    def task(self, n, gated=True):
        def fn():
            with self.lock:
                self.order.append(n)
            self.ev(self.started, n).set()
            if gated and not self.ev(self.gates, n).wait(SAFETY):
                raise TimeoutError(n)
            if n in self.extra:
                self.extra[n]()
            if n in self.fail:
                raise self.fail[n]
            with self.lock:
                self.done.append(n)
        fn.__name__ = n
        return fn

    def open(self, *names):
        for n in names:
            self.ev(self.gates, n).set()

    def wait_started(self, *names):
        for n in names:
            assert self.ev(self.started, n).wait(SAFETY), f"{n} never started"

    def not_started(self, n):
        return not self.ev(self.started, n).is_set()


def live_pf_threads():
    return [t.name for t in threading.enumerate() if t.name.startswith("pf-build-")]


class SchedTests(unittest.TestCase):
    def setUp(self):
        self.env_prev = os.environ.pop("TORCH_CUDA_ARCH_LIST", None)

    def tearDown(self):
        if self.env_prev is None:
            os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
        else:
            os.environ["TORCH_CUDA_ARCH_LIST"] = self.env_prev
        self.assertEqual(live_pf_threads(), [])

    def mk(self, workers, rig, names, deps=None, arch=None, dev=None):
        ns = block_ns(workers)
        dev = dev if dev is not None else F.FakeDevice(0)
        s = ns["_PfSched"](workers, dev, arch=arch)
        for n in names:
            s.add(n, rig.task(n), (deps or {}).get(n, ()))
        return ns, s

    # -- bounded concurrency, order, completion ---------------------------------------------------------------
    def test_bounded_concurrency_and_priority_order(self):
        rig = Rig()
        ns, s = self.mk(2, rig, "abcd")
        s.start()
        rig.wait_started("a", "b")
        self.assertTrue(rig.not_started("c") and rig.not_started("d"))   # both workers busy: nothing else may start
        rig.open("a")
        rig.wait_started("c")
        self.assertTrue(rig.not_started("d"))
        rig.open("b")
        rig.wait_started("d")
        rig.open("c", "d")
        s.close()
        self.assertEqual(rig.order, ["a", "b", "c", "d"])
        self.assertEqual(s.peak, 2)
        self.assertEqual(sorted(rig.done), list("abcd"))
        self.assertTrue(s.closed)

    def test_worker_count_never_exceeds_task_count(self):
        rig = Rig()
        ns, s = self.mk(8, rig, "ab")
        s.start()
        self.assertEqual(len(s.threads), 2)
        rig.open("a", "b")
        s.close()

    # -- dependencies ------------------------------------------------------------------------------------------
    def test_dependency_diamond_waits_for_both(self):
        rig = Rig()
        ns, s = self.mk(3, rig, "abc", deps={"c": ("a", "b")})
        rig.open("c")
        s.start()
        rig.wait_started("a", "b")
        self.assertTrue(rig.not_started("c"))   # an idle third worker exists: only the dependency holds c back
        rig.open("a")
        s.wait("a")
        self.assertTrue(rig.not_started("c"))   # b still running
        rig.open("b")
        s.wait("c")
        self.assertEqual(rig.order[-1], "c")
        self.assertEqual(rig.done[-1], "c")
        s.close()

    def test_failed_dependency_skips_dependent_and_completes(self):
        rig = Rig()
        rig.fail["a"] = ValueError("a failed")
        ns, s = self.mk(3, rig, "abcd", deps={"c": ("a", "b")})
        rig.open(*"abcd")
        s.start()
        with self.assertRaises(ValueError):
            s.result("a")
        self.assertEqual(s.wait("c"), "skipped")
        with self.assertRaises(RuntimeError) as cm:
            s.result("c")
        self.assertIn("dependency", str(cm.exception))
        self.assertEqual(s.wait("b"), "done")
        self.assertEqual(s.wait("d"), "done")
        s.close()
        self.assertNotIn("c", rig.order)   # a skipped task never ran
        self.assertIsNotNone(s.receipt()["tasks"]["a"]["err"])

    def test_error_same_object_and_receipt(self):
        rig = Rig()
        err = ValueError("boom")
        rig.fail["x"] = err
        ns, s = self.mk(2, rig, "xy")
        rig.open("x", "y")
        s.start()
        try:
            s.result("x")
        except ValueError as ex:
            self.assertIs(ex, err)
        s.close()
        r = s.receipt()
        self.assertEqual(r["tasks"]["x"]["state"], "error")
        self.assertEqual(r["tasks"]["y"]["state"], "done")
        self.assertEqual(r["live_at_close"], [])

    # -- cancel / close / deadline -----------------------------------------------------------------------------
    def test_cancel_pending_never_runs_running_is_not_cancelled(self):
        rig = Rig()
        ns, s = self.mk(1, rig, "abc")
        s.start()
        rig.wait_started("a")
        self.assertEqual(s.cancel(["b"]), ["b"])
        self.assertEqual(s.cancel(["a"]), [])   # running: cannot be preempted
        rig.open("a", "c")
        s.wait("c")
        s.close()
        self.assertEqual(rig.order, ["a", "c"])
        self.assertEqual(s.receipt()["tasks"]["b"]["state"], "cancelled")

    def test_close_blocks_for_running_and_cancels_unstarted(self):
        rig = Rig()
        ns, s = self.mk(1, rig, "ab")
        s.start()
        rig.wait_started("a")
        closed = threading.Event()
        th = threading.Thread(target=lambda: (s.close(), closed.set()))
        th.start()
        with s.cond:   # close() sets `closing` under the condition lock and notifies: wait for exactly that
            while not s.closing:
                s.cond.wait()
        self.assertFalse(closed.is_set())   # a is gated: close() is joining it
        rig.open("a")
        self.assertTrue(closed.wait(SAFETY))
        th.join()
        self.assertEqual(rig.order, ["a"])   # b never started
        self.assertEqual(s.receipt()["tasks"]["b"]["state"], "cancelled")

    def test_no_task_starts_after_close(self):
        rig = Rig()
        ns, s = self.mk(2, rig, "ab")
        rig.open("a", "b")
        s.start()
        s.close()
        n = len(rig.order)
        s.close()   # idempotent
        with self.assertRaises(RuntimeError):
            s.add("late", rig.task("late"))
        self.assertEqual(len(rig.order), n)
        self.assertEqual(live_pf_threads(), [])

    def test_join_group_deadline_past_reports_late_and_cancels_unstarted(self):
        rig = Rig()
        ns, s = self.mk(1, rig, "ab")
        s.start()
        rig.wait_started("a")
        late, failed = s.join_group(["a", "b"], deadline=s.clock() - 1.0)   # deadline already past: no real waiting
        self.assertEqual(late, {"a", "b"})
        self.assertEqual(failed, {})
        rig.open("a")
        s.close()
        self.assertEqual(rig.order, ["a"])   # the unstarted one was cancelled at the deadline
        self.assertEqual(s.receipt()["tasks"]["b"]["state"], "cancelled")

    def test_join_group_waits_without_deadline(self):
        rig = Rig()
        ns, s = self.mk(2, rig, "ab")
        s.start()
        rig.wait_started("a", "b")
        res = {}
        th = threading.Thread(target=lambda: res.update(r=s.join_group(["a", "b"])))
        th.start()
        rig.open("a", "b")
        th.join(SAFETY)
        self.assertEqual(res["r"], (set(), {}))
        s.close()

    def test_wait_on_unscheduled_name_is_noop_none(self):
        rig = Rig()
        ns, s = self.mk(1, rig, "a")
        s.start()
        self.assertIsNone(s.wait("never_scheduled"))
        rig.open("a")
        s.close()

    def test_consumer_wait_promotes_pending_task(self):
        rig = Rig()
        ns, s = self.mk(1, rig, "abcd")
        s.start()
        rig.wait_started("a")
        ready = threading.Event()
        res = {}

        def consumer():
            ready.set()
            res["s"] = s.wait("d")
        th = threading.Thread(target=consumer)
        th.start()
        ready.wait(SAFETY)
        with s.cond:   # the consumer promotes d under the lock before it sleeps; wait until that is visible
            while s.tasks["d"].prio != -1:
                s.cond.wait()   # wake-up comes from the consumer's notify_all; the predicate is checked under the lock
        rig.open(*"abcd")
        th.join(SAFETY)
        s.close()
        self.assertEqual(rig.order, ["a", "d", "b", "c"])

    def test_add_validation(self):
        rig = Rig()
        ns, s = self.mk(1, rig, "a")
        with self.assertRaises(ValueError):
            s.add("a", rig.task("a"))
        with self.assertRaises(ValueError):
            s.add("z", rig.task("z"), ("nope",))
        s.start()
        rig.open("a")
        s.close()

    # -- arch env ----------------------------------------------------------------------------------------------
    def test_arch_env_set_before_workers_restored_after_all_done(self):
        os.environ["TORCH_CUDA_ARCH_LIST"] = "PREVIOUS"
        rig = Rig()
        seen = {}
        lock = threading.Lock()

        def snap(n):
            def f():
                with lock:
                    seen.setdefault(n, []).append(os.environ.get("TORCH_CUDA_ARCH_LIST"))
            return f
        for n in "abc":
            rig.extra[n] = snap(n)
        ns, s = self.mk(3, rig, "abc", arch=(9, 0))
        self.assertEqual(os.environ["TORCH_CUDA_ARCH_LIST"], "PREVIOUS")   # nothing before start()
        s.start()
        self.assertEqual(os.environ["TORCH_CUDA_ARCH_LIST"], "9.0a")        # set by the main thread, before any build
        rig.wait_started(*"abc")
        rig.open("a")
        s.wait("a")
        self.assertEqual(os.environ["TORCH_CUDA_ARCH_LIST"], "9.0a")        # b, c still running: not restored yet
        rig.open("b", "c")
        s.close()
        self.assertEqual(os.environ["TORCH_CUDA_ARCH_LIST"], "PREVIOUS")    # restored only after every worker is done
        self.assertTrue(all(v == ["9.0a"] for v in seen.values()))

    def test_arch_env_absent_before_is_removed_after(self):
        rig = Rig()
        ns, s = self.mk(1, rig, "a", arch=(12, 0))
        s.start()
        self.assertEqual(os.environ["TORCH_CUDA_ARCH_LIST"], "12.0")
        rig.open("a")
        s.close()
        self.assertNotIn("TORCH_CUDA_ARCH_LIST", os.environ)

    def test_standalone_att7_arch_helper_writes_once_and_only_when_different(self):
        ns = block_ns()
        os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
        ns["_pf_set_arch_env"](9, 0)
        self.assertEqual(os.environ["TORCH_CUDA_ARCH_LIST"], "9.0a")
        before = dict(os.environ)
        ns["_pf_set_arch_env"](9, 0)   # inside a scheduler scope this is the only thing a worker does: a read
        self.assertEqual(dict(os.environ), before)

    # -- device binding ----------------------------------------------------------------------------------------
    def test_workers_are_bound_to_the_requested_device(self):
        rig = Rig()
        ns = block_ns(3, caps={3: (9, 0)})   # device 0 is not an H200 here
        cuda = ns["__cuda__"]
        seen = {}

        def snap(n):
            def f():
                seen[n] = (cuda.current_device(), cuda.get_device_capability())
            return f
        for n in "abc":
            rig.extra[n] = snap(n)
        s = ns["_PfSched"](3, F.FakeDevice(3))
        for n in "abc":
            s.add(n, rig.task(n, gated=False))
        s.start()
        s.close()
        self.assertEqual(seen, {n: (3, (9, 0)) for n in "abc"})
        probe = {}
        t = threading.Thread(target=lambda: probe.update(d=cuda.current_device(), c=cuda.get_device_capability()))
        t.start()
        t.join()
        self.assertEqual(probe, {"d": 0, "c": (12, 0)})   # negative control: an unbound thread sees device 0

    # -- once cells --------------------------------------------------------------------------------------------
    def test_once_runs_once_and_joiners_wait_for_the_owner(self):
        ns = block_ns()
        calls, started, gate = [], threading.Event(), threading.Event()

        @ns["_pf_once"]
        def build(cfg, flag=False):
            calls.append((cfg, flag))
            started.set()
            if not gate.wait(SAFETY):
                raise TimeoutError
            return object()
        out = {}
        t1 = threading.Thread(target=lambda: out.update(a=build([1, 2])))
        t1.start()
        started.wait(SAFETY)
        t2 = threading.Thread(target=lambda: out.update(b=build(cfg=[1, 2], flag=False)))   # same identity, other spelling
        t2.start()
        gate.set()
        t1.join(SAFETY)
        t2.join(SAFETY)
        self.assertEqual(len(calls), 1)
        self.assertIs(out["a"], out["b"])
        self.assertIs(build([1, 2], False), out["a"])
        self.assertEqual(len(calls), 1)
        build([3])   # another identity builds again
        self.assertEqual(len(calls), 2)

    def test_once_error_is_shared_then_retried_after_reset(self):
        ns = block_ns()
        calls = []

        @ns["_pf_once"]
        def build():
            calls.append(1)
            raise OSError("nvcc died")
        for _ in range(2):
            with self.assertRaises(OSError):
                build()
        self.assertEqual(len(calls), 1)   # no second attempt within one prepare
        ns["_pf_once_reset_errors"]()
        with self.assertRaises(OSError):
            build()
        self.assertEqual(len(calls), 2)   # the next prepare (next layer) may try again

    def test_once_marks_scheduler_vs_consumer_builds(self):
        ns = block_ns()

        @ns["_pf_once"]
        def sched_built():
            return 1

        @ns["_pf_once"]
        def consumer_built():
            return 2
        s = ns["_PfSched"](1, F.FakeDevice(0))
        s.add("t", sched_built)
        s.start()
        s.wait("t")
        consumer_built()
        s.close()
        self.assertEqual(s.receipt()["built_by_consumer"], ["consumer_built"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
