"""CPU tests for the XP3 v3 F1 repair (absolute deadline + pending signals before accepting an exited child, cleanup reserved through the analysis, no terminal
success after expiry). The REAL `Attempt.step()` and `main()` of the sealed v2 job are driven with an injected monotonic clock / child-exit substitute: v2
returns rc 0 / exit 0 for a child that "finished" at 1201 s of a 1200 s budget (reproduced), v3 does not. Valid controls sit next to every case."""
import json
import os
import shutil
import signal
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
V2 = HERE.parent / "xp3_v2"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(V2))
import xp3v2_job as J2  # noqa: E402  (sealed v2, unedited)
import xp3v3_job as J3  # noqa: E402


class Clock:
    def __init__(self, t=1000.0):
        self.t = t

    def mono(self):
        return self.t

    def sleep(self, s):
        self.t += s


class FakeProc:
    """a child that exits with rc at the first poll() after jumping the clock by `jump` seconds (the supervisor was descheduled / the child ran long)"""
    pid = 0

    def __init__(self, clock, jump=0.0, rc=0, on_poll=None):
        self.clock, self.jump, self.rc, self.on_poll, self.done = clock, jump, rc, on_poll, False

    def poll(self):
        if self.done:
            return self.rc
        self.clock.t += self.jump
        if self.on_poll:
            self.on_poll()
        self.done = True
        return self.rc


class Harness(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="xp3v3_d_"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.clock = Clock()

    def patched(self, J, proc_factory):
        stack = [mock.patch.object(time, "monotonic", self.clock.mono), mock.patch.object(time, "sleep", self.clock.sleep),
                 mock.patch.object(J.subprocess, "Popen", lambda *a, **k: proc_factory())]
        for m in stack:
            m.start()
            self.addCleanup(m.stop)

    def step(self, J, jump, cap=120, rc=0, on_poll=None, deadline=1200.0, advance_before=0.0, **kw):
        out = Path(tempfile.mkdtemp(dir=self.tmp))
        self.patched(J, lambda: FakeProc(self.clock, jump, rc, on_poll))
        att = J.Attempt(out, deadline)
        self.clock.t += advance_before
        r = att.step("analysis", ["true"], cap, **kw)
        return att, r


class TestStepAcceptance(Harness):
    def test_v2_reproduction_exited_child_accepted_after_the_whole_budget(self):
        att, r = self.step(J2, jump=1201.0, reserve=False)
        self.assertEqual((r, att.fail), (0, None))                                   # the review's defect: rc 0 at 1201 s of 1200 s, stage cap 120 s

    def test_v3_rejects_it(self):
        att, r = self.step(J3, jump=1201.0)
        self.assertIsNone(r)
        self.assertIn("exited rc=0 but", att.fail)

    def test_v2_reproduction_stage_cap_exceeded_but_whole_budget_not(self):
        att, r = self.step(J2, jump=130.0, cap=120, reserve=False)
        self.assertEqual((r, att.fail), (0, None))
        att, r = self.step(J3, jump=130.0, cap=120)
        self.assertIsNone(r)
        self.assertIn("step cap", att.fail)

    def test_v2_reproduction_signal_pending_when_the_child_exits(self):
        holder = {}

        def sig(att_getter):
            return lambda: setattr(holder["att"], "stop_sig", signal.SIGTERM)

        for J, kw in ((J2, {"reserve": False}), (J3, {})):
            out = Path(tempfile.mkdtemp(dir=self.tmp))
            self.patched(J, lambda: FakeProc(self.clock, 0.0, 0, lambda: setattr(holder["att"], "stop_sig", signal.SIGTERM)))
            holder["att"] = att = J.Attempt(out, 1200.0)
            r = att.step("analysis", ["true"], 120, **kw)
            if J is J2:
                self.assertEqual((r, att.fail), (0, None))                           # v2 accepted rc 0 with SIGTERM pending
            else:
                self.assertIsNone(r)
                self.assertIn("signal", att.fail)

    def test_v3_signal_already_pending_before_the_child_is_looked_at(self):
        out = Path(tempfile.mkdtemp(dir=self.tmp))
        self.patched(J3, lambda: FakeProc(self.clock))
        att = J3.Attempt(out, 1200.0)
        att.stop_sig = signal.SIGINT
        self.assertIsNone(att.step("x", ["true"], 120))
        self.assertIn("signal", att.fail)

    def test_valid_control_in_time(self):
        for J, kw in ((J2, {"reserve": False}), (J3, {})):
            att, r = self.step(J, jump=50.0, **kw)
            self.assertEqual((r, att.fail), (0, None), J.__name__)
            self.assertEqual(att.events, [])

    def test_nonzero_exit_in_time_is_still_returned(self):
        att, r = self.step(J3, jump=5.0, rc=7)
        self.assertEqual((r, att.fail), (7, None))


class TestReserveThroughAnalysis(Harness):
    def test_analysis_may_not_use_the_cleanup_reserve(self):
        att, r = self.step(J2, jump=1.0, deadline=1200.0, advance_before=1190.0, reserve=False)
        self.assertEqual(att.steps[-1]["cap_s"], 10.0)                               # v2: the analysis ran in the last 10 s, inside the reserve
        att, r = self.step(J3, jump=1.0, deadline=1200.0, advance_before=1190.0)
        self.assertIsNone(r)
        self.assertIn("no time left", att.fail)

    def test_cap_is_min_of_stage_and_whole_budget_less_reserve(self):
        att, r = self.step(J3, jump=1.0, deadline=1200.0, advance_before=1160.0, cap=120)
        self.assertEqual(att.steps[-1]["cap_s"], 10.0)                               # 1200 - 1160 - 30
        att, r = self.step(J3, jump=1.0, deadline=1200.0, advance_before=100.0, cap=120)
        self.assertEqual(att.steps[-1]["cap_s"], 120.0)


class TestMainFinalization(Harness):
    def run_main(self, J, fake_run, closure_advance=0.0, contain_advance=0.0, proc_jump=0.0):
        out = self.tmp / f"main{len(list(self.tmp.glob('main*')))}"
        calls = {"n": 0}

        def closure(seal):
            calls["n"] += 1
            if calls["n"] >= 1:
                self.clock.t += closure_advance
            return {"ok": True, "t": "x", "entries": 0, "manifest_md5": seal, "reason": None}

        real_contain = J.contain

        def contain(events, why, deadline=None):
            self.clock.t += contain_advance if why == "final" else 0.0
            return real_contain(events, why) if deadline is None else real_contain(events, why, deadline)

        self.patched(J, lambda: FakeProc(self.clock, proc_jump))
        with mock.patch.object(J, "run", fake_run), mock.patch.object(J, "closure", closure), mock.patch.object(J, "set_subreaper", lambda: None), \
                mock.patch.object(J, "contain", contain), mock.patch.object(sys, "argv", ["job", "--seal", "s", "--out", str(out)]):
            with self.assertRaises(SystemExit) as cm:
                J.main()
        return cm.exception.code, out

    def fake_run(self, prefix, jump=0.0, write_raw=True):
        def run(a, att, out):
            if write_raw:
                (out / "raw_B1.json").write_text("{}")
            self.clock.t += jump
            return f"{prefix} VERDICT COMP_EQUIVALENT zeros=[]"
        return run

    def test_v2_reproduction_exit_0_at_1201s(self):
        def run(a, att, out):
            att.step("analyze", ["true"], 120, reserve=False)
            return "XP3V2 VERDICT COMP_EQUIVALENT zeros=[]"
        code, out = self.run_main(J2, run, proc_jump=1201.0)
        self.assertEqual(code, 0)
        rec = json.loads((out / "final_receipt.json").read_text())
        self.assertEqual((rec["elapsed_s"], rec["deadline_s"]), (1201.0, 1200.0))
        self.assertTrue((out / "verdict_line.txt").read_text().startswith("XP3V2 VERDICT"))

    def test_v3_same_input_is_invalid_and_keeps_the_raw_data(self):
        def run(a, att, out):
            (out / "raw_B1.json").write_text("{}")
            att.step("analyze", ["true"], 120)
            return "XP3V3 VERDICT COMP_EQUIVALENT zeros=[]"                         # even a run() that forgot to check att.fail
        code, out = self.run_main(J3, run, proc_jump=1201.0)
        self.assertEqual(code, 3)
        self.assertTrue((out / "verdict_line.txt").read_text().startswith("XP3V3 INVALID"))
        self.assertTrue((out / "raw_B1.json").exists())

    def test_final_cleanup_overrun_v2_success_v3_invalid(self):
        for J, pre in ((J2, "XP3V2"), (J3, "XP3V3")):
            self.clock.t = 1000.0
            code, out = self.run_main(J, self.fake_run(pre), contain_advance=1300.0)
            rec = json.loads((out / "final_receipt.json").read_text())
            if J is J2:
                self.assertEqual(code, 0)
                self.assertTrue(rec["verdict_line"].startswith("XP3V2 VERDICT"))     # v2: success printed 1300 s into a 1200 s attempt
            else:
                self.assertEqual(code, 3)
                self.assertTrue(rec["deadline_overrun"])
                self.assertTrue(rec["verdict_line"].startswith("XP3V3 INVALID deadline overrun"))
                self.assertTrue(rec["verdict_before_deadline_check"].startswith("XP3V3 VERDICT"))
                self.assertTrue((out / "raw_B1.json").exists())

    def test_final_closure_overrun_v3_invalid(self):
        self.clock.t = 1000.0
        code, out = self.run_main(J3, self.fake_run("XP3V3"), closure_advance=1300.0)
        self.assertEqual(code, 3)
        self.assertIn("deadline overrun", (out / "verdict_line.txt").read_text())

    def test_slow_run_itself_past_the_deadline_is_invalid(self):
        self.clock.t = 1000.0
        code, out = self.run_main(J3, self.fake_run("XP3V3", jump=1250.0))
        self.assertEqual(code, 3)
        self.assertIn("deadline overrun", (out / "verdict_line.txt").read_text())

    def test_valid_control_inside_the_budget(self):
        for J, pre in ((J2, "XP3V2"), (J3, "XP3V3")):
            self.clock.t = 1000.0
            code, out = self.run_main(J, self.fake_run(pre, jump=300.0), closure_advance=2.0, contain_advance=1.0)
            self.assertEqual(code, 0, J.__name__)
            rec = json.loads((out / "final_receipt.json").read_text())
            self.assertEqual(rec["containment_events"], [])
            if J is J3:
                self.assertFalse(rec["deadline_overrun"])

    def test_stop_line_is_also_subject_to_the_deadline(self):
        self.clock.t = 1000.0
        code, out = self.run_main(J3, lambda a, att, out: (setattr(self.clock, "t", self.clock.t + 1300.0), "XP3V3 STOP x")[1])
        self.assertEqual(code, 3)

    def test_cleanup_wait_is_clipped_to_the_remaining_budget(self):
        self.assertEqual(J3.contain([], "x", 0.0), [])                                # no descendants: returns at once even with an expired deadline


if __name__ == "__main__":
    unittest.main()
