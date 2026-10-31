"""CPU proofs for the warm-only launcher (no GPU, no compiler, no nvidia-smi). Real process trees, real signals.
A. old-bypass reproduction (XP1 v1 job's `timeout`+trap pattern) LEAKS a TERM-resistant child  [negative control]
B. launcher: step exits normally but leaves a double-forked, setsid'd, TERM-resistant grandchild -> found + killed + step fails
C. launcher: whole-attempt deadline with a TERM-resistant, session-escaped child -> bounded, everything dead
D. launcher: external SIGTERM mid-step -> everything dead, nonzero exit
E. launcher: clean step -> rc 0, no events
F. seal / closure and strict-receipt rejections
"""
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = sys.executable

RESISTANT = r'''
import os, signal, sys, time
signal.signal(signal.SIGTERM, signal.SIG_IGN); signal.signal(signal.SIGHUP, signal.SIG_IGN)
open(sys.argv[1], "w").write(str(os.getpid()))
time.sleep(600)
'''
LEAKER = r'''
import os, sys, time, subprocess
pidfile, resistant = sys.argv[1], sys.argv[2]
if os.fork() == 0:               # double fork + new session: leaves every process group, parent exits
    os.setsid()
    if os.fork() == 0:
        os.execv(sys.executable, [sys.executable, resistant, pidfile])
    os._exit(0)
time.sleep(0.5)                  # let the grandchild write its pid
'''
HARNESS = r'''
import sys, json, time
sys.path.insert(0, %(here)r)
import xp1_warm_launcher as m
m.RESERVE_S = 0.5; m.GRACE_TERM_S = 1.0; m.GRACE_KILL_S = 1.0
m.set_subreaper()
from pathlib import Path
out = Path(sys.argv[1]); deadline = float(sys.argv[2]); cmd = json.loads(sys.argv[3]); cap = float(sys.argv[4])
att = m.Attempt(out, deadline)
import signal
for s in (signal.SIGTERM, signal.SIGINT): signal.signal(s, att.on_signal)
t = time.monotonic()
rc = att.step("t", cmd, cap)
left = m.contain(att.events, "final")
print(json.dumps({"rc": rc, "fail": att.fail, "events": att.events, "left": left, "seconds": round(time.monotonic() - t, 1)}), flush=True)
sys.exit(0 if (rc == 0 and not att.fail and not left) else 3)
'''


def alive(pid):
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    try:
        return open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False


class T(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp(prefix="xpwarm_"))
        (self.d / "resistant.py").write_text(RESISTANT)
        (self.d / "leaker.py").write_text(LEAKER)
        (self.d / "harness.py").write_text(HARNESS % {"here": str(HERE)})
        self.pidfile = self.d / "child.pid"
        self.stray = []

    def tearDown(self):
        for p in self.stray + ([int(self.pidfile.read_text())] if self.pidfile.exists() else []):
            try:
                os.kill(p, signal.SIGKILL)
            except OSError:
                pass

    def harness(self, cmd, deadline=30, cap=20, **kw):
        out = self.d / "out"
        out.mkdir(exist_ok=True)
        return subprocess.Popen([PY, str(self.d / "harness.py"), str(out), str(deadline), json.dumps(cmd), str(cap)],
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, **kw)

    def childpid(self):
        for _ in range(100):
            if self.pidfile.exists() and self.pidfile.read_text():
                return int(self.pidfile.read_text())
            time.sleep(0.1)
        self.fail("child never wrote its pid")

    def test_A_old_pattern_leaks_resistant_child(self):
        sh = self.d / "v1_pattern.sh"
        sh.write_text(f'''#!/usr/bin/env bash
CHILD=""; cleanup() {{ [[ -n "$CHILD" ]] && kill -TERM "$CHILD" 2>/dev/null; }}; trap cleanup EXIT
timeout -k 10 60 {PY} {self.d}/resistant.py {self.pidfile} & CHILD=$!
wait $CHILD
''')
        p = subprocess.Popen(["bash", str(sh)], start_new_session=True)
        pid = self.childpid()
        os.killpg(p.pid, signal.SIGTERM)             # an outer supervisor kills the job's process group
        p.wait(timeout=20)
        time.sleep(1.0)
        self.assertTrue(alive(pid), "negative control: the v1 pattern was expected to leak the resistant child")

    def test_B_normal_exit_leftover_is_found_and_killed(self):
        p = self.harness([PY, str(self.d / "leaker.py"), str(self.pidfile), str(self.d / "resistant.py")])
        out, err = p.communicate(timeout=40)
        res = json.loads(out.strip().splitlines()[-1])
        pid = self.childpid()
        self.assertEqual(p.returncode, 3, err)
        self.assertIn("left descendant", res["fail"])
        self.assertFalse(alive(pid))
        self.assertEqual(res["left"], [])

    def test_C_whole_attempt_deadline_is_bounded(self):
        p = self.harness([PY, str(self.d / "resistant.py"), str(self.pidfile)], deadline=4, cap=300)
        t = time.monotonic()
        out, err = p.communicate(timeout=40)
        res = json.loads(out.strip().splitlines()[-1])
        pid = self.childpid()
        self.assertEqual(p.returncode, 3)
        self.assertIn("exceeded", res["fail"])
        self.assertLess(time.monotonic() - t, 4 + 12, "deadline + grace bound")
        self.assertFalse(alive(pid))

    def test_D_external_sigterm_cleans_everything(self):
        p = self.harness([PY, str(self.d / "resistant.py"), str(self.pidfile)], deadline=300, cap=300)
        pid = self.childpid()
        self.assertTrue(alive(pid))
        p.send_signal(signal.SIGTERM)
        out, err = p.communicate(timeout=30)
        self.assertEqual(p.returncode, 3)
        self.assertFalse(alive(pid))
        self.assertIn("signal", json.loads(out.strip().splitlines()[-1])["fail"])

    def test_E_clean_step(self):
        p = self.harness([PY, "-c", "print('hi')"])
        out, err = p.communicate(timeout=30)
        res = json.loads(out.strip().splitlines()[-1])
        self.assertEqual((p.returncode, res["rc"], res["fail"], res["events"]), (0, 0, None, []))

    def test_F_closure_and_receipts(self):
        sys.path.insert(0, str(HERE))
        import xp1_warm_launcher as m
        self.assertIn("root-supplied seal", m.closure("0" * 32) or "")
        out = self.d / "rcpt"
        out.mkdir()
        self.assertIsNotNone(m.strict_warm_receipts(out))                      # empty dir -> rejected
        (out / "warm.log").write_text("something\nXP1 WARM OK\n")
        self.assertIsNotNone(m.strict_warm_receipts(out))                      # logs alone are not enough
        (out / "sass_gate_warm.json").write_text(json.dumps({"pass": True, "rows": [{}] * 89}))
        self.assertIn("89 rows", m.strict_warm_receipts(out))                  # one arm short -> rejected


if __name__ == "__main__":
    unittest.main()
