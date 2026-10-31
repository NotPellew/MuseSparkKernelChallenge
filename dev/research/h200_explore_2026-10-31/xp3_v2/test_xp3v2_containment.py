"""CPU tests of the XP3 v2 supervisor: process containment against escaping descendants (setsid, double fork, SIGTERM ignored, stopped),
timeouts, signals, the shared deadline, and the WHOLE job chain on a sandbox copy with stub tools (fabricated sides, RUN_TEMPLATE 13).
No GPU, no compiler, no network. Run: python -B -I -m unittest discover -s . -p 'test_xp3v2_containment.py'"""
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = sys.executable

CHILD = r'''
import os, sys, time, signal, json
scn, mark = sys.argv[1], sys.argv[2]
def daemon(tag, stop=False):
    """double fork + setsid + ignore SIGTERM/SIGHUP + close stdio: the classic escape"""
    if os.fork():
        return
    os.setsid()
    if os.fork():
        os._exit(0)
    signal.signal(signal.SIGTERM, signal.SIG_IGN); signal.signal(signal.SIGHUP, signal.SIG_IGN)
    for fd in (0, 1, 2):
        try: os.close(fd)
        except OSError: pass
    open(mark + "." + tag, "w").write(str(os.getpid()))
    if stop: os.kill(os.getpid(), signal.SIGSTOP)
    time.sleep(120)
if scn == "clean":
    pass
elif scn == "escape_then_normal_exit":
    daemon("a"); daemon("b", stop=True); time.sleep(0.5)
elif scn == "orphaned_after_parent_death":
    if os.fork() == 0:
        os.setsid(); signal.signal(signal.SIGTERM, signal.SIG_IGN)
        open(mark + ".c", "w").write(str(os.getpid())); time.sleep(120); os._exit(0)
    time.sleep(0.5); os._exit(0)          # the parent dies at once; the orphan re-parents to the supervisor (subreaper)
elif scn == "ignore_term_forever":
    signal.signal(signal.SIGTERM, signal.SIG_IGN); signal.signal(signal.SIGHUP, signal.SIG_IGN)
    open(mark + ".main", "w").write(str(os.getpid())); daemon("d"); time.sleep(120)
elif scn == "sleep":
    open(mark + ".main", "w").write(str(os.getpid())); daemon("e"); time.sleep(120)
time.sleep(0.2)
'''

DRIVER = r'''
import json, signal, sys, time
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import xp3v2_job as J
out = Path(sys.argv[2]); scn = sys.argv[3]; cap = float(sys.argv[4]); deadline = float(sys.argv[5])
att = J.Attempt(out, deadline)
for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
    signal.signal(s, att.on_signal)
J.set_subreaper()
rc = att.step("scn", [sys.executable, sys.argv[6], scn, str(out / "m")], cap)
final = J.contain(att.events, "final")
print("RESULT " + json.dumps({"rc": rc, "fail": att.fail, "events": att.events, "final_survivors": final, "desc": J.descendants()}), flush=True)
'''


def pid_gone(pid: int) -> bool:
    try:
        st = open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()[0]
        return st == "Z"
    except OSError:
        return True


class TestContainment(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="xp3v2_c_"))
        self.addCleanup(self.cleanup)
        (self.tmp / "child.py").write_text(CHILD)
        (self.tmp / "driver.py").write_text(DRIVER)
        self.pids = []

    def cleanup(self):
        for p in self.tmp.glob("m.*"):
            try:
                os.kill(int(p.read_text()), signal.SIGKILL)
            except (OSError, ValueError):
                pass
        shutil.rmtree(self.tmp, True)

    def drive(self, scn, cap=30, deadline=300):
        out = self.tmp / f"o_{scn}"
        out.mkdir()
        p = subprocess.run([PY, "-B", "-I", str(self.tmp / "driver.py"), str(HERE), str(out), scn, str(cap), str(deadline),
                            str(self.tmp / "child.py")], capture_output=True, text=True, timeout=120)
        line = [l for l in p.stdout.splitlines() if l.startswith("RESULT ")]
        self.assertTrue(line, p.stdout + p.stderr)
        res = json.loads(line[-1][7:])
        marks = {m.suffix: int(m.read_text()) for m in out.glob("m.*") if m.read_text().strip()}
        return res, marks

    def assertAllDead(self, marks):
        time.sleep(0.2)
        for k, pid in marks.items():
            self.assertTrue(pid_gone(pid), f"escaped process {k} pid {pid} survived")

    def test_clean_exit(self):
        res, marks = self.drive("clean")
        self.assertEqual((res["rc"], res["fail"], res["events"]), (0, None, []))

    def test_escapees_after_a_normal_exit_are_killed_and_fail_the_attempt(self):
        res, marks = self.drive("escape_then_normal_exit")
        self.assertIsNone(res["rc"])
        self.assertIn("left descendant", res["fail"])
        self.assertEqual(res["final_survivors"], [])
        self.assertGreaterEqual(len(marks), 2)
        self.assertAllDead(marks)

    def test_orphan_reparented_after_its_parent_died(self):
        res, marks = self.drive("orphaned_after_parent_death")
        self.assertIsNone(res["rc"])
        self.assertIn("left descendant", res["fail"])
        self.assertIn(".c", marks)
        self.assertAllDead(marks)

    def test_timeout_with_sigterm_ignoring_process_and_session_escapee(self):
        t0 = time.monotonic()
        res, marks = self.drive("ignore_term_forever", cap=3)
        self.assertLess(time.monotonic() - t0, 30)
        self.assertIn("step cap", res["fail"])
        self.assertEqual(res["final_survivors"], [])
        self.assertIn(".main", marks)
        self.assertAllDead(marks)

    def test_shared_deadline_caps_the_step(self):
        t0 = time.monotonic()
        res, marks = self.drive("sleep", cap=500, deadline=45.5)       # RESERVE 40 s -> the step gets ~5.5 s whatever its own cap
        self.assertLess(time.monotonic() - t0, 30)
        self.assertIn("exceeded", res["fail"])
        self.assertAllDead(marks)

    def test_sigterm_to_the_supervisor(self):
        out = self.tmp / "o_sig"
        out.mkdir()
        p = subprocess.Popen([PY, "-B", "-I", str(self.tmp / "driver.py"), str(HERE), str(out), "sleep", "100", "300", str(self.tmp / "child.py")],
                             stdout=subprocess.PIPE, text=True)
        for _ in range(100):
            if (out / "m.e").exists() and (out / "m.main").exists():
                break
            time.sleep(0.1)
        time.sleep(0.3)
        p.send_signal(signal.SIGTERM)
        stdout, _ = p.communicate(timeout=40)
        res = json.loads([l for l in stdout.splitlines() if l.startswith("RESULT ")][-1][7:])
        self.assertIn("signal", res["fail"])
        self.assertEqual(res["final_survivors"], [])
        self.assertAllDead({m.suffix: int(m.read_text()) for m in out.glob("m.*")})


# ------------------------------------------------------------------------------------------------ whole-job chain on a sandbox
STUB_RUN = r'''
import json, os, sys, time, hashlib
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import xp3v2_fixtures as fx, xp3v2_spec as S
a = sys.argv[1:]
arg = lambda k: a[a.index(k) + 1]
mode, out = arg("--mode"), Path(arg("--out"))
block = int(arg("--block")) if "--block" in a else 0
md5 = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest()
ROOT = HERE.parents[3]
scn = os.environ.get("XP3V2_STUB", "")
if scn == "hang_" + mode:
    time.sleep(600)
if scn == "stop_" + mode:
    (out / "stop_warm.json").write_text(json.dumps({"why": "alloc_stage_2: compressible allocation returned CUDA_ERROR_NOT_SUPPORTED"}))
    print("XP3V2 STOP x"); sys.exit(10)
if scn == "fail_" + mode:
    print("XP3V2 INVALID stub"); sys.exit(3)
if scn == "leak_" + mode:
    if os.fork() == 0:
        os.setsid(); time.sleep(300); os._exit(0)
t0 = time.time()
time.sleep(0.01 if mode == "warm" else 2.0)
t1 = time.time()
reps = {"warm": S.WARM_PROCESS_REPS, "measure": S.REPS, "nsys": S.NSYS_REPS}[mode]
rec = fx.fab_receipt(mode, block, reps, t0=t0, dur=t1 - t0, **({"zeros": 0.2} if scn != "no_gain" else {"zeros": 1.0}))
for ph in ("before", "loaded", "after"):
    rec["binaries"][ph] = {"so1": {"md5": md5(arg("--so1")), "md5_ok": True, "mapped_in_process": True},
                           "so3": {"md5": md5(arg("--so3")), "md5_ok": True, "mapped_in_process": True}}
rec["runner_md5"], rec["spec_md5"] = md5(__file__), md5(HERE / "xp3v2_spec.py")
rec["reference_py_md5"], rec["checks_py_md5"] = md5(ROOT / "reference.py"), md5(ROOT / "checks.py")
tag = {"warm": "warm", "measure": f"B{block}", "nsys": "nsys"}[mode]
if mode != "warm":
    (out / f"window_{tag}.json").write_text(json.dumps(rec["window"]))
if mode == "nsys":
    fx.fab_trace(out)       # schedule file is written here; the stub nsys writes the trace again from it
    (out / "nsys_receipt.json").write_text(json.dumps(rec))
else:
    (out / ("warm_receipt.json" if mode == "warm" else f"raw_B{block}.json")).write_text(json.dumps(rec))
print("XP3V2 stub complete")
'''

TOOLS = {
    "nvcc": '''
import sys
a = sys.argv[1:]
if "--version" in a:
    print("nvcc: NVIDIA (R) Cuda compiler driver\\nCuda compilation tools, release 13.0, V13.0.88"); sys.exit(0)
open(a[a.index("-o") + 1], "w").write("fake shared object " + " ".join(a))
''',
    "cuobjdump": '''
import sys
if "--version" in sys.argv: print("cuobjdump: release 13.0"); sys.exit(0)
for u in (2, 4, 8):
    print("\\tFunction : _ZN3xp110alu_streamILi%dELi0ELi0ELi0EEEvPK4int4xPj" % u)
    for i in range(u):
        print("        /*%04x*/                   LDG.E.128.CONSTANT R4, desc[UR4][R2.64] ;" % (i * 16))
''',
    "nvidia-smi": '''
import sys, time, os
a = sys.argv[1:]
if "-q" in a: print("GPU 0: NVIDIA H200"); sys.exit(0)
if "-lms" in a:
    while True:
        t = time.time(); lt = time.localtime(t)
        print("%s.%03d, 1830 MHz, 3201 MHz, 0x0000000000000001, 250.00 W, 55 %%" % (time.strftime("%Y/%m/%d %H:%M:%S", lt), int((t % 1) * 1000)), flush=True)
        time.sleep(0.1)
print("name, uuid, driver_version\\nNVIDIA H200, GPU-417689ee-46b6, 580.173.02")
''',
    "nsys": '''
import os, subprocess, sys
a = sys.argv[1:]
if "--version" in a: print("NVIDIA Nsight Systems version 2026.4"); sys.exit(0)
if os.environ.get("XP3V2_STUB") == "nsys_" + a[0]: sys.exit(7)
if a[0] == "profile":
    i = a.index("-o")
    sys.exit(subprocess.call(a[i + 2:]))
if a[0] == "stats":
    out = os.path.dirname(a[a.index("-o") + 1])
    sys.path.insert(0, os.environ["XP3V2_STUB_DIR"])
    import xp3v2_fixtures as fx
    from pathlib import Path
    fx.fab_trace(Path(out))
''',
}


class TestWholeJobChain(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(tempfile.mkdtemp(prefix="xp3v2_chain_"))
        x = cls.root / "dev/research/h200_explore_2026-10-31"
        cls.v2 = x / "xp3_v2"
        cls.v2.mkdir(parents=True)
        for f in HERE.glob("*"):
            if f.suffix in (".py", ".cu") and not f.name.startswith("test_"):
                shutil.copy(f, cls.v2 / f.name)
        (cls.v2 / "xp3v2_run.py").write_text(STUB_RUN)
        (x / "xp1_alu_headroom").mkdir()
        (x / "xp1_alu_headroom/xp1_kernels.cu").write_text("// stub reader\n")
        (x / "common").mkdir()
        shutil.copy(HERE.parent / "common/sass_hist.py", x / "common/sass_hist.py")
        (cls.root / "reference.py").write_text("# stub\n")
        (cls.root / "checks.py").write_text("# stub\n")
        cls.bin = cls.root / "bin"
        cls.bin.mkdir()
        for name, body in TOOLS.items():
            (cls.bin / name).write_text(f"#!{PY}\n" + textwrap.dedent(body))
            (cls.bin / name).chmod(0o755)
        entries = sorted(p.name for p in cls.v2.glob("*") if p.is_file())
        lines = []
        for rel in entries + ["../xp1_alu_headroom/xp1_kernels.cu", "../common/sass_hist.py", "../../../../reference.py", "../../../../checks.py"]:
            lines.append(f"{hashlib.md5((cls.v2 / rel).read_bytes()).hexdigest()}  {rel}")
        (cls.v2 / "MD5SUMS").write_text("\n".join(lines) + "\n")
        cls.seal = hashlib.md5((cls.v2 / "MD5SUMS").read_bytes()).hexdigest()

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.root, True)

    def job(self, stub="", extra=(), timeout=300):
        out = self.root / f"out_{len(list(self.root.glob('out_*')))}"
        env = {**os.environ, "XP3V2_STUB": stub, "XP3V2_STUB_DIR": str(self.v2), "PATH": f"{self.bin}:{os.environ['PATH']}"}
        p = subprocess.run([PY, "-B", "-I", str(self.v2 / "xp3v2_job.py"), "--seal", self.seal, "--out", str(out),
                            "--nvidia-smi", str(self.bin / "nvidia-smi"), "--nvcc", str(self.bin / "nvcc"),
                            "--cuobjdump", str(self.bin / "cuobjdump"), "--nsys", str(self.bin / "nsys"), *extra],
                           capture_output=True, text=True, timeout=timeout, env=env)
        return p, out

    def test_full_chain_valid_fabricated_sides(self):
        p, out = self.job()
        line = (out / "verdict_line.txt").read_text().strip()
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr + line)
        self.assertTrue(line.startswith("XP3V2 VERDICT COMP_EQUIVALENT"), line)
        fr = json.loads((out / "final_receipt.json").read_text())
        self.assertEqual(fr["containment_events"], [])
        self.assertEqual(fr["descendants_at_exit"], [])
        self.assertTrue(fr["closure_after"]["ok"])
        for f in ("verdict.json", "nsys_report.md", "nsys_lanes.svg", "xp3v2_report.md", "build_receipt.json"):
            self.assertTrue((out / f).exists(), f)

    def test_nsys_stats_failure_is_invalid_where_v1_chain_returned_a_verdict(self):
        p, out = self.job(stub="nsys_stats")
        self.assertEqual(p.returncode, 3)
        self.assertIn("XP3V2 INVALID nsys_stats", (out / "verdict_line.txt").read_text())

    def test_zero_gain_positive_control_is_reported(self):
        p, out = self.job(stub="no_gain")
        self.assertEqual(p.returncode, 0)
        self.assertIn("XP3V2 VERDICT NO_ENGAGEMENT", (out / "verdict_line.txt").read_text())

    def test_warm_stop_is_informative_exit_0(self):
        p, out = self.job(stub="stop_warm")
        self.assertEqual(p.returncode, 0)
        self.assertIn("XP3V2 STOP", (out / "verdict_line.txt").read_text())
        self.assertFalse((out / "raw_B1.json").exists())

    def test_block_failure_stops_the_attempt(self):
        p, out = self.job(stub="fail_measure")
        self.assertEqual(p.returncode, 3)
        self.assertFalse((out / "raw_B2.json").exists())
        self.assertFalse((out / "nsys_profile.log").exists())

    def test_leaked_descendant_fails_the_attempt(self):
        p, out = self.job(stub="leak_measure")
        self.assertEqual(p.returncode, 3)
        fr = json.loads((out / "final_receipt.json").read_text())
        self.assertTrue(fr["containment_events"])
        self.assertEqual(fr["descendants_at_exit"], [])
        self.assertIn("descendant", (out / "verdict_line.txt").read_text())

    def test_whole_attempt_deadline(self):
        t0 = time.monotonic()
        p, out = self.job(stub="hang_warm", extra=("--deadline", "70"))
        self.assertEqual(p.returncode, 3)
        self.assertLess(time.monotonic() - t0, 100)
        self.assertIn("cap", (out / "verdict_line.txt").read_text())

    def test_seal_mismatch_and_dirty_out_dir(self):
        out = self.root / "out_seal"
        p = subprocess.run([PY, "-B", "-I", str(self.v2 / "xp3v2_job.py"), "--seal", "0" * 32, "--out", str(out)], capture_output=True, text=True)
        self.assertEqual(p.returncode, 3)
        self.assertIn("closure before start", p.stdout)
        p = subprocess.run([PY, "-B", "-I", str(self.v2 / "xp3v2_job.py"), "--seal", self.seal, "--out", str(out)], capture_output=True, text=True)
        self.assertEqual(p.returncode, 3)
        self.assertIn("not empty", p.stdout)


if __name__ == "__main__":
    unittest.main()
