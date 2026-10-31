"""CPU tests of the XP3 v3 supervisor on real processes (escaping descendants, timeouts, the shared deadline, SIGTERM) and of the WHOLE job chain on a sandbox
copy with stub tools (fabricated sides). The child/driver/stub scripts are the pinned v2 test constants with the module name swapped to v3."""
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
V2 = HERE.parent / "xp3_v2"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(V2))
import test_xp3v2_containment as t2  # noqa: E402  (pinned: CHILD, DRIVER, STUB_RUN, TOOLS, pid_gone)

PY = sys.executable
DRIVER3 = t2.DRIVER.replace("xp3v2_job", "xp3v4_job")


class TestContainmentV3(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="xp3v4_c_"))
        self.addCleanup(self.cleanup)
        (self.tmp / "child.py").write_text(t2.CHILD)
        (self.tmp / "driver.py").write_text(DRIVER3)

    def cleanup(self):
        for p in self.tmp.glob("**/m.*"):
            try:
                os.kill(int(p.read_text()), signal.SIGKILL)
            except (OSError, ValueError):
                pass
        shutil.rmtree(self.tmp, True)

    def drive(self, scn, cap=30, deadline=300):
        out = self.tmp / f"o_{scn}"
        out.mkdir()
        p = subprocess.run([PY, "-B", "-I", str(self.tmp / "driver.py"), str(HERE), str(out), scn, str(cap), str(deadline), str(self.tmp / "child.py")],
                           capture_output=True, text=True, timeout=120)
        line = [l for l in p.stdout.splitlines() if l.startswith("RESULT ")]
        self.assertTrue(line, p.stdout + p.stderr)
        marks = {m.suffix: int(m.read_text()) for m in out.glob("m.*") if m.read_text().strip()}
        return json.loads(line[-1][7:]), marks

    def dead(self, marks):
        time.sleep(0.2)
        for k, pid in marks.items():
            self.assertTrue(t2.pid_gone(pid), f"escaped process {k} pid {pid} survived")

    def test_clean_exit(self):
        res, _ = self.drive("clean")
        self.assertEqual((res["rc"], res["fail"], res["events"]), (0, None, []))

    def test_escapees_after_a_normal_exit(self):
        res, marks = self.drive("escape_then_normal_exit")
        self.assertIsNone(res["rc"])
        self.assertIn("left descendant", res["fail"])
        self.assertEqual(res["final_survivors"], [])
        self.assertGreaterEqual(len(marks), 2)
        self.dead(marks)

    def test_orphan(self):
        res, marks = self.drive("orphaned_after_parent_death")
        self.assertIn("left descendant", res["fail"])
        self.assertIn(".c", marks)
        self.dead(marks)

    def test_timeout_term_ignoring_and_session_escapee(self):
        t0 = time.monotonic()
        res, marks = self.drive("ignore_term_forever", cap=3)
        self.assertLess(time.monotonic() - t0, 30)
        self.assertIn("step cap", res["fail"])
        self.assertEqual(res["final_survivors"], [])
        self.dead(marks)

    def test_shared_deadline_with_the_30s_reserve(self):
        t0 = time.monotonic()
        res, marks = self.drive("sleep", cap=500, deadline=35.5)           # 35.5 - 30 reserve -> the step gets ~5.5 s whatever its own cap
        self.assertLess(time.monotonic() - t0, 30)
        self.assertIn("exceeded", res["fail"])
        self.dead(marks)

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
        self.dead({m.suffix: int(m.read_text()) for m in out.glob("m.*")})


def sandbox_stub_run():
    s = t2.STUB_RUN
    s = s.replace("import xp3v2_fixtures as fx, xp3v2_spec as S",
                  "sys.path.insert(0, str(HERE.parent / 'xp3_v3'))\nimport xp3v4_fixtures as fx, xp3v2_spec as S")
    return s


class TestWholeJobChainV3(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(tempfile.mkdtemp(prefix="xp3v4_chain_"))
        x = cls.root / "dev/research/h200_explore_2026-10-31"
        cls.v2, cls.v3 = x / "xp3_v2", x / "xp3_v3"
        cls.v2.mkdir(parents=True)
        cls.v3.mkdir(parents=True)
        for src, dst in ((V2, cls.v2), (HERE, cls.v3)):
            for f in src.glob("*"):
                if f.is_file() and f.name not in ("MD5SUMS",) and f.suffix in (".py", ".cu", ".md", ".sh"):
                    shutil.copy(f, dst / f.name)
        (cls.v2 / "xp3v2_run.py").write_text(sandbox_stub_run())
        (x / "xp1_alu_headroom").mkdir()
        (x / "xp1_alu_headroom/xp1_kernels.cu").write_text("// stub reader\n")
        (x / "common").mkdir()
        shutil.copy(V2.parent / "common/sass_hist.py", x / "common/sass_hist.py")
        (cls.root / "reference.py").write_text("# stub\n")
        (cls.root / "checks.py").write_text("# stub\n")
        cls.bin = cls.root / "bin"
        cls.bin.mkdir()
        for name, body in t2.TOOLS.items():
            body = body.replace("xp3v2_fixtures", "xp3v4_fixtures")
            (cls.bin / name).write_text(f"#!{PY}\n" + textwrap.dedent(body))
            (cls.bin / name).chmod(0o755)
        lines = []
        for rel in (sorted(p.name for p in cls.v3.glob("*") if p.is_file())
                    + [f"../xp3_v2/{p.name}" for p in sorted(cls.v2.glob("*")) if p.is_file()]
                    + ["../xp1_alu_headroom/xp1_kernels.cu", "../common/sass_hist.py", "../../../../reference.py", "../../../../checks.py"]):
            lines.append(f"{hashlib.md5((cls.v3 / rel).read_bytes()).hexdigest()}  {rel}")
        (cls.v3 / "MD5SUMS").write_text("\n".join(lines) + "\n")
        cls.seal = hashlib.md5((cls.v3 / "MD5SUMS").read_bytes()).hexdigest()

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.root, True)

    def job(self, stub="", extra=(), timeout=300):
        out = self.root / f"out_{len(list(self.root.glob('out_*')))}"
        env = {**os.environ, "XP3V2_STUB": stub, "XP3V2_STUB_DIR": str(self.v3), "PATH": f"{self.bin}:{os.environ['PATH']}"}
        p = subprocess.run([PY, "-B", "-I", str(self.v3 / "xp3v4_job.py"), "--seal", self.seal, "--out", str(out),
                            "--nvidia-smi", str(self.bin / "nvidia-smi"), "--nvcc", str(self.bin / "nvcc"),
                            "--cuobjdump", str(self.bin / "cuobjdump"), "--nsys", str(self.bin / "nsys"), *extra],
                           capture_output=True, text=True, timeout=timeout, env=env)
        return p, out

    def test_full_chain_valid_fabricated_sides(self):
        p, out = self.job()
        line = (out / "verdict_line.txt").read_text().strip()
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr + line)
        self.assertTrue(line.startswith("XP3V4 VERDICT COMP_EQUIVALENT"), line)
        fr = json.loads((out / "final_receipt.json").read_text())
        self.assertEqual((fr["containment_events"], fr["descendants_at_exit"], fr["deadline_overrun"]), ([], [], False))
        self.assertTrue(fr["closure_after"]["ok"])
        self.assertLess(fr["elapsed_s"], 1200)
        for f in ("verdict.json", "nsys_report.md", "nsys_lanes.svg", "xp3v4_report.md", "build_receipt.json", "nsys_summary.json"):
            self.assertTrue((out / f).exists(), f)

    def test_nsys_stats_failure_is_invalid(self):
        p, out = self.job(stub="nsys_stats")
        self.assertEqual(p.returncode, 3)
        self.assertIn("XP3V4 INVALID nsys_stats", (out / "verdict_line.txt").read_text())

    def test_zero_gain_positive_control(self):
        p, out = self.job(stub="no_gain")
        self.assertEqual(p.returncode, 0)
        self.assertIn("XP3V4 VERDICT NO_ENGAGEMENT", (out / "verdict_line.txt").read_text())

    def test_warm_stop_exit_0(self):
        p, out = self.job(stub="stop_warm")
        self.assertEqual(p.returncode, 0)
        self.assertIn("XP3V4 STOP", (out / "verdict_line.txt").read_text())

    def test_block_failure_and_leak(self):
        p, out = self.job(stub="fail_measure")
        self.assertEqual(p.returncode, 3)
        self.assertFalse((out / "raw_B2.json").exists())
        p, out = self.job(stub="leak_measure")
        self.assertEqual(p.returncode, 3)
        fr = json.loads((out / "final_receipt.json").read_text())
        self.assertTrue(fr["containment_events"])
        self.assertEqual(fr["descendants_at_exit"], [])

    def test_whole_attempt_deadline_and_late_block(self):
        t0 = time.monotonic()
        p, out = self.job(stub="hang_warm", extra=("--deadline", "70"))
        self.assertEqual(p.returncode, 3)
        self.assertLess(time.monotonic() - t0, 100)
        self.assertIn("cap", (out / "verdict_line.txt").read_text())

    def test_seal_mismatch_and_dirty_out_dir(self):
        out = self.root / "out_seal"
        p = subprocess.run([PY, "-B", "-I", str(self.v3 / "xp3v4_job.py"), "--seal", "0" * 32, "--out", str(out)], capture_output=True, text=True)
        self.assertEqual(p.returncode, 3)
        self.assertIn("closure before start", p.stdout)
        p = subprocess.run([PY, "-B", "-I", str(self.v3 / "xp3v4_job.py"), "--seal", self.seal, "--out", str(out)], capture_output=True, text=True)
        self.assertEqual(p.returncode, 3)
        self.assertIn("not empty", p.stdout)

    def test_edited_pinned_v2_file_blocks_the_start(self):
        shutil.copy(self.v2 / "xp3v2_spec.py", self.v2 / "spec.bak")
        try:
            (self.v2 / "xp3v2_spec.py").write_text((self.v2 / "xp3v2_spec.py").read_text() + "\n# edited\n")
            out = self.root / "out_edit"
            p = subprocess.run([PY, "-B", "-I", str(self.v3 / "xp3v4_job.py"), "--seal", self.seal, "--out", str(out)], capture_output=True, text=True)
            self.assertEqual(p.returncode, 3)
            self.assertIn("xp3v2_spec.py", p.stdout)
        finally:
            shutil.copy(self.v2 / "spec.bak", self.v2 / "xp3v2_spec.py")
            (self.v2 / "spec.bak").unlink()


if __name__ == "__main__":
    unittest.main()
