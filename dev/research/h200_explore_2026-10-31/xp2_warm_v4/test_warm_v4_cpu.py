#!/usr/bin/env python3
"""XP2 v3 warm-launcher CPU tests (stdlib only; real process trees and signals; NO GPU).
  python3 -I -B -m unittest discover -s <xp2_warm_v4 dir> -p 'test_warm_v4_*.py' -v
Every test that matters drives the ACTUAL launcher CLI (xp2_warm_launcher.py, unmodified, real flags) in a temp repo tree whose xp2_v2 payload is a fake pinned by the
temp manifest; the real xp1_warm_v2 containment module is copied unchanged. Part 1 reproduces the OLD actual-shell failures (xp2_v2/xp2_warm.sh) first; part 2 shows the
new launcher rejecting/killing the same payloads, plus valid controls."""
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(HERE))
import warm_v4_fakes as F  # noqa: E402

PY = sys.executable
LAUNCHER = HERE / "xp2_warm_launcher.py"


def md5b(b):
    return hashlib.md5(b).hexdigest()


def pgrep(mark):
    return subprocess.run(["pgrep", "-f", mark], capture_output=True, text=True).stdout.split()


def kill_mark(mark):
    subprocess.run(["pkill", "-9", "-f", mark], capture_output=True)


class Tree:
    """temp repo tree: v3 = real launcher + generated manifest; xp1_warm_v2 = the REAL containment module, unchanged; xp2_v2 = fake build/run + stub kernel."""

    def __init__(self, tmp: Path):
        self.repo = tmp / "repo"
        base = self.repo / "dev/research/h200_explore_2026-10-31"
        self.v3, self.v2, self.x1 = base / "xp2_warm_v4", base / "xp2_v2", base / "xp1_warm_v2"
        for d in (self.v3, self.v2, self.x1):
            d.mkdir(parents=True)
        shutil.copy(LAUNCHER, self.v3 / "xp2_warm_launcher.py")
        shutil.copy(BASE / "xp1_warm_v2/xp1_warm_launcher.py", self.x1 / "xp1_warm_launcher.py")
        shutil.copy(HERE / "warm_v4_fakes.py", tmp / "warm_v4_fakes.py")
        self.fakes = tmp
        (self.v2 / "xp2_kernels.cu").write_text("// stub kernel\n")
        (self.v2 / "xp2_build.py").write_text("import os,sys\nsys.path.insert(0, os.environ['FAKE_DIR'])\nimport warm_v4_fakes as F\nfrom pathlib import Path\n"
                                              "F.write_build(Path(sys.argv[1]), os.environ.get('FAKE_BUILD','ok'))\n")
        (self.v2 / "xp2_run.py").write_text("import os,sys\nsys.path.insert(0, os.environ['FAKE_DIR'])\nimport warm_v4_fakes as F\nF.run_main(sys.argv[1:])\n")
        self.manifest()
        self.stub = tmp / "nvsmi"
        self.stub.write_text('#!/bin/sh\n[ -n "$NVSMI_FAIL" ] && exit 9\necho fake-smi "$@"\n')
        self.stub.chmod(0o755)
        self.tmp = tmp

    def manifest(self):
        ents = ["../xp2_v2/xp2_build.py", "../xp2_v2/xp2_run.py", "../xp2_v2/xp2_kernels.cu", "../xp1_warm_v2/xp1_warm_launcher.py", "xp2_warm_launcher.py"]
        (self.v3 / "MD5SUMS").write_text("".join(f"{md5b((self.v3 / e).read_bytes())}  {e}\n" for e in ents))
        self.seal = md5b((self.v3 / "MD5SUMS").read_bytes())

    def run(self, env=None, seal=None, args=(), out=None, timeout=120):
        out = out or self.tmp / "out"
        e = dict(os.environ, FAKE_DIR=str(self.fakes), FAKE_V2=str(self.v2), NVSMI_FAIL="")
        e.update(env or {})
        t0 = time.time()
        r = subprocess.run([PY, "-B", str(self.v3 / "xp2_warm_launcher.py"), "--seal", seal or self.seal, "--out", str(out), "--nvidia-smi", str(self.stub), *args],
                           capture_output=True, text=True, env=e, timeout=timeout, cwd=str(self.repo))
        return r, out, time.time() - t0


class Base(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.t = Tree(Path(self.tmpdir.name))
        self.mark = "XP2V3M" + uuid.uuid4().hex[:10]
        self.addCleanup(kill_mark, self.mark)
        self.addCleanup(self.tmpdir.cleanup)

    def go(self, run="ok", mut="", build="ok", **kw):
        env = {"FAKE_RUN": run, "FAKE_MUT": mut, "FAKE_BUILD": build, "FAKE_MARK": self.mark}
        env.update(kw.pop("env", {}))
        return self.t.run(env=env, **kw)

    def receipt(self, out):
        return json.loads((out / "launcher_receipt.json").read_text())

    def assertInvalid(self, r, out, needle=None):
        self.assertEqual(r.returncode, 3, r.stdout[-600:] + r.stderr[-400:])
        self.assertIn("XP2 WARM_V4 INVALID", r.stdout)
        if needle:
            self.assertIn(needle, r.stdout, r.stdout)
        self.assertEqual(pgrep(self.mark), [], "stray process survived")


# ============================================================================================ part 1: the OLD actual shell (xp2_v2/xp2_warm.sh), reproduced first
class OldShell(Base):
    def old(self, run, signal_after=None):
        t = self.t
        shutil.copy(BASE / "xp2_v2/xp2_warm.sh", t.v2 / "xp2_warm.sh")
        (t.v2 / "MD5SUMS").write_text("".join(f"{md5b((t.v2 / n).read_bytes())}  {n}\n" for n in ("xp2_build.py", "xp2_run.py", "xp2_kernels.cu", "xp2_warm.sh")))
        out = t.tmp / "oldout"
        env = dict(os.environ, FAKE_DIR=str(t.fakes), FAKE_V2=str(t.v2), FAKE_RUN=run, FAKE_MARK=self.mark, FAKE_MUT="", PY=PY, OUT=str(out),
                   XP2_MANIFEST_MD5=md5b((t.v2 / "MD5SUMS").read_bytes()), XP2_TOTAL_CAP="60")
        p = subprocess.Popen(["bash", str(t.v2 / "xp2_warm.sh")], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if signal_after:
            for _ in range(100):
                if (out / "warm_started").exists():
                    break
                time.sleep(0.1)
            time.sleep(1.0)
            p.send_signal(signal.SIGTERM)
        so, _ = p.communicate(timeout=90)
        return p.returncode, so, out

    def test_old_normal_exit_leaves_resistant_child_and_passes(self):          # R1 reproduced: SUCCESS with a live TERM-resistant descendant
        rc, so, out = self.old("same_group")
        self.assertEqual(rc, 0, so)
        self.assertTrue((out / "JOB_STATUS").read_text().startswith("COMPLETE"))
        self.assertNotEqual(pgrep(self.mark), [], "the old shell did not leave the child alive (reproduction failed)")

    def test_old_normal_exit_session_escaped_child_passes(self):
        rc, so, out = self.old("setsid")
        self.assertEqual(rc, 0, so)
        self.assertNotEqual(pgrep(self.mark), [])

    def test_old_signal_leaves_session_escaped_child(self):
        rc, so, out = self.old("hang_escaped", signal_after=True)
        self.assertNotEqual(rc, 0)
        self.assertNotEqual(pgrep(self.mark), [], "old signal cleanup unexpectedly reaped the setsid child")


# ============================================================================================ part 2: the new launcher CLI
class NewLauncher(Base):
    def test_valid_control(self):
        r, out, dt = self.go()
        self.assertEqual(r.returncode, 0, r.stdout[-800:] + r.stderr[-400:])
        self.assertTrue(r.stdout.strip().splitlines()[-1].startswith("XP2 WARM_V4 OK"))
        rc = self.receipt(out)
        self.assertEqual([s["name"] for s in rc["steps"]], ["hw_receipt_q", "hw_receipt_csv", "build", "warm"])
        self.assertEqual([s["cap_s"] for s in rc["steps"]], [40.0, 20.0, 120.0, 480.0])
        self.assertEqual(rc["descendants_at_exit"], [])
        self.assertTrue(rc["loaded_mappings"], "no mapping observed")
        self.assertEqual(rc["path_hash_before_warm"], rc["path_hash_after_warm"])
        self.assertNotIn("123456", json.dumps(rc), "a throwaway timing value leaked into the receipt")

    # ---- seal and import
    def canary_tree(self):
        c = self.t.tmp / "canary"
        mod = self.t.x1 / "xp1_warm_launcher.py"
        mod.write_text(f"open({str(c)!r}, 'w').write('imported')\n" + mod.read_text())
        return c

    def test_bad_seal_no_import_no_child(self):
        c = self.canary_tree()
        self.t.manifest()                                     # manifest now matches the canary'd module; the ROOT seal given below is wrong
        r, out, _ = self.go(seal="0" * 32)
        self.assertInvalid(r, out, "closure before start")
        self.assertFalse(c.exists(), "pinned module was imported under a bad seal")
        self.assertFalse((out / "hw_receipt_q.log").exists())
        self.assertFalse((out / "warm_started").exists())

    def test_tampered_entry_with_matching_seal_no_import_no_child(self):
        c = self.canary_tree()                                # manifest NOT regenerated: the xp1 module differs from its pin, seal itself is right
        r, out, _ = self.go()
        self.assertInvalid(r, out, "md5 differs from the pinned")
        self.assertFalse(c.exists())
        self.assertFalse((out / "hw_receipt_q.log").exists())

    def test_manifest_missing_required_entry(self):
        lines = (self.t.v3 / "MD5SUMS").read_text().splitlines()
        (self.t.v3 / "MD5SUMS").write_text("\n".join(l for l in lines if "xp2_kernels.cu" not in l) + "\n")
        seal = md5b((self.t.v3 / "MD5SUMS").read_bytes())
        r, out, _ = self.go(seal=seal)
        self.assertInvalid(r, out, "required entries")

    def test_pinned_file_changed_during_warm(self):
        # control first: the unchanged fake passes; then a payload that edits the pinned kernel stub while it runs must fail the post-warm closure
        r, out, _ = self.go()
        self.assertEqual(r.returncode, 0, r.stdout[-400:])
        shutil.rmtree(self.t.tmp / "out")
        (self.t.v2 / "xp2_run.py").write_text((self.t.v2 / "xp2_run.py").read_text()
                                              + "\nopen(os.environ['FAKE_V2'] + '/xp2_kernels.cu', 'a').write('// changed during warm')\n")
        self.t.manifest()
        r2, out2, _ = self.go()
        self.assertInvalid(r2, out2)
        self.assertTrue("pinned xp2_kernels.cu" in r2.stdout or "closure" in r2.stdout, r2.stdout)

    def test_check_mapping_unit(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("v3m", str(self.t.v3 / "xp2_warm_launcher.py"))
        L = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(L)
        so = self.t.tmp / "obj.so"
        so.write_bytes(b"abc")
        st = os.stat(so)
        dev = f"{os.major(st.st_dev):02x}:{os.minor(st.st_dev):02x}"
        good = {"k": {"pid": 1, "perms": "r--p", "dev": dev, "inode": str(st.st_ino), "path": str(so.resolve())}}
        self.assertIsNone(L.check_mapping(good, so))
        self.assertIn("never observed", L.check_mapping({}, so))
        self.assertIn("deleted", L.check_mapping({"k": {**good["k"], "path": str(so.resolve()) + " (deleted)"}}, so))
        self.assertIn("replaced after load", L.check_mapping({"k": {**good["k"], "inode": str(st.st_ino + 1)}}, so))
        self.assertIn("replaced after load", L.check_mapping({"k": {**good["k"], "dev": "ff:ff"}}, so))

    # ---- hardware / build / warm stages
    def test_hw_receipt_failure(self):
        r, out, _ = self.go(env={"NVSMI_FAIL": "1"})
        self.assertInvalid(r, out, "hardware receipt")
        self.assertFalse((out / "build.log").exists())

    def test_build_failure_no_warm(self):
        r, out, _ = self.go(build="rc7")
        self.assertInvalid(r, out, "INVALID build")
        self.assertFalse((out / "warm_started").exists())

    def test_warm_failure(self):
        r, out, _ = self.go(run="rc5")
        self.assertInvalid(r, out, "INVALID warm")

    def test_stale_or_missing_so(self):
        for b, needle in (("noso", "no xp2_minb2.so"), ("stale", "md5 != the build receipt"), ("wrongflags", "pinned MINB=2 sm_90a command"),
                          ("nominb", "pinned MINB=2 sm_90a command"), ("wrongsrc", "source md5")):
            with self.subTest(b):
                shutil.rmtree(self.t.tmp / "out", ignore_errors=True)
                r, out, _ = self.go(build=b)
                self.assertInvalid(r, out, needle)
                self.assertFalse((out / "warm_started").exists(), "warm ran after a bad build")

    def test_so_replaced_during_warm(self):
        for run, needle in (("swap_so", "stat changed"), ("rewrite_so", "stat changed")):
            with self.subTest(run):
                shutil.rmtree(self.t.tmp / "out", ignore_errors=True)
                r, out, _ = self.go(run=run)
                self.assertInvalid(r, out, needle)

    def test_loaded_object_never_mapped(self):
        r, out, _ = self.go(mut="no_map")
        self.assertInvalid(r, out, "never observed mapping")

    # ---- receipts: each mutation must be rejected at the actual boundary
    def test_receipt_mutations_rejected(self):
        cases = {"log_no_ok": "XP2 WARM OK", "sms131": "sms 131", "minb1": "MINB", "static_err": "static errors", "nb2_not_iso": "NB2 not isolated", "sass_fail": "SASS",
                 "arm_smem": "smem", "arm_name": "name", "arm_grid": "grid", "twin_regs": "twins", "num_dup": "Cartesian", "num_missing": "Cartesian",
                 "num_K": "K=1", "num_nan": "ratio=nan", "num_ratio2": "ratio=2.0", "num_notok": "ok=False", "num_errors": "numerics_warm.json errors",
                 "gr_missing_file": "warm_timing.json", "gr_31": "32", "gr_dup": "32", "gr_notok": "graph case", "gr_K": "graph case", "gr_errors": "graph numerics errors",
                 "cells7": "8 (NB, shape) cells", "armi_diff": "arm_info", "so_md5": "so_md5"}
        for mut, needle in cases.items():
            with self.subTest(mut):
                shutil.rmtree(self.t.tmp / "out", ignore_errors=True)
                r, out, _ = self.go(mut=mut)
                self.assertInvalid(r, out, needle)

    # ---- containment, deadline, signals
    def test_normal_exit_with_resistant_children_is_invalid_and_killed(self):
        for kind in ("same_group", "setsid", "doublefork"):
            with self.subTest(kind):
                shutil.rmtree(self.t.tmp / "out", ignore_errors=True)
                r, out, dt = self.go(run=kind)
                self.assertInvalid(r, out, "left descendant")
                self.assertLess(dt, 40)
                self.assertTrue(self.receipt(out)["containment_events"])

    def test_late_orphan_after_normal_exit_is_invalid(self):
        r, out, _ = self.go(run="plain")
        self.assertInvalid(r, out, "left descendant")

    def test_normal_zombies_are_reaped_not_failures(self):
        r, out, _ = self.go(run="zombie")
        self.assertEqual(r.returncode, 0, r.stdout[-600:])
        self.assertEqual(self.receipt(out)["descendants_at_exit"], [])

    def test_hung_stage_killed_at_cap_with_escaped_resistant_child(self):
        r, out, dt = self.go(run="hang_escaped", args=("--deadline", "60"))
        self.assertInvalid(r, out, "cap")
        self.assertLess(dt, 60, "bounded by the whole-attempt deadline")

    def test_hang_without_children(self):
        r, out, dt = self.go(run="hang", args=("--deadline", "56"))
        self.assertInvalid(r, out)
        self.assertLess(dt, 56)

    def test_deadline_exhausted_before_warm(self):
        r, out, dt = self.go(args=("--deadline", "46"))
        self.assertInvalid(r, out)

    def test_exit_noticed_after_tight_cap_is_rejected(self):
        # whole deadline 52 s => warm cap about 6 s; the fake exits 0 after 6.4 s (just past the cap but before any kill): success after the cap must be INVALID
        r, out, dt = self.go(args=("--deadline", "52"), env={"FAKE_HOLD": "6.4"})
        self.assertInvalid(r, out)

    def signal_run(self, sigs, run="hang_escaped", gaps=0.3):
        env = dict(os.environ, FAKE_DIR=str(self.t.fakes), FAKE_V2=str(self.t.v2), NVSMI_FAIL="", FAKE_RUN=run, FAKE_MARK=self.mark, FAKE_MUT="", FAKE_BUILD="ok")
        out = self.t.tmp / "sigout"
        p = subprocess.Popen([PY, "-B", str(self.t.v3 / "xp2_warm_launcher.py"), "--seal", self.t.seal, "--out", str(out), "--nvidia-smi", str(self.t.stub)],
                             env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=str(self.t.repo))
        for _ in range(200):
            if (out / "warm_started").exists():
                break
            time.sleep(0.1)
        time.sleep(0.8)
        t0 = time.time()
        for s in sigs:
            p.send_signal(s)
            time.sleep(gaps)
        so, _ = p.communicate(timeout=60)
        return p.returncode, so, out, time.time() - t0

    def test_repeated_sigterm_does_not_interrupt_cleanup(self):
        rc, so, out, dt = self.signal_run([signal.SIGTERM] * 4)
        self.assertEqual(rc, 3, so)
        self.assertIn("INVALID", so)
        self.assertEqual(pgrep(self.mark), [], "the escaped resistant child survived repeated SIGTERM")
        self.assertTrue(self.receipt(out)["containment_events"])

    def test_sigint_and_sighup(self):
        for sg in (signal.SIGINT, signal.SIGHUP):
            with self.subTest(sg):
                shutil.rmtree(self.t.tmp / "sigout", ignore_errors=True)
                rc, so, out, _ = self.signal_run([sg])
                self.assertEqual(rc, 3, so)
                self.assertEqual(pgrep(self.mark), [])

    def test_signal_during_normal_phase_cannot_succeed(self):
        rc, so, out, _ = self.signal_run([signal.SIGTERM], run="ok", gaps=0.05)
        self.assertEqual(rc, 3, so)

    def test_signal_after_child_exit_before_receipts(self):
        # a signal that arrives once the warm payload already exited normally must still prevent success (latched, checked at finalisation)
        rc, so, out, _ = self.signal_run([signal.SIGTERM], run="ok", gaps=0.01)
        self.assertEqual(rc, 3, so)

    def test_post_deadline_success_is_rejected_for_an_already_exited_child(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("v3l", str(self.t.v3 / "xp2_warm_launcher.py"))
        L = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(L)
        x1 = L.load_x1()
        out = self.t.tmp / "unit"
        out.mkdir()
        att = L.make_attempt(x1, out, 50.0)                       # reserve 45 s => the step cap is ~5 s
        real = time.monotonic
        offset = [0.0]
        orig_step = x1.Attempt.step

        def step_then_jump(self_, *a, **k):
            rc = orig_step(self_, *a, **k)
            offset[0] = 100.0                                     # the launcher only 'notices' the already-exited child 100 s later
            return rc
        x1.Attempt.step = step_then_jump
        time.monotonic = lambda: real() + offset[0]
        try:
            rc = att.step3("quick", ["true"], 100)
        finally:
            time.monotonic = real
            x1.Attempt.step = orig_step
        self.assertIsNone(rc)
        self.assertIn("finished after its", att.fail)


class StaticChecks(unittest.TestCase):
    """the REAL package: manifest completeness and drift guards against the v2 source of truth."""

    def test_real_manifest_pins_everything_and_matches(self):
        mf = (HERE / "MD5SUMS")
        if not mf.exists():
            self.skipTest("not sealed yet")
        listed = {}
        for l in mf.read_text().splitlines():
            if l.strip():
                m, rel = l.split(None, 1)
                listed[rel.strip()] = m
        for rel, m in listed.items():
            self.assertEqual(md5b((HERE / rel).read_bytes()), m, rel)
        v2 = sorted(p.name for p in (BASE / "xp2_v2").iterdir() if p.is_file())
        for f in v2:
            self.assertIn(f"../xp2_v2/{f}", listed, f"v2 file {f} is not pinned")
        self.assertEqual(listed["../xp2_v2/xp2_kernels.cu"], "93cf60b50774d9d3a6353ef075053b67")
        self.assertEqual(listed["../xp1_warm_v2/xp1_warm_launcher.py"], "b99d7eb73536804e2844ad6baf9c07ca")

    def test_expected_sets_match_v2_sources(self):
        txt = (BASE / "xp2_v2/xp2_ref.py").read_text()
        import re
        scen = tuple(re.search(r"SCENARIOS = \[(.*?)\]", txt).group(1).replace('"', "").replace(" ", "").split(","))
        self.assertEqual(scen, F.SCEN)
        run = (BASE / "xp2_v2/xp2_run.py").read_text()
        self.assertIn("NS = (1, 2, 4, 8)", run)
        self.assertIn("VARIANTS = [(1, 0), (1, 1), (2, 0), (2, 1)]", run)
        self.assertIn('CHAINS = {"A": [2] * 8, "B": [3, 1, 2, 5]}', txt)
        self.assertIn('SHAPES = {"short": {"nt": 2, "reps": 256}, "long": {"nt": 1024, "reps": 1}}', run)
        import xp2_warm_launcher as L
        self.assertEqual((L.SCENARIOS, L.CHAIN_K, L.GRAPH_K), (F.SCEN, {"A": 1024, "B": 704}, {"short": 128, "long": 65536}))


if __name__ == "__main__":
    unittest.main()
