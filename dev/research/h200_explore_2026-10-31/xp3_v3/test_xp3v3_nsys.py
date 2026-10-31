"""CPU tests for the XP3 v3 F2 repair: the actual v2 reporter / analyzer CLIs PASS each wrong trace (reproduced), the v3 ones FAIL it, next to a good control.
Fabricated traces only (xp3v3_fixtures); the expected launch configuration is SOURCE-derived (reduce_config_1d), never read from data."""
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
V2 = HERE.parent / "xp3_v2"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(V2))
import xp3v2_analyze as an2  # noqa: E402
import xp3v2_spec as S  # noqa: E402
import xp3v3_analyze as an3  # noqa: E402
import xp3v3_fixtures as fx  # noqa: E402
import xp3v3_nsys_report as nr3  # noqa: E402

PY = sys.executable


def cli(script: Path, res: Path):
    p = subprocess.run([PY, "-B", "-I", str(script), str(res)], capture_output=True, text=True, timeout=300)
    return p.returncode, p.stdout.strip().splitlines()[-1] if p.stdout.strip() else p.stderr[-300:]


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="xp3v3_n_"))
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def prof_dir(self, **kw):
        res = self.tmp / f"p{len(list(self.tmp.iterdir()))}"
        res.mkdir()
        (res / "hw_receipt.csv").write_text("name, uuid, driver_version\nNVIDIA H200, GPU-417689ee-46b6, 580.173.02\n")
        (res / "nsys_receipt.json").write_text(json.dumps(fx.fab_receipt("nsys", 0, S.NSYS_REPS)))
        fx.fab_trace(res, **kw)
        return res


class TestSourceDerivedConfig(unittest.TestCase):
    def test_flush_configuration_for_the_released_buffer(self):
        c = nr3.reduce_config_1d(S.FLUSH_BYTES // 4, 132)
        self.assertEqual((c["block"], c["grid"], c["semaphore_bytes"], c["global_reduce"]), ((512, 1, 1), (1, 528, 1), 4, True))
        self.assertEqual(S.FLUSH_BYTES // 4, 67108864)

    def test_derivation_is_a_function_of_the_case_not_a_constant(self):
        self.assertEqual(nr3.reduce_config_1d(67108864, 114)["grid"], (1, 512, 1))        # other SM count: 114*4=456 is clamped up to ceil(131072/256)=512
        self.assertEqual(nr3.reduce_config_1d(1 << 12, 132)["global_reduce"], False)       # a small input needs no semaphore
        self.assertNotEqual(nr3.reduce_config_1d(1 << 20, 132)["grid"], (1, 528, 1))


class TestV3Trace(Base):
    def test_control_passes_both_checkers_and_the_summary_is_complete(self):
        res = self.prof_dir()
        self.assertEqual(cli(V2 / "xp3v2_nsys_report.py", res)[0], 0)
        self.assertEqual(cli(HERE / "xp3v3_nsys_report.py", res)[0], 0)
        s = nr3.evaluate(res)
        self.assertEqual((s["status"], s["failures"], s["n_units"]), ("PASS", [], 2160))
        self.assertEqual(s["flush_signatures"], [["memset", "flush_reduce"]])
        self.assertEqual(s["expected_flush_config"], {"block": (512, 1, 1), "grid": (1, 528, 1), "semaphore_bytes": 4})
        for f in ("nsys_ops.csv", "nsys_report.md", "nsys_lanes.svg", "nsys_summary.json"):
            self.assertTrue((res / f).exists(), f)

    def test_h200_device_index_other_than_zero_is_fine(self):
        self.assertEqual(nr3.evaluate(self.prof_dir(device="NVIDIA H200 (3)"))["status"], "PASS")

    MUTATIONS = {
        "foreign max reduction, 1x1": dict(reduce_name="void foreign::reduce_kernel<double, Maximum>()", reduce_axes=(1, 1, 1, 1, 1, 1)),
        "foreign reduction with the right launch": dict(reduce_name="void foreign::reduce_kernel<double, Maximum>()"),
        "blank device/context/stream": dict(blank=("Device", "Ctx", "Strm")),
        "blank stream only": dict(blank=("Strm",)),
        "wrong device": dict(device="NVIDIA RTX 5070 Ti (7)"),
        "reader GrdY/BlkZ launch": dict(reader_axes=(264, 23, 1, 512, 1, 2)),
        "reader not 512 threads": dict(reader_axes=(264, 1, 1, 256, 2, 1)),
        "memset with a launch field": dict(memset_axes=("", "", "", "512", "", ""), memset_bytes="0.004"),
        "memset with Reg/Trd": dict(memset_other=("32", "", "")),
        "memset of the wrong size (32 B)": dict(memset_semaphore_bytes=32),
        "memset Bytes column not 0.000": dict(memset_bytes="0.004"),
        "reduction with the other-shape grid": dict(reduce_axes=(1, 1024, 1, 512, 1, 1)),
        "reduction block Y/Z dropped": dict(reduce_axes=(1, 528, 1, 512, 2, 1)),
        "no semaphore memset": dict(flush_sig=("reduce",)),
        "reduction of another dtype (lambda spelled differently)": dict(reduce_name=fx.REDUCE_NAME.replace("<float, float, float>", "<double, double, double>")),
        "mangled reduction name (unpredeclared)": dict(reduce_name="_ZN2at6native13reduce_kernelILi512ELi1ENS0_8ReduceOpIfE"),
        "second stream": dict(alt_stream_every=7),
    }
    def test_actual_cli_old_v2_passes_and_v3_rejects_each_mutation(self):
        old_pass = []
        for name, kw in self.MUTATIONS.items():
            res = self.prof_dir(**kw)
            rc3, line3 = cli(HERE / "xp3v3_nsys_report.py", res)
            self.assertEqual(rc3, 3, f"v3 accepted: {name}: {line3}")
            rc2, _ = cli(V2 / "xp3v2_nsys_report.py", res)
            if rc2 == 0:
                old_pass.append(name)
        # the cases the review proved plus reader-axis/stream variants: v2 really passed them, so the repair is not a vacuous test
        for must in ("foreign max reduction, 1x1", "foreign reduction with the right launch", "blank device/context/stream", "wrong device",
                     "reader GrdY/BlkZ launch", "memset with a launch field", "reduction with the other-shape grid", "no semaphore memset"):
            self.assertIn(must, old_pass, f"v2 did not pass {must}: the control is not reproducing the old defect")

    def test_actual_analyzers_old_v2_verdict_vs_v3_invalid(self):
        for name in ("foreign max reduction, 1x1", "blank device/context/stream", "wrong device", "reader GrdY/BlkZ launch", "memset with a launch field"):
            res = tempfile.mkdtemp(dir=self.tmp)
            res = Path(res)
            fx.fab_result(res)
            fx.fab_trace(res, **self.MUTATIONS[name])
            self.assertEqual(an2.analyze(res)[0]["verdict"], "COMP_EQUIVALENT", name)       # v2: scientific verdict on a wrong trace
            out, _ = an3.analyze(res)
            self.assertEqual(out["verdict"], "INVALID", name)
            self.assertIn("PROFILE", " ".join(out["invalid"]))
            self.assertEqual(out["unblessed_clean_headline"], "COMP_EQUIVALENT")
        res = Path(tempfile.mkdtemp(dir=self.tmp))
        fx.fab_result(res)
        self.assertEqual(an3.analyze(res)[0]["verdict"], "COMP_EQUIVALENT")                  # valid control through the v3 analyzer

    def test_hardware_receipt_must_be_one_h200(self):
        res = self.prof_dir()
        (res / "hw_receipt.csv").write_text("name, uuid\nNVIDIA H200, a\nNVIDIA H200, b\n")
        self.assertEqual(nr3.evaluate(res)["status"], "FAIL")
        (res / "hw_receipt.csv").write_text("name, uuid\nNVIDIA RTX 5070 Ti, a\n")
        self.assertEqual(nr3.evaluate(res)["status"], "FAIL")

    def test_receipt_device_must_be_the_132_sm_h200(self):
        res = self.prof_dir()
        d = json.loads((res / "nsys_receipt.json").read_text())
        d["device"]["sms"] = 114
        (res / "nsys_receipt.json").write_text(json.dumps(d))
        self.assertEqual(nr3.evaluate(res)["status"], "FAIL")

    def test_kept_v2_behaviours(self):
        self.assertEqual(nr3.classify("void xp1::alu_stream<(int)4, (int)0, (int)0, (int)0>(x)"), ("reader", 4))
        self.assertEqual(nr3.classify("void xp1::alu_stream<8, 0, 0, 0>(x)"), ("reader", 8))                 # bare numbers
        self.assertEqual(nr3.classify("_ZN3xp110alu_streamILi8ELi0ELi0ELi0EEEvPK4int4xPj"), ("reader", 8))    # mangled reader
        self.assertEqual(nr3.classify(fx.REDUCE_NAME)[0], "flush_reduce")
        self.assertEqual(nr3.classify(fx.REDUCE_NAME.replace("(int)", ""))[0], "flush_reduce")               # bare-number spelling
        self.assertEqual(nr3.classify("void at::native::reduce_kernel<(int)512, (int)1, at::native::ReduceOp<float>>(T3)")[0], "other")
        for kw in (dict(flush_sig=("dtod",)), dict(drop_flush=True), dict(flush_us=10.0), dict(extra_op="void some_other_kernel()"), dict(drop_units=3)):
            self.assertEqual(nr3.evaluate(self.prof_dir(**kw))["status"], "FAIL", kw)


if __name__ == "__main__":
    unittest.main()
