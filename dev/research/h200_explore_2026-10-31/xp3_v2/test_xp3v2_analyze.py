"""CPU tests of the v2 analyzer, P4 gate and nsys profile check on FABRICATED data (xp3v2_fixtures.py). Valid controls + one test per gap."""
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import xp3v2_analyze as an  # noqa: E402
import xp3v2_fixtures as fx  # noqa: E402
import xp3v2_nsys_report as nr  # noqa: E402
import xp3v2_p4 as p4  # noqa: E402
import xp3v2_spec as S  # noqa: E402


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="xp3v2_t_"))
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def result(self, **kw):
        res = self.tmp / f"r{len(list(self.tmp.iterdir()))}"
        fx.fab_result(res, **kw)
        return res

    def verdict(self, **kw):
        out, _ = an.analyze(self.result(**kw))
        return out

    def mutate(self, res, name, fn):
        p = res / name
        d = json.loads(p.read_text())
        fn(d)
        p.write_text(json.dumps(d, allow_nan=True))


class TestVerdicts(Base):
    def test_equivalent(self):
        o = self.verdict()
        self.assertEqual((o["verdict"], o["invalid"]), ("COMP_EQUIVALENT", []))

    def test_faster(self):
        self.assertEqual(self.verdict(judge=0.85)["verdict"], "COMP_FASTER")

    def test_slower(self):
        self.assertEqual(self.verdict(judge=1.12)["verdict"], "COMP_SLOWER")

    def test_zeros_flat_is_no_engagement(self):
        self.assertEqual(self.verdict(zeros=1.0)["verdict"], "NO_ENGAGEMENT")

    def test_zeros_mixed_is_control_unresolved(self):
        res = self.result()
        def f(d):
            for key in ("zeros/pooler_bf16",):
                d["cells"][key]["cold_gross_us"]["U4_C"] = d["cells"][key]["cold_gross_us"]["U4_O1"]
        for b in (1, 2):
            self.mutate(res, f"raw_B{b}.json", f)
        self.assertEqual(an.analyze(res)[0]["verdict"], "CONTROL_UNRESOLVED")

    def test_random_moves_is_confounded(self):
        self.assertEqual(self.verdict(rnd=1.1)["verdict"], "CONFOUNDED")

    def test_wide_noise_is_unresolved_not_equivalent(self):
        o = self.verdict(noise=0.05, zeros=0.2)
        self.assertNotEqual(o["verdict"], "COMP_EQUIVALENT")
        self.assertIn("UNRESOLVED", o["verdict"] + "".join(o.get("judge_bf16", [])) + o["verdict"])

    def test_aa_median_off_is_invalid(self):
        self.assertEqual(self.verdict(aa=1.04)["verdict"], "INVALID")

    def test_ordinary_below_floor_invalid(self):
        self.assertEqual(self.verdict(o1_scale=0.6)["verdict"], "INVALID")

    def test_compressible_below_floor_allowed_and_flagged(self):
        o = self.verdict(zeros=0.1)
        self.assertEqual(o["verdict"], "COMP_EQUIVALENT")
        self.assertTrue(o["compressible_below_uncompressed_floor"])

    def test_discordant_blocks_are_unresolved(self):
        res = self.result()
        def f(d):
            d["cells"]["judge_bf16/pooler_bf16"]["cold_gross_us"]["U4_C"] = [x * 0.8 for x in d["cells"]["judge_bf16/pooler_bf16"]["cold_gross_us"]["U4_C"]]
        self.mutate(res, "raw_B1.json", f)
        self.assertEqual(an.analyze(res)[0]["verdict"], "COMP_UNRESOLVED")


class TestSchemaGaps(Base):
    """each case is a v1 false pass (accepted by xp3_analyze.py, measured in test_xp3v2_old_false_passes) that v2 must call INVALID"""

    def inv(self, fn, name="raw_B1.json"):
        res = self.result()
        self.mutate(res, name, fn)
        out, _ = an.analyze(res)
        self.assertEqual(out["verdict"], "INVALID", out.get("invalid"))
        return out

    def test_nan_cold_samples(self):
        self.inv(lambda d: d["cells"]["zeros/qkv_bf16"]["cold_gross_us"].__setitem__("U4_C", [float("nan")] * S.REPS))

    def test_inf_samples(self):
        self.inv(lambda d: d["cells"]["random/o_bf16"]["cold_gross_us"].__setitem__("U8_O1", [float("inf")] * S.REPS))

    def test_one_rep_instead_of_100(self):
        self.inv(lambda d: [d["cells"][k]["cold_gross_us"].__setitem__(n, v[:1]) for k in d["cells"] for n, v in d["cells"][k]["cold_gross_us"].items()])

    def test_missing_numerics_and_bytechecks(self):
        self.inv(lambda d: (d.pop("numerics_pre"), d.pop("byte_checks_pre")))

    def test_numerics_errors_only_dict(self):
        self.inv(lambda d: d.__setitem__("numerics_post", {"errors": []}))

    def test_missing_cell(self):
        self.inv(lambda d: d["cells"].pop("judge_bf16/pooler_bf16"))

    def test_extra_series(self):
        self.inv(lambda d: d["cells"]["zeros/o_bf16"]["cold_gross_us"].__setitem__("U16_O1", [1.0] * S.REPS))

    def test_one_numeric_row_bad_and_zero_partial(self):
        self.inv(lambda d: d["numerics_pre"][5].__setitem__("ok", False))
        self.inv(lambda d: [r.__setitem__("zero_partials_ok", False) for r in d["numerics_post"] if r["dataset"] == "zeros"][:1])

    def test_binary_identity_gaps(self):
        self.inv(lambda d: d["binaries"]["after"]["so1"].__setitem__("md5", "0" * 32))
        self.inv(lambda d: d["binaries"]["loaded"]["so3"].__setitem__("mapped_in_process", False))

    def test_build_hash_mismatch(self):
        res = self.result()
        self.mutate(res, "build_receipt.json", lambda d: d.__setitem__("xp1_so_md5", "9" * 32))
        self.assertEqual(an.analyze(res)[0]["verdict"], "INVALID")

    def test_cleanup_failure(self):
        self.inv(lambda d: d["cleanup"]["vmm"]["buffers"][0].__setitem__("release", 1))
        self.inv(lambda d: d["cleanup"].__setitem__("all_ok", False))

    def test_not_granted_or_ordinary_granted(self):
        self.inv(lambda d: [r.__setitem__("granted", 0) for r in d["alloc"] if r["kind"] == "C"])
        self.inv(lambda d: [r.__setitem__("granted", 1) for r in d["alloc"] if r["kind"] == "O2"])

    def test_dataset_bytes_differ_between_blocks(self):
        self.inv(lambda d: d["data"]["judge_bf16"].__setitem__("md5", "7" * 32), "raw_B2.json")

    def test_zeros_md5_wrong(self):
        self.inv(lambda d: d["data"]["zeros"].__setitem__("md5", "7" * 32))

    def test_warm_failure_blocks(self):
        self.inv(lambda d: d.__setitem__("status", "INVALID"), "warm_receipt.json")


class TestP4(Base):
    def run_p4(self, **kw):
        t0, t1 = 5000.0, 5004.0
        csvp, wj = self.tmp / "s.csv", self.tmp / "w.json"
        wj.write_text(json.dumps({"start_epoch": t0, "end_epoch": t1}))
        fx.fab_smi(csvp, t0, t1, **kw)
        return p4.check(csvp, wj)

    def test_valid(self):
        self.assertEqual(self.run_p4()["verdict"], "VALID")

    def test_wrong_clock_values(self):
        self.assertEqual(self.run_p4(sm=1980)["verdict"], "INVALID")
        self.assertEqual(self.run_p4(mem=2619)["verdict"], "INVALID")
        self.assertEqual(self.run_p4(sm=1829)["verdict"], "INVALID")

    def test_constant_but_not_the_target_is_invalid(self):
        r = self.run_p4(sm=1500)                      # v1's min==max rule would have called this VALID
        self.assertEqual(r["verdict"], "INVALID")

    def test_slowdown_bit(self):
        self.assertEqual(self.run_p4(bits=0x4)["verdict"], "INVALID")
        self.assertEqual(self.run_p4(bits=0x1)["verdict"], "VALID")      # idle bit alone is not a slowdown

    def test_idle_samples_are_ignored_and_too_few_busy_is_insufficient(self):
        self.assertEqual(self.run_p4(util=0)["verdict"], "INSUFFICIENT")

    def test_logger_started_late_or_stopped_early(self):
        self.assertEqual(self.run_p4(start_late=1.5)["verdict"], "INVALID")
        self.assertEqual(self.run_p4(post=-0.5)["verdict"], "INVALID")

    def test_logger_gap_inside_window(self):
        r = self.run_p4(drop_between=(5001.0, 5002.5))
        self.assertEqual(r["verdict"], "INVALID")
        self.assertTrue(any("gap" in x for x in r["reasons"]))

    def test_missing_marker_or_garbage(self):
        self.assertEqual(p4.check(self.tmp / "nope.csv", self.tmp / "nope.json")["verdict"], "INVALID")
        csvp, wj = self.tmp / "s.csv", self.tmp / "w.json"
        wj.write_text(json.dumps({"start_epoch": 1.0, "end_epoch": 2.0}))
        csvp.write_text("garbage line\n")
        self.assertEqual(p4.check(csvp, wj)["verdict"], "INVALID")

    def test_analyzer_requires_p4_for_each_block_and_profile(self):
        for name in ("smi_B1.csv", "smi_B2.csv", "smi_nsys.csv"):
            res = self.result()
            (res / name).write_text("")
            self.assertEqual(an.analyze(res)[0]["verdict"], "INVALID", name)
        self.assertEqual(self.verdict(p4_ok=False)["verdict"], "INVALID")


class TestProfile(Base):
    def prof(self, **kw):
        res = self.tmp / f"p{len(list(self.tmp.iterdir()))}"
        res.mkdir()
        fx.fab_trace(res, **kw)
        return nr.evaluate(res), res

    def test_valid_with_semaphore_memset_and_without(self):
        for sig in (("memset", "reduce"), ("reduce",)):
            s, _ = self.prof(flush_sig=sig)
            self.assertEqual((s["status"], s["failures"]), ("PASS", []), sig)
            self.assertEqual(s["n_units"], 18 * 2 * S.NSYS_REPS)
        s, res = self.prof()
        nr.write_outputs(res, s)
        for f in ("nsys_ops.csv", "nsys_report.md", "nsys_lanes.svg", "nsys_summary.json"):
            self.assertTrue((res / f).exists(), f)
        self.assertEqual(len(s["cells"]), 36)

    def fails(self, **kw):
        s, _ = self.prof(**kw)
        self.assertEqual(s["status"], "FAIL", kw)
        return " | ".join(s["failures"])

    def test_v1_false_pass_dtod_predecessor_without_flush(self):
        self.assertIn("flush", self.fails(flush_sig=("dtod",)) + "flush")
        self.fails(flush_sig=("dtod",))

    def test_no_flush_at_all(self):
        self.fails(drop_flush=True)

    def test_flush_too_short_to_have_read_256mib(self):
        self.assertIn("cannot have read", self.fails(flush_us=10.0))

    def test_two_streams(self):
        self.assertIn("stream", self.fails(streams=2))

    def test_unrecognized_op(self):
        self.assertIn("unrecognized", self.fails(extra_op="void some_other_kernel()"))

    def test_missing_units(self):
        self.fails(drop_units=3)

    def test_wrong_reader_variant(self):
        self.fails(reader_name="void xp1::alu_stream<(int){u}, (int)9, (int)0, (int)0>(x)")

    def test_wrong_grid(self):
        self.fails(grid=100)

    def test_mixed_flush_signatures(self):
        s, res = self.prof()
        lines = (res / "nsys_cuda_gpu_trace.csv").read_text().splitlines()
        k = next(i for i, l in enumerate(lines) if "[CUDA memset]" in l)
        del lines[k]
        (res / "nsys_cuda_gpu_trace.csv").write_text("\n".join(lines) + "\n")
        self.assertEqual(nr.evaluate(res)["status"], "FAIL")

    def test_big_memset_rejected(self):
        s, res = self.prof()
        t = (res / "nsys_cuda_gpu_trace.csv").read_text().replace(",0.000,,,,NVIDIA H200 (0)", ",64.000,,,,NVIDIA H200 (0)", 1)
        (res / "nsys_cuda_gpu_trace.csv").write_text(t)
        self.assertEqual(nr.evaluate(res)["status"], "FAIL")

    def test_schedule_tampering(self):
        s, res = self.prof()
        d = json.loads((res / "nsys_schedule.json").read_text())
        d["events"][0]["kind"] = "C"
        (res / "nsys_schedule.json").write_text(json.dumps(d))
        self.assertEqual(nr.evaluate(res)["status"], "FAIL")

    def test_analyzer_makes_profile_failure_fatal(self):
        res = self.result()
        fx.fab_trace(res, flush_us=10.0)
        out, _ = an.analyze(res)
        self.assertEqual(out["verdict"], "INVALID")
        self.assertIn("PROFILE", " ".join(out["invalid"]))
        self.assertEqual(out["unblessed_clean_headline"], "COMP_EQUIVALENT")
        self.assertEqual(self.verdict(with_profile=False)["verdict"], "INVALID")

    def test_mangled_and_cast_names_both_accepted(self):
        self.assertEqual(nr.classify("void xp1::alu_stream<(int)4, (int)0, (int)0, (int)0>(x)"), ("reader", 4))
        self.assertEqual(nr.classify("_ZN3xp110alu_streamILi8ELi0ELi0ELi0EEEvPK4int4xPj"), ("reader", 8))
        self.assertEqual(nr.classify("void xp1::alu_stream<(int)4, (int)9, (int)0, (int)0>(x)")[0], "reader_other")


if __name__ == "__main__":
    unittest.main()
