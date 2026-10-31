"""v2.1.1b test copy (2026-10-31 ~10:30 CET): window-B replay counts dedupe repeated table rows (final_v2/ added a 3rd copy).
Unit tests for dev/tools/sol_gate_v211.py (alt-draft tests merged + v2.1) (CPU only):  OKC_NOLOCK=1 dev/gpurun .venv-judge/bin/python -m unittest dev/tools/test_sol_gate_v211.py"""
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sol_gate_v211 as sg  # noqa: E402


class Thresholds(unittest.TestCase):
    F = 10_000.0

    def test_floor_at_below_above(self):
        self.assertEqual(sg.flags_for(self.F, self.F), [])                       # at: not below -> pass
        self.assertEqual(sg.flags_for(math.nextafter(self.F, 0), self.F), ["SUSPECT_FLOOR"])  # just below
        self.assertEqual(sg.flags_for(self.F * 0.96, self.F), ["SUSPECT_FLOOR"])  # no 0.95x slack
        self.assertEqual(sg.flags_for(self.F * 1.0001, self.F), [])              # above

    def test_speedup_at_below_above(self):
        self.assertEqual(sg.flags_for(2 * self.F, self.F, 10.0), [])             # at 10x: not above
        self.assertEqual(sg.flags_for(2 * self.F, self.F, 9.99), [])
        self.assertEqual(sg.flags_for(2 * self.F, self.F, math.nextafter(10.0, 11)), ["SUSPECT_SPEEDUP"])
        self.assertEqual(sg.flags_for(2 * self.F, self.F, None), [])

    def test_no_floor_is_a_flag(self):
        for bad in (None, 0.0, -1.0, float("nan"), float("inf")):
            self.assertIn("NO_FLOOR", sg.flags_for(5.0, bad), bad)

    def test_both(self):
        self.assertEqual(sg.flags_for(1.0, self.F, 50.0), ["SUSPECT_FLOOR", "SUSPECT_SPEEDUP"])


class Enforce(unittest.TestCase):
    def rows(self):
        return [{"track": "bf16", "shape": "x", "t_ns": 1.0, "floor_ns": 2.0, "speedup": None, "flags": ["SUSPECT_FLOOR"]},
                {"track": "bf16", "shape": "y", "t_ns": 3.0, "floor_ns": 2.0, "speedup": None, "flags": []}]

    def test_hard_fail_without_override(self):
        with self.assertRaises(sg.SuspectNumber):
            sg.enforce(self.rows(), None, None)
        with self.assertRaises(sg.SuspectNumber):
            sg.enforce(self.rows(), "   ", None)

    def test_clean_rows_pass(self):
        r = sg.enforce([self.rows()[1]], None, None)
        self.assertTrue(r[0]["d1_eligible"])

    def test_override_logged_and_not_d1(self):
        with tempfile.TemporaryDirectory() as d:
            r = sg.enforce(self.rows(), "known: flush disabled in this probe", d, tool="test")
            self.assertFalse(r[0]["d1_eligible"]) ; self.assertTrue(r[0]["overridden"])
            self.assertTrue(r[1]["d1_eligible"])
            log = json.loads((Path(d) / sg.OVERRIDE_FILE).read_text())
            self.assertEqual(log[0]["reason"], "known: flush disabled in this probe")
            for k in ("user", "time_utc", "time_local", "rows"):
                self.assertIn(k, log[0])
            sg.enforce(self.rows(), "second", d)  # appends, never overwrites
            self.assertEqual(len(json.loads((Path(d) / sg.OVERRIDE_FILE).read_text())), 2)


class Floors(unittest.TestCase):
    def test_hw_constants(self):
        self.assertEqual(sg.HW_H200["hbm_bytes_per_s"], 4.8e12)
        self.assertEqual(sg.HW_H200["bf16_dense_flops_per_s"], 989e12)
        self.assertEqual(sg.HW_LOCAL["hbm_bytes_per_s"], 896e9)
        self.assertEqual(sg.HW_LOCAL["bf16_dense_flops_per_s"], 87.9e12)
        self.assertEqual(sg.local_hw(2452)["bf16_dense_flops_per_s"], 87.9e12)
        self.assertEqual(sg.local_hw(2000)["bf16_dense_flops_per_s"], 87.9e12)  # never scaled down
        self.assertAlmostEqual(sg.local_hw(3090)["bf16_dense_flops_per_s"], 87.9e12 * 3090 / 2452)

    def test_scored_shapes_use_task_floor_every_track(self):
        for track in ("bf16", "attention", "moe", "decode", "prefill"):
            p = sg.problem(track)
            for sc in p.scored():
                v, src = sg.floor_ns(track, sc, sg.HW_H200)
                f = p.ref.speed_of_light_ns(**sg._norm(sc), hw=sg.HW_H200)
                self.assertEqual(v, max(sc["_floor_us"] * 1e3, f), (track, sc))  # both are lower bounds
                self.assertIn("TASK.md" if sc["_floor_us"] * 1e3 >= f else "speed_of_light_ns", src)
                v2, src2 = sg.floor_ns(track, sg.rc.case_label(sc), sg.HW_H200)  # same via the text form
                self.assertEqual(v2, v)

    def test_formula_le_task_and_local_ge_h200(self):
        for track in ("bf16", "attention", "moe", "decode", "prefill"):
            for sc in sg.problem(track).scored():
                ref = sg.problem(track).ref
                f = ref.speed_of_light_ns(**sg._norm(sc), hw=sg.HW_H200)
                # TASK.md prints floors rounded to 0.1 us; the formula (no router_load) is <= it up to that rounding
                self.assertLessEqual(f, sc["_floor_us"] * 1e3 + 50.0, (track, sc))
                loc, _ = sg.floor_ns(track, sc, sg.HW_LOCAL)
                self.assertGreater(loc, f, (track, sc))  # local HW is slower -> higher floor

    def test_nearby_bf16_has_formula_floor(self):
        v, src = sg.floor_ns("bf16", "m 2, layer qkv_gate", sg.HW_H200)
        self.assertIsNotNone(v)
        self.assertIn("speed_of_light_ns", src)

    def test_lossy_label_resolves_by_load(self):
        v, _ = sg.floor_ns("moe", "bs=1 ep8 load=decode 1", sg.HW_H200)
        self.assertEqual(v, 11.4e3)
        v, _ = sg.floor_ns("attention", "batch=1 ctx=80000 layer=full load=decode 1", sg.HW_H200)
        self.assertEqual(v, 4.3e3)
        v, src = sg.floor_ns("attention", "batch=2 ctx=80000 layer=full load=decode 1", sg.HW_H200)  # disagrees
        self.assertIsNone(v)

    def test_bad_shape_gives_no_floor(self):
        v, src = sg.floor_ns("bf16", {"m": 2, "layer": "no_such_layer"}, sg.HW_H200)
        r = sg.gate_row("bf16", {"m": 2, "layer": "no_such_layer"}, 1e5, sg.HW_H200)
        self.assertIsNone(v)
        self.assertIn("NO_FLOOR", r["flags"])



class Compressed(unittest.TestCase):
    """v2: floor on bytes actually moved for declared lossless weight compression (T3 20261031-0920)."""
    DECL = {"md5": "x", "track": "bf16", "min_weight_bits": 12, "citation": "test"}

    def test_pooler_m1_numbers(self):
        r = sg.gate_row("bf16", "m 1, layer pooler", 13440.0, sg.HW_H200, compression=self.DECL)
        # nominal: 4096*8192*2 + 8192*2 + 4096*2 bytes / 4.8e12 ; compressed: weight term * 12/16
        w, a = 4096 * 8192 * 2, 8192 * 2 + 4096 * 2
        self.assertAlmostEqual(r["floor_compressed_ns"], 1e9 * (0.75 * w + a) / 4.8e12, delta=1e-6)
        self.assertGreaterEqual(r["floor_nominal_ns"], 1e9 * (w + a) / 4.8e12 - 1e-6)
        self.assertEqual(r["floor_basis"], "compressed")
        self.assertEqual(r["flags"], [])                       # 13.44 us: below nominal, above compressed
        n = sg.gate_row("bf16", "m 1, layer pooler", 13440.0, sg.HW_H200)
        self.assertEqual(n["flags"], ["SUSPECT_FLOOR"])         # undeclared: nominal gate unchanged

    def test_still_hard_below_compressed(self):
        r = sg.gate_row("bf16", "m 1, layer pooler", 9000.0, sg.HW_H200, compression=self.DECL)
        self.assertEqual(r["flags"], ["SUSPECT_FLOOR"])

    def test_router_fp32_stays_nominal(self):
        r = sg.gate_row("bf16", "m 1, layer router", 1.0, sg.HW_H200, compression=self.DECL)
        self.assertAlmostEqual(r["floor_compressed_ns"], 1e9 * (256 * 8192 * 4 + 8192 * 2 + 256 * 4) / 4.8e12,
                               delta=1e-6)

    def test_no_formula_is_no_floor_with_reason(self):
        d = dict(self.DECL, track=None)
        r = sg.gate_row("moe", "bs 16, sharding ep8", 5000.0, sg.HW_H200, compression=d)
        self.assertIn("NO_FLOOR", r["flags"])
        self.assertIn("no compressed-bytes floor formula", r["floor_source"])

    def test_bad_bits_is_no_floor(self):
        for b in (None, 0, 17):
            r = sg.gate_row("bf16", "m 1, layer o", 5000.0, sg.HW_H200, compression=dict(self.DECL, min_weight_bits=b))
            self.assertIn("NO_FLOOR", r["flags"], b)

    def test_registry_md5_and_label(self):
        e = sg.compression_for_file(sg.REPO / "h200/candidates/bf16_proj/board1030_r13hybrid/cand_r13_hybrid_frozen.py")
        self.assertIsNotNone(e)
        self.assertEqual(e["min_weight_bits"], 12)
        self.assertIsNone(sg.compression_for_file(sg.REPO / "reference.py"))
        self.assertIs(sg.compression_for_label("r13hybrid (board, FT-2 + ft_phase)")["md5"], e["md5"])
        self.assertIsNone(sg.compression_for_label("stack10 decode"))


WB = "dev/research/windowB_results_2026-10-31"
CAND = "h200/candidates/bf16_proj/board1030_r13hybrid/cand_r13_hybrid_frozen.py"


class V21(unittest.TestCase):
    def test_v1_untouched(self):
        self.assertEqual(sg.md5_file(Path(sg.v1.__file__)), sg.V1_MD5)

    def test_md5_checked_on_real_file_not_label(self):
        reg = json.loads(sg.REGISTRY.read_text())
        self.assertTrue(sg.verified(reg["compression"][0]))
        bad = json.loads(sg.REGISTRY.read_text())
        bad["compression"][0]["md5"] = "0" * 32
        self.assertFalse(sg.verified(bad["compression"][0]))
        self.assertIsNone(sg.compression_for_label("r13hybrid (board, FT-2 + ft_phase)", reg=bad))
        gone = json.loads(sg.REGISTRY.read_text())
        gone["compression"][0]["path"] = "h200/candidates/no_such_file.py"
        self.assertIsNone(sg.compression_for_label("r13hybrid", reg=gone))

    def test_provenance(self):
        e = sg.compression_for_file(sg.REPO / CAND)
        self.assertTrue(sg.provenance_ok(e, "h200/results/ft2/bf16/kernels_n.csv"))
        self.assertFalse(sg.provenance_ok(e, "dev/research/timing_table/out/ft2_bf16_local_shape_totals.csv"))
        self.assertFalse(sg.provenance_ok(e, None))

    def test_measured_wins_when_larger_h200_only(self):
        e = sg.compression_for_file(sg.REPO / CAND)
        m = sg.measured_for("bf16", "m=1 layer=pooler load=decode 1", "r13hybrid x", e)
        self.assertIsNotNone(m)
        r = sg.gate_row("bf16", "m 1, layer pooler", 13440.0, sg.HW_H200, compression=e, measured=m)
        self.assertEqual(r["floor_basis"], "measured")
        self.assertAlmostEqual(r["floor_ns"], 1e9 * (50881792 + 2134272) / 4.8e12, delta=1e-6)
        self.assertEqual(r["flags"], [])
        self.assertEqual(sg.gate_row("bf16", "m 1, layer pooler", 11000.0, sg.HW_H200, compression=e,
                                     measured=m)["flags"], ["SUSPECT_FLOOR"])  # under measured, over declared
        loc = sg.gate_row("bf16", "m 1, layer pooler", 1e5, sg.local_hw(), compression=e, measured=m)
        self.assertEqual(loc["floor_basis"], "compressed")
        self.assertIsNone(sg.measured_for("bf16", "m=8 layer=pooler load=decode 8", "r13hybrid", e))

    def test_declared_fallback_strict_at_threshold(self):
        e = sg.compression_for_file(sg.REPO / CAND)
        for shape in ("m=8 layer=pooler load=decode 8", "m=16 layer=pooler load=decode 16"):
            f = sg.gate_row("bf16", shape, None, sg.HW_H200, compression=e)["floor_ns"]
            self.assertEqual(sg.gate_row("bf16", shape, f, sg.HW_H200, compression=e)["flags"], [])
            self.assertEqual(sg.gate_row("bf16", shape, math.nextafter(f, 0), sg.HW_H200, compression=e)["flags"],
                             ["SUSPECT_FLOOR"])
            self.assertLess(f, sg.floor_ns("bf16", shape, sg.HW_H200)[0])

    def test_track_mismatch_is_no_floor(self):
        e = sg.compression_for_file(sg.REPO / CAND)
        self.assertIn("NO_FLOOR", sg.gate_row("moe", "bs 16, sharding ep8", 5e4, sg.HW_H200, compression=e)["flags"])

    def test_replay_window_b(self):
        rows, _ = sg.replay([WB], sg.HW_H200)
        bf = [r for r in rows if r["track"] == "bf16"]
        self.assertTrue(bf)
        self.assertEqual([r for r in bf if r["flags"]], [])
        sub = [r for r in bf if r["t_ns"] < r["floor_nominal_ns"]]
        # final_v2/ (dd7dc9ad, 09:41) re-tabulates the same rows: count distinct rows (4: pooler m1/m8/m16, unpooler m16)
        self.assertEqual(len({(r["shape"], r.get("side"), r["t_ns"]) for r in sub}), 4)
        self.assertEqual({r["floor_basis"] for r in sub}, {"measured", "compressed"})
        for r in sub:
            self.assertEqual(r["clean_source"], "h200/results/ft2/bf16/kernels_n.csv")
        nonbf = [r for r in rows if r["track"] != "bf16"]
        self.assertTrue(all(r["floor_basis"] == "nominal" for r in nonbf))

    def test_replay_matches_v1_outside_declarations(self):
        rows, _ = sg.replay([WB], sg.HW_H200)
        v1rows, _ = sg.v1.replay([WB], sg.HW_H200)
        self.assertEqual(len(rows), len(v1rows))
        for a, b in zip(rows, v1rows):
            if a["floor_basis"] == "nominal":
                self.assertEqual((a["floor_ns"], a["flags"]), (b["floor_ns"], b["flags"]))
        self.assertFalse(any("NO_FLOOR" in r["flags"] for r in rows))
        self.assertEqual(len({(r["shape"], r.get("side"), r["t_ns"]) for r in v1rows if r["flags"]}), 4)
        self.assertEqual(sum(bool(r["flags"]) for r in rows), 0)

    def test_replay_unstamped_label_keeps_nominal(self):
        rows, _ = sg.replay(["dev/research/timing_table/out"], sg.HW_H200)
        lab = [r for r in rows if "r13hybrid" in str(r.get("side"))]
        for r in lab:
            if r.get("clean_source") is None:
                self.assertEqual(r["floor_basis"], "nominal")


if __name__ == "__main__":
    unittest.main()
