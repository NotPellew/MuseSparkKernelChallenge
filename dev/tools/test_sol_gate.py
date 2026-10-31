"""Unit tests for dev/tools/sol_gate.py (CPU only):  OKC_NOLOCK=1 dev/gpurun .venv-judge/bin/python -m unittest dev/tools/test_sol_gate.py"""
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sol_gate as sg  # noqa: E402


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


if __name__ == "__main__":
    unittest.main()
