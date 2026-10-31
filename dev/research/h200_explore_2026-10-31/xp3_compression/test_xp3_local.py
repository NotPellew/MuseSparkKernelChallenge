"""CPU-only tests for XP3 (no CUDA): analyzer verdict logic on fabricated data, nsys parser, imports of the pinned XP1 pieces."""
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "common"))
sys.path.insert(0, str(HERE.parent / "xp1_alu_headroom"))
import xp3_analyze as an  # noqa: E402
import xp3_run  # noqa: E402,F401  (imports the pinned XP1 driver; must not touch CUDA at import)


def fab(res: Path, zeros=0.2, rnd=1.0, judge=1.0, aa=1.0, o1_scale=1.0, granted=True, p4=True, seed=3):
    r = random.Random(seed)
    (res / "probe.json").write_text(json.dumps({"verdict": "GRANTED" if granted else "STOP", "reason": "", "query": {}}))
    factor = {"zeros": zeros, "random": rnd, "judge_bf16": judge}
    for b in (1, 2):
        cells = {}
        for ds in an.DATASETS:
            for sname, nb in (("o_bf16", 16777216), ("qkv_bf16", 37748736), ("pooler_bf16", 67108864)):
                base = (nb / 4.0e12 * 1e6 + 3.0) * o1_scale
                raw = {"cold_net_us": {}, "warm_net_us": {}}
                for series in raw:
                    for u in (4, 8):
                        for kind, f in (("O1", 1.0), ("O2", aa), ("C", factor[ds])):
                            raw[series][f"U{u}_{kind}"] = [base * f * (1 + r.gauss(0, 0.004)) for _ in range(100)]
                cells[f"{ds}/{sname}"] = {"bytes": nb, **raw}
        (res / f"raw_B{b}.json").write_text(json.dumps({"cells": cells, "xp1_so_md5": "abc"}))
        (res / f"sass_gate_measure{b}.json").write_text(json.dumps({"pass": True}))
        (res / f"numerics_B{b}.json").write_text(json.dumps({"errors": []}))
        if p4:
            (res / f"p4_B{b}.json").write_text(json.dumps({"logs": [{"verdict": "VALID"}]}))


class T(unittest.TestCase):
    def run_case(self, **kw):
        with tempfile.TemporaryDirectory() as d:
            res = Path(d)
            fab(res, **kw)
            out, cells = an.analyze(res)
            return out

    def test_neutral(self):
        self.assertEqual(self.run_case()["verdict"], "COMP_NEUTRAL")

    def test_faster(self):
        self.assertEqual(self.run_case(judge=0.85)["verdict"], "COMP_FASTER")

    def test_slower(self):
        self.assertEqual(self.run_case(judge=1.12)["verdict"], "COMP_SLOWER")

    def test_zeros_not_faster_is_no_engagement(self):
        self.assertEqual(self.run_case(zeros=1.0)["verdict"], "NO_ENGAGEMENT")

    def test_random_moves_is_confounded(self):
        self.assertEqual(self.run_case(rnd=1.1)["verdict"], "CONFOUNDED")

    def test_aa_bad_invalid(self):
        self.assertEqual(self.run_case(aa=1.04)["verdict"], "INVALID")

    def test_ordinary_below_floor_invalid(self):
        self.assertEqual(self.run_case(o1_scale=0.6)["verdict"], "INVALID")

    def test_compressible_below_floor_is_allowed_and_flagged(self):
        o = self.run_case(zeros=0.1)
        self.assertEqual(o["verdict"], "COMP_NEUTRAL")
        self.assertTrue(o["compressible_below_uncompressed_floor"])

    def test_not_granted_or_no_p4_invalid(self):
        self.assertEqual(self.run_case(granted=False)["verdict"], "INVALID")
        self.assertEqual(self.run_case(p4=False)["verdict"], "INVALID")


if __name__ == "__main__":
    unittest.main()
