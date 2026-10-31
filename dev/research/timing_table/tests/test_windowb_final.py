"""Tests of the window-B final-table changes (KernelLab 31r rulings 4 and 6) and of the helpers of the final pipeline.

  * ruling 4: `okc_attn::attn_prep_kernel<N>` maps to the `attn` role (the role `attn_prep2_kernel` has); real kernel names of h200/results/ft2/prefill
  * ruling 6: ft1_stamp_phases.py fills `kernel_clean_us` (+ `kernel_pos`) of every decode stamp entry from the FT-1 P2 node duration of the cand side
    (FT-1 P1 time_main.json has only whole-graph event times: no per-kernel time); through the table every entry gives one residual row;
    MoE stays at 0 residual rows (rule 8 fails; asserted in test_ft1_phase_tools)
  * finalize.py helpers: OLS, the P4 status of a source path ("P4 not evaluable" is never VALID), the routing / offset columns of the final files

REAL data: h200/results/ft2/prefill/kernels_n.csv, h200/results/ft1/decode/p1/stamps_s10 (npz: needs numpy -> .venv-judge) and
h200/results/ft1/phase_split/decode/cand (tool output of ft1_phase_split.py).  SYNTHETIC: the KernelObs lists of the p2_kernel_clean unit tests.

Run:  python3 -W error::ResourceWarning -m unittest discover -s dev/research/timing_table/tests   (also under .venv-judge/bin/python)
"""
import csv
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
sys.path.insert(0, PKG)
sys.path.insert(0, os.path.join(PKG, "tools"))

import build_table                      # noqa: E402
import ft1_stamp_phases as SP           # noqa: E402
from tt import roles                    # noqa: E402
from tt.model import KernelObs          # noqa: E402
from tt.readers import ft               # noqa: E402

ROOT = Path(build_table.ROOT)
FT2_PREFILL = ROOT / "h200/results/ft2/prefill/kernels_n.csv"
FT1 = ROOT / "h200/results/ft1"
P2_CAND = FT1 / "phase_split/decode/cand"
STAMPS = FT1 / "decode/p1/stamps_s10"
FINAL = ROOT / "dev/research/windowB_results_2026-10-31/final"
TOOLS = ROOT / "dev/research/windowB_results_2026-10-31/tools"
try:
    import numpy   # noqa: F401
    HAVE_NUMPY = True
except ImportError:
    HAVE_NUMPY = False
DECODE_PROFILE = "problems/decode_layer/np2rr_v2b/profiles/cand_v2bw4.72eeacf87bc548ee.json"


class AttnPrepRole(unittest.TestCase):
    PREP2 = "okc_attn::attn_prep2_kernel(const unsigned char *, const unsigned char *, const int *, int, int, const int *, int, int, int, unsigned char *, unsigned char *, int)"
    PREP_T2 = "void okc_attn::attn_prep_kernel<(int)2>(const unsigned char *, const unsigned char *, const int *, int, int, const int *, int, int, int, unsigned char *, unsigned char *, int)"

    def test_prep_kernel_template_maps_to_the_role_of_prep2(self):
        self.assertEqual(roles.role_of(self.PREP2, "prefill_layer")[0], "attn")
        for n in (1, 2):
            r, src = roles.role_of(self.PREP_T2.replace("<(int)2>", f"<(int){n}>"), "prefill_layer")
            self.assertEqual(r, "attn")
            self.assertIn("NAME_ROLE attn", src)
        self.assertEqual(roles.role_of(self.PREP_T2, "prefill_layer")[0], roles.role_of(self.PREP2, "prefill_layer")[0])

    def test_other_names_unchanged(self):
        for n, want in (("void okc_attn::attn_fwd_kernel<(int)1>(x)", "attn"), ("okc_attn::attn_combine2_kernel(x)", "attn"),
                        ("void okc::moe_fused<0>(x)", "moe"), ("nvjet_sm90_tst_x", "dense_group"), ("some_new_kernel(x)", "unmapped")):
            self.assertEqual(roles.role_of(n, "prefill_layer")[0], want, n)

    @unittest.skipUnless(FT2_PREFILL.exists(), "needs the fetched ft2 prefill node trace")
    def test_real_ft2_prefill_names_have_no_unmapped_kernel(self):
        with open(FT2_PREFILL, newline="") as fh:
            names = {r["kernel"] for r in csv.DictReader(fh)}
        prep = sorted(n for n in names if "attn_prep" in n)
        self.assertTrue(any("attn_prep_kernel<(int)2>" in n for n in prep), prep)          # MEASURED: the 4 shapes of the window-B trace
        self.assertTrue(any("attn_prep2_kernel" in n for n in prep), prep)
        self.assertEqual([n for n in names if roles.role_of(n, "prefill_layer")[0] == "unmapped"], [])


def kobs(pos, name, dur):
    return KernelObs(name=name, pos=pos, dur_us=dur, excl_a_us=dur, excl_b_us=dur, overlap_us=0.0, gap_before_us=0.0, grid=None, source="syn", pass_name="nsys")


QKV = "void sk2_kernel<(int)1, (int)8, (int)3, (int)1, (int)4, (int)2, (int)6, (bool)1>(x)"
O = "void sk2_kernel<(int)1, (int)8, (int)4, (int)1, (int)4, (int)1, (int)4, (bool)1>(x)"


class StampCleanTime(unittest.TestCase):
    CASE = {"batch": 1, "ctx": 80000, "layer": "sliding", "q_len": 1, "spread": "fixed", "load": "decode 1"}

    def test_unique_role_gives_duration_and_position(self):
        w = []
        shapes = {0: dict(case=self.CASE, kernels=[kobs(0, QKV, 9.824), kobs(1, "okc::attn_kernel<1>", 5.0), kobs(2, O, 7.872)])}
        self.assertEqual(SP.p2_kernel_clean(shapes, "decode_layer", self.CASE, "o", w, "T1/o"), (7.872, 2))
        self.assertEqual(w, [])

    def test_ambiguous_or_missing_role_stays_null_with_a_warning(self):
        w = []
        shapes = {0: dict(case=self.CASE, kernels=[kobs(0, QKV, 9.0), kobs(1, QKV, 8.0)])}
        self.assertEqual(SP.p2_kernel_clean(shapes, "decode_layer", self.CASE, "qkv", w, "T1/qkv"), (None, None))
        self.assertEqual(SP.p2_kernel_clean(shapes, "decode_layer", self.CASE, "o", w, "T1/o"), (None, None))
        self.assertEqual(SP.p2_kernel_clean(shapes, "decode_layer", dict(self.CASE, batch=16), "qkv", w, "T16/qkv"), (None, None))
        self.assertEqual(len(w), 3)

    @unittest.skipUnless(HAVE_NUMPY and STAMPS.exists() and (P2_CAND / "kernels_n.csv").exists(),
                         "decode npz needs numpy (.venv-judge) and the fetched FT-1 decode stamps + phase_split output")
    def test_real_ft1_decode_every_entry_has_a_clean_time_and_a_residual_row(self):
        """REAL FT-1 stamps_s10 + the P2 split of the cand side: 14 of 14 entries non-null, matching the P2 file; the table emits 14 residual rows"""
        with tempfile.TemporaryDirectory() as td:
            res = Path(td) / "ft1"
            shutil.copytree(STAMPS, res / "decode/p1/stamps_s10")
            shutil.copytree(P2_CAND, res / "phase_split/decode/cand", ignore=shutil.ignore_patterns("phase_*"))
            warn = []
            doc, rws = SP.decode_phases(res, "stack10", warn)
            self.assertEqual(warn, [])
            self.assertEqual(len(doc["shapes"]), 14)
            self.assertTrue(all(isinstance(s["kernel_clean_us"], float) and s["kernel_clean_us"] > 0 for s in doc["shapes"]))
            self.assertTrue(all(isinstance(s["kernel_pos"], int) for s in doc["shapes"]))
            p2 = ft.read_nsys(res / "phase_split/decode/cand", "decode_layer")
            for s in doc["shapes"]:
                sh = next(v for v in p2.values() if v["case"] == s["case"])
                k = next(k for k in sh["kernels"] if k.pos == s["kernel_pos"])
                self.assertAlmostEqual(s["kernel_clean_us"], k.dur_us, places=6)
                self.assertEqual(roles.role_of(k.name, "decode_layer")[0], s["kernel_role"])
            out = Path(td) / "ph.json"
            SP._dump(doc, out)
            cfg = {"table": "t", "problem": "decode_layer", "candidate": "stack10",
                   "inputs": [{"kind": "judge_profile", "path": DECODE_PROFILE, "sol_only": True},
                              {"kind": "ft_nsys", "dir": str(res / "phase_split/decode/cand")},
                              {"kind": "phases_json", "path": str(out)}],
                   "router_folded_into_pooler": True, "router_folded_overrides": [{"match": {"batch": 32, "q_len": 1}, "value": False}]}
            _, num, _, _ = build_table.build(cfg, str(ROOT))
            resid = [r for r in num if r["op_type"] == "residual"]
            self.assertEqual(len(resid), 14)
            stamped = {(json.dumps(s["case"], sort_keys=True), s["kernel_role"]): s for s in doc["shapes"]}
            want = sorted(round(s["kernel_clean_us"] - sum(p["us"] for p in s["phases"]), 4) for s in stamped.values())
            self.assertEqual(sorted(round(r["clean_us"], 4) for r in resid), want)


def load_finalize():
    spec = importlib.util.spec_from_file_location("wb_finalize", TOOLS / "finalize.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@unittest.skipUnless((TOOLS / "finalize.py").exists(), "window-B final pipeline not in this checkout")
class FinalPipelineHelpers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.F = load_finalize()

    def test_ols_exact_line(self):
        r = self.F.ols([1.0, 2.0, 3.0, 4.0], [3.0, 5.0, 7.0, 9.0])
        self.assertAlmostEqual(r["slope"], 2.0)
        self.assertAlmostEqual(r["intercept"], 1.0)
        self.assertAlmostEqual(r["r2"], 1.0)

    def test_ols_constant_regressor_is_reported_not_divided(self):
        r = self.F.ols([1.0, 1.0, 1.0], [0.4, 0.5, 0.6])
        self.assertIsNone(r["slope"])
        self.assertIn("constant", r["degenerate"])

    def test_p4_not_evaluable_is_never_valid(self):
        for src in ("h200/results/ft2/bf16/kernels_n.csv", "h200/results/ft2/prefill/phase_prefill_p3.csv", "h200/results/ft_phase/bf16/phase_bf16_c0.csv"):
            self.assertTrue(self.F.p4_of(src).startswith("P4 not evaluable"), src)
        # A1 / M1: logs exist but the frozen tool cannot read them; F1: no log
        self.assertTrue(self.F.log_verdict("h200/results/a1_attn_stamps/clk_p1.csv").startswith("P4 not evaluable"))
        self.assertTrue(self.F.log_verdict("h200/results/m1_moe_ncu/clk_bs32.csv").startswith("P4 not evaluable"))
        self.assertTrue(self.F.log_verdict("h200/results/f1_spans/clk_none.csv").startswith("P4 not evaluable"))
        self.assertTrue(self.F.p4_of("h200/results/ft1/decode/p1/time_main.json").startswith("VALID"))

    @unittest.skipUnless((FINAL / "moe_shape_totals.csv").exists(), "final/ not built")
    def test_final_routing_and_gate_labels(self):
        for name in ("moe", "decode_v2bw4", "decode_stack10"):
            with open(FINAL / f"{name}_shape_totals.csv", newline="") as fh:
                rows = list(csv.DictReader(fh))
            self.assertTrue(rows)
            for r in rows:
                self.assertEqual(r["gate1_actual_basis"], "n/a by construction (actual != SOL basis)")
                self.assertEqual(r["gate1_sol_check"], "PASS")
                self.assertAlmostEqual(float(r["actual_minus_implied_nominal_us"]), float(r["floor_sum_actual_nominal_us"]) - float(r["floor_sum_implied_nominal_us"]), places=3)
                self.assertNotIn("FAIL", json.dumps(r))
        with open(FINAL / "bf16_shape_totals.csv", newline="") as fh:
            rows = list(csv.DictReader(fh))
        self.assertEqual(len(rows), 30)
        self.assertTrue(all(r["offset_us"] != "" and "SPLIT DISTORTED" in r["time_moved_detail"] for r in rows))
        for r in rows:
            p1 = float(r["time_moved_detail"].split("clean event median ")[1].split(" us")[0])
            self.assertAlmostEqual(float(r["offset_us"]), p1 - float(r["clean_us"]), places=2)

    @unittest.skipUnless((FINAL / "prefill_shape_totals.csv").exists(), "final/ not built")
    def test_final_prefill_p1_stays_invalid(self):
        with open(FINAL / "prefill_shape_totals.csv", newline="") as fh:
            rows = list(csv.DictReader(fh))
        self.assertEqual(len(rows), 8)
        for r in rows:
            self.assertIn("INVALID (P4: power-capped, SM 1275-1830)", r["time_moved_detail"])
            self.assertNotIn("clean event median", r["time_moved_detail"])


if __name__ == "__main__":
    unittest.main()
