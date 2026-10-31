"""Unit tests for build_table.py.  Run:  python3 -m unittest discover -s dev/research/timing_table/tests   (repo root or anywhere)
Needs the repo's raw files (the samples read h200/results/...); no GPU, no torch, no numpy."""
import csv
import glob
from pathlib import Path
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
sys.path.insert(0, PKG)

import build_table                      # noqa: E402
from tt import floors as F              # noqa: E402
from tt import grouping, inputs, pdl, table   # noqa: E402
from tt.model import PhaseObs, ShapeObs, KernelObs   # noqa: E402
from tt.readers import event_timing, judge_profile, ncu_sass, nsys_trace, smi, stamps   # noqa: E402
from tt.refmodel import RefModel        # noqa: E402
from tt.roles import role_of            # noqa: E402

ROOT = build_table.ROOT
CFGS = sorted(glob.glob(os.path.join(PKG, "configs", "sample_*.json")))
_BUILT = {}


def built(cfg_path):
    if cfg_path not in _BUILT:
        cfg = json.loads(Path(cfg_path).read_text())
        _BUILT[cfg_path] = (cfg,) + build_table.build(cfg, ROOT)
    return _BUILT[cfg_path]


class ReferenceFormulas(unittest.TestCase):
    """RefModel (no torch) must reproduce the judge's own speed_of_light_ns in the judge profile JSONs."""

    def _cases(self, rel, problem):
        _, shapes = judge_profile.read(os.path.join(ROOT, rel))
        from tt.roles import case_from_judge
        return [(case_from_judge(problem, s["case"]), s["sol_ns"]) for s in shapes]

    def test_bf16_all_30_shapes_exact(self):
        for case, sol in self._cases("dev/r13_hybrid/profiles/cand_r13_hybrid_frozen.9217ec59230544c6.json", "bf16_proj"):
            f = F.bf16_floors(case)
            self.assertAlmostEqual(f.sol_ns, sol, delta=sol * 1e-6, msg=str(case))
            self.assertAlmostEqual(f.total()[0] / F.BW_NOM * 1e9, sol, delta=sol * 1e-6) if f.sol_bytes_ns >= f.sol_flops_ns else None

    def test_attention_all_shapes_exact(self):
        for case, sol in self._cases("problems/attention_decode/rebase/profiles/cand_vj_hard3.73302b07de254974.json", "attention_decode"):
            f = F.attention_floors(case)
            self.assertAlmostEqual(f.sol_ns, sol, delta=sol * 1e-6, msg=str(case))
            b, fl = f.total()
            self.assertAlmostEqual(max(b / F.BW_NOM, fl / F.FL_NOM) * 1e9, sol, delta=sol * 1e-6)

    def test_components_equal_reference_branches_without_judge_terms(self):
        """INDEPENDENT of the judge: with the router terms at the reference's lower bounds the components reproduce the
        reference's byte and FLOP totals exactly (decode, prefill, MoE)."""
        cases = [("decode_layer", dict(batch=b, ctx=80000, layer=l, q_len=q, spread=sp))
                 for b, q, sp in ((1, 1, "fixed"), (16, 1, "agentic"), (32, 8, "agentic"), (1, 8, "fixed")) for l in ("sliding", "full")]
        cases += [("prefill_layer", dict(batch=1, ctx=32768, layer="full", q_len=16384, spread="fixed")),
                  ("prefill_layer", dict(batch=4, ctx=80000, layer="sliding", q_len=753, spread="fixed"))]
        for prob, c in cases:
            f = F.layer_floors(prob, c, None)
            b, fl = f.total()
            self.assertAlmostEqual(b / F.BW_NOM * 1e9, f.sol_bytes_ns, delta=f.sol_bytes_ns * 1e-9, msg=str(c))
            self.assertAlmostEqual(fl / F.FL_NOM * 1e9, f.sol_flops_ns, delta=max(f.sol_flops_ns * 1e-9, 1e-6), msg=str(c))
        for bs in (1, 8, 16, 32, 128, 256):
            f = F.moe_floors(dict(bs=bs, sharding="ep8"), None)
            b, fl = f.total()
            self.assertAlmostEqual(b / F.BW_NOM * 1e9, f.sol_bytes_ns, delta=f.sol_bytes_ns * 1e-9)
            self.assertAlmostEqual(fl / F.FL_NOM * 1e9, f.sol_flops_ns, delta=max(f.sol_flops_ns * 1e-9, 1e-6))

    def test_implied_router_terms_reproduce_judge_sol(self):
        _, shapes = judge_profile.read(os.path.join(ROOT, "problems/decode_layer/np2rr_v2b/profiles/cand_v2bw4.72eeacf87bc548ee.json"))
        from tt.roles import case_from_judge
        for s in shapes:
            c = case_from_judge("decode_layer", s["case"])
            f = F.layer_floors("decode_layer", c, s["sol_ns"])
            self.assertAlmostEqual(f.sol_ns, s["sol_ns"], delta=s["sol_ns"] * 1e-9)
            touched = f.components["moe"].nbytes / (3 * 4096 * 4096 * (0.5 + 1 / 16))
            self.assertGreaterEqual(touched, 1 - 1e-9)

    def test_sol_branch_helpers(self):
        r = RefModel("decode_layer")
        c = dict(batch=1, ctx=80000, layer="sliding", q_len=1, spread="fixed")
        self.assertAlmostEqual(max(r.sol_bytes_ns(**c), r.sol_flops_ns(**c)), r.sol_ns(**c), delta=1e-6)


class FloorSumPerShape(unittest.TestCase):
    """SPEC UNIT TEST: the per-kernel floors of a shape sum to that shape's speed_of_light_ns within 1 %.
    (Sum of the bytes floors and sum of the FLOP floors separately: their max is the bound; the sum of per-kernel BINDING floors
    can exceed it where kernels bind differently, which the shape total row reports.)"""

    def test_every_sample_shape(self):
        n = 0
        for c in CFGS:
            cfg, ctx, rows, totals, checks = built(c)
            for sid, chk in checks.items():
                n += 1
                s = max(chk["sum_bytes"] / F.BW_NOM, chk["sum_flops"] / F.FL_NOM) * 1e9
                self.assertAlmostEqual(s / chk["sol_ns"], 1.0, delta=0.01, msg=f"{cfg['table']} {sid}")
                self.assertEqual(chk["coverage_missing"], [], msg=f"{cfg['table']} {sid}: components without a kernel")
                # and against the JUDGE's own number when the source has it
                so = ctx.shapes[sid]
                if so.judge_sol_us:
                    self.assertAlmostEqual(s / 1e3 / so.judge_sol_us, 1.0, delta=0.01, msg=f"{cfg['table']} {sid} vs judge SOL")
        self.assertGreaterEqual(n, 40)

    def test_binding_sum_never_below_bound(self):
        for c in CFGS:
            cfg, ctx, rows, totals, checks = built(c)
            for sid, chk in checks.items():
                self.assertGreaterEqual(chk["bind_sum_us"], chk["sol_ns"] / 1e3 * (1 - 1e-6), msg=sid)


class Pdl(unittest.TestCase):
    def test_rules_on_synthetic_replay(self):
        # k0 [0,10]; k1 starts inside k0 [8,20] (PDL); k2 after a 5 ns gap [25,30]
        a = pdl.attribute([(0, 10_000), (8_000, 20_000), (25_000, 30_000)])
        self.assertEqual([round(x, 3) for x in a["a"]], [10.0, 10.0, 5.0])
        self.assertEqual([round(x, 3) for x in a["b"]], [8.0, 12.0, 5.0])
        self.assertEqual([round(x, 3) for x in a["overlap"]], [0.0, 2.0, 0.0])
        self.assertEqual([round(x, 3) for x in a["gap"]], [0.0, 0.0, 5.0])
        self.assertAlmostEqual(sum(a["a"]) + sum(a["gap"]), 30.0)      # A + gaps = the span
        self.assertAlmostEqual(sum(a["b"]) + sum(a["gap"]), 30.0)

    def test_moved_flag_threshold(self):
        self.assertTrue(pdl.moved_flag(5.15, 3.22))
        self.assertFalse(pdl.moved_flag(10.0, 9.2))        # 8 %
        self.assertTrue(pdl.moved_flag(10.0, 8.9))         # 11 %
        self.assertFalse(pdl.moved_flag(0.1, 0.12))        # tiny absolute change

    def test_matches_nsys_summary_exposed_column(self):
        """rule A == the 'exposed' column of h200/results/s8d_nsys/summary.txt (written by the box-side script)"""
        txt = Path(os.path.join(ROOT, "h200/results/s8d_nsys/summary.txt")).read_text()
        for T in (1, 8, 16, 128, 256):
            ks, span, n = nsys_trace.read_kernels(os.path.join(ROOT, f"h200/results/s8d_nsys/s8d_T{T}_cuda_gpu_trace.csv"))
            block = re.search(rf"== T{T}: .*?\n(.*?)\nT{T} span first start -> last end: ([\d.]+) us", txt, re.S)
            exposed = [float(l.split("|")[5]) for l in block.group(1).splitlines()[1:]]
            self.assertEqual(len(exposed), len(ks))
            for e, k in zip(exposed, ks):
                self.assertAlmostEqual(e, k.excl_a_us, delta=0.02, msg=f"T{T} {k.name[:30]}")
            self.assertAlmostEqual(float(block.group(2)), span, delta=0.02)

    def test_matches_d0_chain_dense_excess(self):
        """both credit rules reproduce dev/research/d0_2026-10-30/d0_chain.py's 'excess by group ... dense A / B' at T1 / T8 / T16"""
        out = subprocess.run([sys.executable, os.path.join(ROOT, "dev/research/d0_2026-10-30/d0_chain.py"),
                              os.path.join(ROOT, "h200/results/s8d_nsys"), os.path.join(ROOT, "h200/results/s8d_ncu/table_met.csv")],
                             capture_output=True, text=True, cwd=ROOT).stdout
        want = {int(m.group(1)): (float(m.group(2)), float(m.group(3))) for m in
                re.finditer(r"== T(\d+):.*?dense ([\-\d.]+) / ([\-\d.]+)", out, re.S)}
        cfg, ctx, rows, totals, checks = built(os.path.join(PKG, "configs", "sample_stack8d.json"))
        for T, (wa, wb) in want.items():
            if T not in (1, 8, 16):
                continue
            ga = gb = 0.0
            for r in rows:
                if r["op_type"] == "kernel" and r["role"] in ("qkv", "o", "pooler", "unpooler") and re.search(r"load=%s( |$)" % {1: "decode 1", 8: "verify 1", 16: "decode 16"}[T], r["shape"]):
                    fl = r["floor_nominal_us"]
                    ga += r["excl_rule_a_us"] - fl
                    gb += r["excl_rule_b_us"] - fl
            # D0 floors: pooler bytes WITHOUT the router fold (router is a separate 8 MB in the reference, folded here),
            # so allow the router's floor (1.75 us) in the pooler row
            self.assertAlmostEqual(ga + 1.7476, wa, delta=0.15, msg=f"T{T} rule A")
            self.assertAlmostEqual(gb + 1.7476, wb, delta=0.15, msg=f"T{T} rule B")


class Achievable(unittest.TestCase):
    def test_curve_points_and_monotone(self):
        for mb, tb in F.BW_CURVE_MB_TBPS:
            self.assertAlmostEqual(F.achievable_bw(mb * 1e6) / 1e12, tb, places=9)
        prev = 0
        for mb in (0.1, 4, 8, 12.6, 20, 28.5, 40, 61, 100, 200, 600, 5000):
            bw = F.achievable_bw(mb * 1e6)
            self.assertGreaterEqual(bw, prev)
            prev = bw

    def test_floor_ach_never_below_nominal_for_bytes(self):
        f = F.make_floor(37.7e6, 1e9)
        self.assertGreater(f.floor_us_ach, f.floor_us_nom)
        self.assertEqual(f.bind_nom, "bytes")


class Readers(unittest.TestCase):
    def test_judge_profile_parse(self):
        rep = ("kernel   GPU time  share  calls\nvoid sk2_kernel<1, 8, 4, 1, 8, 1, 6, true, false, 2, 1, _...      19.5 µs  23.0%      1\n"
               "_boundary1      4.4 µs   5.2%      1\n... 2 more\ntotal   84.8 µs\nGPU busy (kernels overlap: PDL or streams) 153.0 µs\n")
        ks, busy, hidden = judge_profile.parse_report(rep)
        self.assertEqual([(k[1], k[2]) for k in ks], [(19.5, 1), (4.4, 1)])
        self.assertEqual((busy, hidden), (153.0, 2))

    def test_nsys_reader_synthetic(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "t.csv")
            with open(p, "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["Start (ns)", "Duration (ns)", "GrdX", "Name"])
                t = 0
                for rep in range(3):
                    w.writerow([t, 100, 1, "_replica_flush"]); t += 1000
                    w.writerow([t, 10_000, 4, "kA"]); w.writerow([t + 9_000, 10_000, 4, "kB"]); t += 30_000
            ks, span, n = nsys_trace.read_kernels(p)
            self.assertEqual((n, len(ks)), (3, 2))
            self.assertAlmostEqual(ks[0].excl_a_us, 10.0)
            self.assertAlmostEqual(ks[1].excl_a_us, 9.0)       # 1 us credited to the predecessor
            self.assertAlmostEqual(ks[1].excl_b_us, 10.0)
            self.assertAlmostEqual(span, 19.0)

    def test_smi_reader_on_c7(self):
        d = smi.read(os.path.join(ROOT, "h200/results/c7_ncu_clock/clk_time.csv"))
        self.assertGreater(d["n"], 100)

    def test_c7_event(self):
        d = event_timing.read_c7_summary(os.path.join(ROOT, "h200/results/c7_ncu_clock/summary.txt"))
        self.assertAlmostEqual(d["median_us"], 69.92)

    def test_generic_formats_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            ph = os.path.join(d, "ph.json")
            Path(ph).write_text(json.dumps({"format": "tt-phases-v1", "candidate": "x", "problem": "moe_w4a16", "source": "unit",
                       "shapes": [{"case": {"bs": 8, "sharding": "ep8"}, "kernel_role": "moe", "kernel_clean_us": 40.0,
                                   "phases": [{"phase": "A", "us": 20.0, "floor_frac": {"bytes": 0.5, "flops": 0.5}}]}]}))
            obs = stamps.read_generic(ph)
            self.assertEqual((obs[0].phase, obs[0].us, obs[0].method), ("A", 20.0, "stamps"))
            cl = os.path.join(d, "cl.json")
            Path(cl).write_text(json.dumps({"format": "wrong"}))
            with self.assertRaises(ValueError):
                event_timing.read_clean_json(cl)

    def test_sass_classifier(self):
        self.assertTrue(ncu_sass.classify("      HGMMA.64x64x16.F32.BF16 R0, gdesc[UR4]").startswith("mma"))
        self.assertTrue(ncu_sass.classify("  @!P0 BAR.SYNC.DEFER_BLOCKING 0x1").startswith("barrier"))
        self.assertTrue(ncu_sass.classify("UTMALDG.2D [UR4], [UR6]").startswith("global load"))
        self.assertTrue(ncu_sass.classify("FFMA R1, R2, R3, R4").startswith("dequant"))


class Roles(unittest.TestCase):
    def test_no_unmapped_kernel_in_any_sample(self):
        for c in CFGS:
            cfg, ctx, rows, totals, checks = built(c)
            bad = [r["kernel"] for r in rows if r["role"] == "unmapped"]
            self.assertEqual(bad, [], msg=cfg["table"])

    def test_sk2_d32_pooler_unpooler(self):
        """graph order at T=32 (stack10 / v2bw4 nsys, d32s / d32f): qkv, attn, o, _boundary1, sk2<..2,5> = POOLER, router, _route_split, MoE, sk2<4,..,3> = UNPOOLER
        (source: bfp_SK2_PICK (pooler, 32) = pooler32_r144 NT=2, (unpooler, 32) = unpooler32_r144 NT=4)"""
        from tt.roles import SK2_ROLE
        self.assertEqual(SK2_ROLE[(2, 32, 2, 2, 2, 2, 5)], "pooler")
        self.assertEqual(SK2_ROLE[(2, 32, 4, 2, 2, 2, 3)], "unpooler")


class TableRules(unittest.TestCase):
    def test_verdict_threshold(self):
        v, g, p = table._verdict(10.4, 10.0, 100.0, "nom")
        self.assertTrue(v.startswith("optimal"))
        v, g, p = table._verdict(10.6, 10.0, 100.0, "nom")
        self.assertTrue(v.startswith("time to gain"))
        self.assertAlmostEqual(g, 0.6)
        self.assertAlmostEqual(p, 0.6)
        v, g, p = table._verdict(3.0, 0.0, 30.0, "nom")
        self.assertAlmostEqual(g, 3.0)     # floor 0 -> whole time

    def test_free_text_columns_empty_everywhere(self):
        for c in CFGS:
            cfg, ctx, rows, totals, checks = built(c)
            for r in rows:
                for col in table.FREE_TEXT:
                    self.assertEqual(r[col], "")

    def test_share_only_rows_have_no_gain(self):
        seen = 0
        for c in CFGS:
            cfg, ctx, rows, totals, checks = built(c)
            for r in rows:
                if r["phase_split_pass"].startswith("ncu_share"):
                    seen += 1
                    self.assertEqual(r["gain_nominal_us"], table.NA_SHARE)
                    self.assertEqual(r["gain_achievable_us"], table.NA_SHARE)
                    self.assertEqual(r["verdict_nominal"], table.NA_SHARE)
                    self.assertEqual(r["clean_us"], "")                  # a share is not a time
                    self.assertNotEqual(r["phase_share_pct"], "")
        self.assertGreater(seen, 20)

    def test_stamp_rows_have_gain(self):
        cfg, ctx, rows, totals, checks = built(os.path.join(PKG, "configs", "sample_moe_c1b.json"))
        st = [r for r in rows if r["op_type"] == "phase"]
        self.assertGreater(len(st), 10)
        for r in st:
            self.assertIsInstance(r["gain_nominal_us"], float)
            self.assertIn("stamps", r["phase_split_pass"])

    def test_sorted_by_gain(self):
        for c in CFGS:
            cfg, ctx, rows, totals, checks = built(c)
            g = [r["gain_nominal_us"] for r in rows if isinstance(r["gain_nominal_us"], float)]
            self.assertEqual(g, sorted(g, reverse=True), msg=cfg["table"])
            firstna = next((i for i, r in enumerate(rows) if not isinstance(r["gain_nominal_us"], float)), len(rows))
            self.assertTrue(all(isinstance(r["gain_nominal_us"], float) for r in rows[:firstna]))
            self.assertTrue(all(not isinstance(r["gain_nominal_us"], float) for r in rows[firstna:]))

    def test_every_number_cites_a_source(self):
        for c in CFGS:
            cfg, ctx, rows, totals, checks = built(c)
            for r in rows:
                if r["op_type"] in ("kernel", "gap", "group", "phase"):
                    self.assertTrue(r["clean_source"] and r["clean_pass"], msg=r["row_id"])
                if r["op_type"] == "phase":
                    self.assertTrue(r["phase_split_source"] and r["phase_split_pass"], msg=r["row_id"])

    def test_time_moved_flag_matches_rules(self):
        cfg, ctx, rows, totals, checks = built(os.path.join(PKG, "configs", "sample_stack8d.json"))
        for r in rows:
            if r["op_type"] == "kernel":
                a, b = r["excl_rule_a_us"], r["excl_rule_b_us"]
                want = abs(a - b) > 0.10 * max(a, b) and abs(a - b) > 0.05
                self.assertEqual(r["time_moved"] == "YES", want, msg=r["row_id"])
        self.assertTrue(any(r["time_moved"] == "YES" for r in rows))

    def test_stack8d_nsys_vs_event_t1(self):
        cfg, ctx, rows, totals, checks = built(os.path.join(PKG, "configs", "sample_stack8d.json"))
        t1 = next(t for t in totals if "load=decode 1" in t["shape"] and "layer=sliding" in t["shape"])
        self.assertIn("69.92", t1["time_moved_detail"])
        self.assertIn("OK (<= 3%)", t1["time_moved_detail"])


class Grouping(unittest.TestCase):
    def test_agent_table_structure(self):
        cfg, ctx, rows, totals, checks = built(os.path.join(PKG, "configs", "sample_stack8d.json"))
        agent, labels = grouping.agent_table(rows)
        groups = [a for a in agent if a["row_kind"] == "GROUP"]
        keys = {(a["op_type"], a["role"], a["phase"]) for a in groups}
        self.assertEqual(len(keys), len(groups))
        self.assertLess(len(agent), len(rows))
        # top-10 by µs to gain are each present as an own row
        top = sorted((r for r in rows if isinstance(r["gain_nominal_us"], float)), key=lambda r: -r["gain_nominal_us"])[:10]
        own = [a for a in agent if a["row_kind"] == "SHAPE"]
        for t in top:
            self.assertTrue(any(o["shape"] == t["shape"] and o["role"] == t["role"] and o["phase"] == t["phase"] and o["op_type"] == t["op_type"]
                                for o in own), msg=t["row_id"])
        for o in own:
            self.assertTrue(o["own_row_reason"])
        for a in agent:
            for col in table.FREE_TEXT:
                self.assertEqual(a[col], "")

    def test_own_row_rules(self):
        mk = lambda lab, ratio, bind, moved="no", gain=1.0, rid=None: dict(
            problem="p", candidate="c", op_type="kernel", role="r", phase="", _label=lab, shape=lab, clean_us=1.0, floor_nominal_us=1.0,
            excess_ratio_nominal=ratio, gain_nominal_us=gain, binding_nominal=bind, time_moved=moved, time_moved_detail="", clean_source="s",
            phase_split_source="", clean_pass="x", row_id=rid or lab)
        rows = [mk("a", 1.1, "bytes"), mk("b", 1.2, "bytes"), mk("c", 1.3, "bytes"), mk("d", 3.5, "bytes"), mk("e", 1.2, "flops"),
                mk("f", 1.2, "bytes", moved="YES")] + [mk(f"z{i}", 1.1, "bytes", gain=0.0) for i in range(12)]
        agent, _ = grouping.agent_table(rows, top_n=1)
        reasons = {a["shape"]: a["own_row_reason"] for a in agent if a["row_kind"] == "SHAPE"}
        self.assertIn("excess ratio", reasons["d"])
        self.assertIn("binding floor changes", reasons["e"])
        self.assertIn("time-moved", reasons["f"])
        self.assertIn("top-1", reasons["d"] + reasons.get("a", ""))      # exactly one row is the top-1 by gain (ties: first)
        self.assertNotIn("b", reasons)


class CliOutputs(unittest.TestCase):
    def test_cli_writes_files(self):
        with tempfile.TemporaryDirectory() as d:
            rc = build_table.main(["--config", os.path.join(PKG, "configs", "sample_moe_c1b.json"), "--out", d])
            self.assertEqual(rc, 0)
            for suffix in ("numeric.csv", "numeric.md", "agent.csv", "agent.md", "shape_totals.csv", "checks.json"):
                self.assertTrue(os.path.exists(os.path.join(d, f"moe_c1b_phases_{suffix}")), suffix)
            hdr = next(csv.reader(Path(os.path.join(d, "moe_c1b_phases_numeric.csv")).read_text().splitlines()))
            for col in ("why_lost", "needed", "how_to_cut", "floor_nominal_us", "floor_achievable_us", "binding_nominal", "time_moved",
                        "clean_source", "clean_pass", "phase_split_source", "gain_nominal_us"):
                self.assertIn(col, hdr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
