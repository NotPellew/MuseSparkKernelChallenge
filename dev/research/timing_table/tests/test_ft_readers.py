"""Tests of the window-B readers (FT-2 / ft_phase / FT-1 P1): `tt/readers/ft.py` + the `ft_clean`, `ft_nsys`, `ft_phase`, `ft1_clean` input kinds.

REAL data: tests/fixtures/ft2_bf16_local = the files of a LOCAL FT-2 bf16 run (RTX 5070 Ti sm_120, 8 reps; formats are the real ones,
routes and times are not H200's).  SYNTHETIC data (labelled in each test): the phase CSV (tests/make_phase_fixture.py: real
phase_report.py path on synthetic SASS), an FT-1 time_main.json, a prefill/decode FT-2 job built from the real board judge profiles.
Run:  python3 -W error::ResourceWarning -m unittest discover -s dev/research/timing_table/tests"""
import copy
import csv
import json
import os
from pathlib import Path
import random
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
sys.path.insert(0, PKG)

import build_table                      # noqa: E402
from tt import inputs, pdl, table       # noqa: E402
from tt.model import KernelObs          # noqa: E402
from tt.readers import ft, judge_profile, smi   # noqa: E402
from tt.roles import case_from_judge, case_from_label, parse_label, role_of, shape_id   # noqa: E402

ROOT = build_table.ROOT
FIX = os.path.join(HERE, "fixtures", "ft2_bf16_local")
PHFIX = os.path.join(HERE, "fixtures", "ft_phase_synth")
SPEC = os.path.join(ROOT, "h200", "spec", "ft_phase")
CFG_FT2 = os.path.join(PKG, "configs", "sample_ft2_bf16_local.json")
CFG_PH = os.path.join(PKG, "configs", "sample_ft_phase_bf16_synth.json")
PROBLEMS = ("decode_layer", "prefill_layer", "attention_decode", "moe_w4a16", "bf16_proj")
N_SCORED = {"decode_layer": 12, "prefill_layer": 8, "attention_decode": 12, "moe_w4a16": 6, "bf16_proj": 30}
BOARD_PROFILE = {   # h200/BOARD.json "profile" (the live board runs), per problem
    "bf16_proj": "dev/r13_hybrid/profiles/cand_r13_hybrid_frozen.9217ec59230544c6.json",
    "attention_decode": "problems/attention_decode/rebase/profiles/cand_vj_hard3.73302b07de254974.json",
    "moe_w4a16": "problems/moe_w4a16/unitready/profiles/cand_push_c1b.484c98915dbc4045.json",
    "decode_layer": "problems/decode_layer/np2rr_v2b/profiles/cand_v2bw4.72eeacf87bc548ee.json",
    "prefill_layer": "problems/prefill_layer/rebase/profiles/cand_vj_hard2b.7ea4a2e9681a419c.json",
}


def csv_rows(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def build(cfg_path):
    cfg = json.loads(Path(cfg_path).read_text())
    return (cfg,) + build_table.build(cfg, ROOT)


class CaseMapping(unittest.TestCase):
    """FT shape labels (`replica_core.case_label`) -> build_table cases, for every scored shape of the five problems."""

    def test_parse_label_examples(self):
        c = parse_label("batch=1 ctx=80000 dist=soft layer=sliding load=decode 1 page=1")
        self.assertEqual(c, dict(batch=1, ctx=80000, dist="soft", layer="sliding", load="decode 1", page=1))
        c = parse_label("batch=16 ctx=80000 dist=soft layer=full load=verify 16 page=1 q_len=8 spread=agentic")
        self.assertEqual((c["load"], c["q_len"], c["spread"]), ("verify 16", 8, "agentic"))
        self.assertEqual(case_from_label("bf16_proj", "layer=qkv_gate load=decode 1 m=1"), dict(m=1, layer="qkv_gate", load="decode 1"))
        with self.assertRaises(ValueError):
            case_from_label("moe_w4a16", "layer=o load=decode 1")

    def test_every_task_row_maps_to_a_unique_shape_and_agrees_with_the_judge_profile(self):
        for prob in PROBLEMS:
            tc = ft.task_cases(ROOT, prob)
            self.assertEqual(len(tc), N_SCORED[prob], prob)
            ids = [shape_id(t["case"]) for t in tc]
            self.assertEqual(len(set(ids)), len(ids), f"{prob}: shape ids not unique")
            for t in tc:       # the label the FT drivers write parses back to the same case
                self.assertEqual(case_from_label(prob, t["label"]), t["case"], t["label"])
            _, shapes = judge_profile.read(os.path.join(ROOT, BOARD_PROFILE[prob]))
            judge_ids = {shape_id(case_from_judge(prob, s["case"])) for s in shapes}
            self.assertEqual(set(ids), judge_ids, f"{prob}: FT shape ids != the board profile's shape ids (sol_key / weights would not match)")

    def test_task_floor_column_equals_the_reference_floor(self):
        """TASK.md prints the floor to 0.1 us; build_table's own floor from reference.py must agree within the print rounding."""
        from tt import floors as F
        for prob in ("bf16_proj", "attention_decode"):      # no hidden router terms: the formula is exact
            for t in ft.task_cases(ROOT, prob):
                f = F.shape_floors(prob, t["case"])
                self.assertAlmostEqual(f.sol_ns / 1e3, t["task_floor_us"], delta=0.06 + 0.001 * t["task_floor_us"], msg=t["label"])


class FtClean(unittest.TestCase):
    def test_p1_equals_ft2_report_totals(self):
        rows = ft.read_p1(FIX, "bf16_proj")
        self.assertEqual(len(rows), 30)
        table_rows = {int(r["idx"]): r for r in csv_rows(os.path.join(FIX, "ft2_bf16_table.csv")) if r["kind"] == "total"}
        aa = {int(r["index"]): float(r["delta_pct"]) for r in csv_rows(os.path.join(FIX, "aa.csv"))}
        for i, r in rows.items():
            self.assertAlmostEqual(r["clean_us"], float(table_rows[i]["clean_us"]), delta=0.0006, msg=r["label"])   # ft2_report prints 3 decimals
            self.assertAlmostEqual(r["aa_pct"], aa[i], delta=1e-3)
            self.assertAlmostEqual(r["overhead_us"], 4.06)      # local overhead_ns = 0 -> the judge median, as ft2_report does
            self.assertIn("unusable", r["overhead_note"])

    def test_measured_overhead_is_used_when_positive(self):
        with tempfile.TemporaryDirectory() as td:
            rec = dict(index=0, label="layer=o load=decode 1 m=1", weight=62, load="decode 1", n=3, p10_us=20.0, p50_us=22.0, p90_us=23.0,
                       min_us=20.0, runs_us=[20, 22, 23], task_floor_us=3.5, ref_floor_us=3.499, component_floor_us=None, route="x", overhead_ns=3500.0)
            Path(td, "time_A.jsonl").write_text(json.dumps(rec) + "\n")
            r = ft.read_p1(td, "bf16_proj", pair=None)[0]
            self.assertAlmostEqual(r["clean_us"], 22.0 - 3.5)
            self.assertEqual(r["overhead_note"], "measured")
            self.assertIsNone(r["aa_pct"])

    def test_smi_reader_agrees_with_ftlib_busy_summary(self):
        for f in ("smi_p1A.csv", "smi_p1B.csv"):
            d = smi.read(os.path.join(FIX, f), min_util=ft.SMI_BUSY_UTIL)
            self.assertEqual(d["n_busy"], 5)
            self.assertEqual(d["busy_sm_mhz_median"], 2820.0)
            self.assertEqual(d["sw_power_cap_frac"], 0.0)
            self.assertGreater(smi.read(os.path.join(FIX, f))["n_busy"], d["n_busy"])      # the c7 reader (util > 0) counts the ramp too
            try:
                sys.path.insert(0, SPEC)
                import ftlib
            except Exception:       # noqa: BLE001
                continue
            s = ftlib.smi_summary(Path(FIX, f))
            self.assertEqual((s["n_busy"], s["sm_mhz_med"], s["sw_power_cap_frac"]), (d["n_busy"], d["busy_sm_mhz_median"], d["sw_power_cap_frac"]))


class FtNsys(unittest.TestCase):
    def test_kernels_gaps_spans_copied_exactly(self):
        res = ft.read_nsys(FIX, "bf16_proj")
        self.assertEqual(len(res), 30)
        krows = csv_rows(os.path.join(FIX, "kernels_n.csv"))
        self.assertEqual(sum(len(r["kernels"]) for r in res.values()), len(krows))
        for r in krows:
            k = res[int(r["shape_idx"])]["kernels"][int(r["ordinal"])]
            self.assertEqual((k.name, k.pos, k.dur_us, k.excl_a_us, k.excl_b_us, k.overlap_us),
                             (r["kernel"], int(r["ordinal"]), float(r["dur_us"]), float(r["excl_us"]), float(r["exclb_us"]), float(r["overlap_us"])))
        # gap_n row (shape 14: 0.192 us between the fill kernel [0] and the GEMM [1]) lands on the kernel AFTER it
        self.assertEqual(res[14]["kernels"][1].gap_before_us, 0.192)
        self.assertEqual(res[14]["kernels"][0].gap_before_us, 0.0)
        for s in csv_rows(os.path.join(FIX, "shapes_n.csv")):
            self.assertEqual(res[int(s["shape_idx"])]["span_us"], float(s["span_us"]))
            self.assertEqual(res[int(s["shape_idx"])]["n"], int(s["n"]))

    def test_missing_rule_b_column_is_an_error(self):
        with tempfile.TemporaryDirectory() as td:
            for f in ("shapes_n.csv", "gaps_n.csv"):
                Path(td, f).write_text(Path(FIX, f).read_text())
            rows = csv_rows(os.path.join(FIX, "kernels_n.csv"))
            with open(os.path.join(td, "kernels_n.csv"), "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=[k for k in rows[0] if k != "exclb_us"])
                w.writeheader()
                for r in rows:
                    w.writerow({k: v for k, v in r.items() if k != "exclb_us"})
            with self.assertRaises(ValueError):
                ft.read_nsys(td, "bf16_proj")

    def test_failed_shape_is_skipped_with_a_log_line(self):
        with tempfile.TemporaryDirectory() as td:
            for f in ("time_A.jsonl", "time_B.jsonl", "kernels_n.csv", "gaps_n.csv"):
                Path(td, f).write_text(Path(FIX, f).read_text())
            sh = csv_rows(os.path.join(FIX, "shapes_n.csv"))
            sh[3].update(n="0", n_odd="0", n_kernels="0", span_us="", span_p10="", span_p90="", head_us="")
            with open(os.path.join(td, "shapes_n.csv"), "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(sh[0]))
                w.writeheader()
                w.writerows(sh)
            ctx = inputs.load_config(dict(problem="bf16_proj", candidate="t", inputs=[dict(kind="ft_nsys", dir=td)]), "/")
            self.assertEqual(len(ctx.shapes), 29)
            self.assertTrue(any("failed in the driver" in x for x in ctx.log))

    def test_rule_a_b_of_ftlib_equal_the_d0_chain_rules_on_chains(self):
        """The FT columns excl_us / exclb_us (ftlib.analyse_replay) vs build_table's pdl.attribute (= d0_chain.py) on PDL CHAINS
        (each kernel overlaps only its predecessor / has gaps).  A kernel CONTAINED in another is where they differ: pdl.attribute
        gives it a negative exclusive time, ftlib gives 0; ft_nsys therefore copies the FT columns instead of recomputing."""
        sys.path.insert(0, SPEC)
        try:
            import ftlib
        except Exception:       # noqa: BLE001
            self.skipTest("h200/spec/ft_phase/ftlib.py not importable")
        rnd = random.Random(7)
        for _ in range(200):
            t, ks = 0.0, []
            for i in range(rnd.randint(1, 6)):
                start = t + rnd.choice([-3000.0, -500.0, 0.0, 400.0, 2500.0]) if ks else 0.0
                start = max(start, ks[-1]["start"] + 1.0) if ks else start
                end = max(start + rnd.uniform(500, 9000), (ks[-1]["end"] + 1.0) if ks else 0.0)    # chain: ends in order
                ks.append(dict(start=start, end=end, dur=end - start, name=f"k{i}"))
                t = end
            a = ftlib.analyse_replay(ks)
            p = pdl.attribute([(k["start"], k["end"]) for k in ks])
            for i in range(len(ks)):
                self.assertAlmostEqual(a["excl_ns"][i] / 1e3, p["a"][i], places=6)
                self.assertAlmostEqual(a["exclb_ns"][i] / 1e3, p["b"][i], places=6)
        nested = [dict(start=0.0, end=20000.0, dur=20000.0, name="outer"), dict(start=5000.0, end=10000.0, dur=5000.0, name="inner")]
        self.assertEqual(ftlib.analyse_replay(nested)["excl_ns"], [20000.0, 0.0])
        self.assertLess(pdl.attribute([(0.0, 20000.0), (5000.0, 10000.0)])["a"][1], 0)


class Floors(unittest.TestCase):
    """build_table computes ALL floors itself; the FT-2 file's floor_sol_us is only compared."""

    @classmethod
    def setUpClass(cls):
        cls.cfg, cls.ctx, cls.rows, cls.totals, cls.checks = build(CFG_FT2)

    def test_floors_agree_with_ft2_floor_sol_us_within_1pct(self):
        ft_tot = {int(r["idx"]): r for r in csv_rows(os.path.join(FIX, "ft2_bf16_table.csv")) if r["kind"] == "total"}
        tot = {t["shape"]: t for t in self.totals}
        rel = {}
        for i, r in ft_tot.items():
            sid = shape_id(case_from_label("bf16_proj", r["shape"]))
            a, b = float(r["floor_sol_us"]), float(tot[sid]["floor_nominal_us"])
            rel[sid] = (a - b) / b
            # FT-2 prints TASK.md's one-decimal floor: allow 1 % + the 0.06 us print rounding (its own G1 tolerance)
            self.assertLessEqual(abs(a - b), 0.01 * b + 0.06, sid)
        # FINDING (documented in HANDOFF): 6 of 30 shapes exceed 1 % RELATIVE, all of them floors <= 3.6 us, all within the 0.05 us print rounding
        over = [s for s, d in rel.items() if abs(d) > 0.01]
        self.assertTrue(all(abs(rel[s]) < 0.03 for s in over))

    def test_floors_equal_ft2_ref_floor_exactly(self):
        """The exact formula value FT-2 stores (`ref_floor_us`, reference.speed_of_light_ns) = build_table's floor to 1e-6."""
        tot = {t["shape"]: t for t in self.totals}
        for i, r in ft.read_p1(FIX, "bf16_proj").items():
            self.assertAlmostEqual(float(tot[shape_id(r["case"])]["floor_nominal_us"]), r["ref_floor_us"], delta=1e-6 * r["ref_floor_us"], msg=r["label"])

    def test_main_kernel_floor_equals_ft2_main_row(self):
        main = {int(r["idx"]): r for r in csv_rows(os.path.join(FIX, "ft2_bf16_table.csv")) if r["kind"] == "busy" and r["floor_sol_us"]}
        by_shape = {}
        for r in self.rows:
            if r["op_type"] == "kernel" and r["role"] == "proj":
                by_shape.setdefault(r["shape"], []).append(r)
        self.assertEqual(len(main), 30)
        for i, m in main.items():
            sid = shape_id(case_from_label("bf16_proj", m["shape"]))
            ks = by_shape[sid]
            self.assertEqual(len(ks), 1, f"{sid}: expected exactly one proj (GEMM) kernel, got {len(ks)}")
            self.assertAlmostEqual(ks[0]["floor_nominal_us"], float(m["floor_sol_us"]), delta=0.01 * ks[0]["floor_nominal_us"] + 0.06)

    def test_floor_sum_over_kernels_is_the_reference_bound(self):
        for sid, chk in self.checks.items():
            self.assertAlmostEqual(max(chk["sum_bytes"] / 4.8e12, chk["sum_flops"] / 989e12) * 1e9 / chk["sol_ns"], 1.0, delta=1e-9, msg=sid)
            self.assertEqual(chk["coverage_missing"], [])

    def test_clean_event_and_nsys_check_in_the_totals(self):
        det = {t["shape"]: t["time_moved_detail"] for t in self.totals}
        self.assertIn("clean event median 53.14 us", det["m=1 layer=qkv_gate load=decode 1"])
        self.assertIn("-> OK (<= 3%)", det["m=1 layer=qkv_gate load=decode 1"])
        self.assertIn("SPLIT DISTORTED", det["m=1 layer=o load=decode 1"])          # FT-2's own G2 says the same (checks.txt, 15.1 %)
        g2 = {line.split()[3].rstrip(":") for line in Path(FIX, "checks.txt").read_text().splitlines() if line.startswith("G2 FAIL")}
        mine = {i for i, r in ft.read_p1(FIX, "bf16_proj").items() if "SPLIT DISTORTED" in det[shape_id(r["case"])]}
        self.assertEqual({str(i) for i in mine}, g2)
        self.assertIn("smi busy-only SM clock median 2820.0 MHz", det["m=1 layer=o load=decode 1"])


class Roles(unittest.TestCase):
    def test_bf16_fixture_has_no_unmapped_kernel_and_aux_is_the_zero_fill(self):
        cfg, ctx, rows, totals, checks = build(CFG_FT2)
        self.assertEqual(table.unmapped_kernels(rows), [])
        aux = {r["kernel"] for r in rows if r["role"] == "aux"}
        self.assertTrue(any("rk_zero" in k for k in aux) and any("memset" in k for k in aux) and any("vectorized_el" in k for k in aux), aux)
        for r in rows:
            if r["op_type"] == "kernel" and r["role"] == "aux":
                self.assertEqual(r["floor_nominal_us"], 0)
                self.assertIn("aux node", r["floor_note"])
                self.assertEqual(r["floor_kind"], "none")
        gemm = {r["kernel"] for r in rows if r["role"] == "proj"}
        self.assertTrue(any("_skinny_kernel" in k for k in gemm) and any("_tmap_kernel" in k for k in gemm))   # _tmap_kernel is the GEMM, not aux

    def test_board_profile_kernels_map_to_a_role(self):
        """The kernels of the five live board runs (judge profiles = the top kernels per shape; H200 names): none unmapped."""
        for prob in PROBLEMS:
            _, shapes = judge_profile.read(os.path.join(ROOT, BOARD_PROFILE[prob]))
            for s in shapes:
                for k in s["kernels"]:
                    name = k["name"] if isinstance(k, dict) else k[0]
                    self.assertNotEqual(role_of(name, prob)[0], "unmapped", f"{prob}: {name[:80]}")

    def test_memset_node_is_aux_in_every_problem(self):
        for prob in PROBLEMS:
            self.assertEqual(role_of("[CUDA memset]", prob)[0], "aux")
            self.assertEqual(role_of("[CUDA memcpy HtoD]", prob)[0], "aux")


def ft2_job_from_profile(td, prob, shapes_with_cases, per_shape_kernels):
    """SYNTHETIC FT-2-format job dir (time_A/B.jsonl, kernels_n/gaps_n/shapes_n.csv) whose kernels are the REAL kernel names of a board
    judge profile (profiler times, serial chain: excl = dur)."""
    td = Path(td)
    tc = ft.task_cases(ROOT, prob)
    with open(td / "kernels_n.csv", "w", newline="") as fk, open(td / "shapes_n.csv", "w", newline="") as fs, open(td / "gaps_n.csv", "w", newline="") as fg:
        wk, ws, wg = csv.writer(fk), csv.writer(fs), csv.writer(fg)
        wk.writerow(["shape_idx", "shape", "weight", "ordinal", "kernel", "dur_us", "dur_p10", "dur_p90", "excl_us", "overlap_us", "start_us", "exclb_us"])
        ws.writerow(["shape_idx", "shape", "weight", "n", "n_odd", "n_kernels", "span_us", "span_p10", "span_p90", "head_us"])
        wg.writerow(["shape_idx", "shape", "before_ordinal", "after_ordinal", "before", "after", "gap_us", "n_present"])
        lines = []
        for t in tc:
            ks = per_shape_kernels[shape_id(t["case"])]
            ws.writerow([t["idx"], t["label"], t["weight"], 25, 0, len(ks), f"{sum(u for _, u in ks):.3f}", 0, 0, 2.3])
            tcur = 0.0
            for o, (name, us) in enumerate(ks):
                wk.writerow([t["idx"], t["label"], t["weight"], o, name, us, us, us, us, 0.0, f"{tcur:.3f}", us])
                tcur += us
            lines.append(json.dumps(dict(index=t["idx"], label=t["label"], weight=t["weight"], load=t["load"], n=30, p10_us=sum(u for _, u in ks),
                                         p50_us=sum(u for _, u in ks) + 4.06, p90_us=sum(u for _, u in ks) + 5, min_us=1, runs_us=[],
                                         task_floor_us=t["task_floor_us"], ref_floor_us=None, component_floor_us=None, route=None, overhead_ns=4060.0)))
    (td / "time_A.jsonl").write_text("\n".join(lines) + "\n")
    (td / "time_B.jsonl").write_text("\n".join(lines) + "\n")


class SyntheticBoardJobs(unittest.TestCase):
    """FT-2 / ft_phase-format jobs built from the real board profiles (SYNTHETIC times, REAL kernel names): the full config -> table path
    for prefill (FT-2), decode, attention and MoE (ft_phase nsys pass) must run end to end, with floors from reference.py."""

    def _run(self, prob, router_folded=None, extra=None):
        _, shapes = judge_profile.read(os.path.join(ROOT, BOARD_PROFILE[prob]))
        per = {}
        for s in shapes:
            sid = shape_id(case_from_judge(prob, s["case"]))
            per[sid] = [(k["name"] if isinstance(k, dict) else k[0], round((k["us"] if isinstance(k, dict) else k[1]) or 1.0, 3)) for k in s["kernels"]]
        with tempfile.TemporaryDirectory() as td:
            ft2_job_from_profile(td, prob, shapes, per)
            cfg = dict(table="t", problem=prob, candidate="synthetic from the board profile",
                       inputs=[dict(kind="ft_clean", dir=td), dict(kind="ft_nsys", dir=td), dict(kind="judge_profile", path=BOARD_PROFILE[prob], sol_only=True)])
            if router_folded is not None:
                cfg["router_folded_into_pooler"] = router_folded
            return build_table.build(cfg, ROOT)

    def test_moe(self):
        ctx, rows, totals, checks = self._run("moe_w4a16")
        self.assertEqual(len(ctx.shapes), 6)
        self.assertEqual(table.unmapped_kernels(rows), [])
        for sid, chk in checks.items():
            self.assertAlmostEqual(max(chk["sum_bytes"] / 4.8e12, chk["sum_flops"] / 989e12) * 1e9 / chk["sol_ns"], 1.0, delta=1e-6, msg=sid)

    def test_attention(self):
        ctx, rows, totals, checks = self._run("attention_decode")
        self.assertEqual(len(ctx.shapes), 12)
        self.assertEqual(table.unmapped_kernels(rows), [])
        for sid, chk in checks.items():
            self.assertAlmostEqual(max(chk["sum_bytes"] / 4.8e12, chk["sum_flops"] / 989e12) * 1e9 / chk["sol_ns"], 1.0, delta=1e-6, msg=sid)

    def test_prefill(self):
        ctx, rows, totals, checks = self._run("prefill_layer", router_folded=False)
        self.assertEqual(len(ctx.shapes), 8)
        self.assertEqual(table.unmapped_kernels(rows), [])
        for sid, chk in checks.items():
            self.assertAlmostEqual(max(chk["sum_bytes"] / 4.8e12, chk["sum_flops"] / 989e12) * 1e9 / chk["sol_ns"], 1.0, delta=0.01, msg=sid)
            self.assertEqual(chk["coverage_missing"], [], sid)

    def test_decode_needs_the_explicit_router_flag(self):
        with self.assertRaises(table.ConfigError):
            self._run("decode_layer")


class FtPhase(unittest.TestCase):
    """SYNTHETIC SASS (tests/make_phase_fixture.py) through the REAL phase_report.py path; REAL kernel names / clean times."""

    @classmethod
    def setUpClass(cls):
        cls.path = os.path.join(PHFIX, "phase_bf16_c0.csv")
        cls.nsys = ft.read_nsys(FIX, "bf16_proj")

    def test_blocks_align_to_the_right_nsys_kernels(self):
        blocks = ft.read_phase_csvs([self.path])
        self.assertEqual(len(blocks), 3)
        lab14 = next(l for l in blocks if "m=32" in l and "router" in l)
        bl = blocks[lab14]
        k = next(r for r in self.nsys.values() if r["label"] == lab14)["kernels"]
        al = ft.align_blocks(bl, k)
        self.assertEqual([x[0].pos for x in al], [0, 1])               # fill kernel, GEMM
        self.assertEqual({x[1] for x in al}, {"name+time"})
        lab20 = next(l for l in blocks if "m=128" in l)
        k20 = next(r for r in self.nsys.values() if r["label"] == lab20)["kernels"]
        self.assertEqual(k20[0].name, "[CUDA memset]")                  # the memset node is skipped on the nsys side, as phase_report does
        al20 = ft.align_blocks(blocks[lab20], k20)
        self.assertEqual([x[0].pos for x in al20], [1])

    def test_alignment_fallbacks(self):
        mk = lambda n, us: KernelObs(name=n, pos=0, dur_us=us)
        ks = [mk("void foo<(int)1>(int)", 5.0), mk("void foo<(int)2>(int)", 7.0)]
        b = lambda us: dict(kernel="void foo<", clean_us=us)
        al = ft.align_blocks([b(7.0)], ks)
        self.assertEqual((al[0][0].dur_us, al[0][1]), (7.0, "name+time"))        # instantiations share one key: the time picks the right one
        al = ft.align_blocks([b(9.9)], ks)
        self.assertTrue(al[0][1].startswith("name (clean time"))
        al = ft.align_blocks([dict(kernel="void bar", clean_us=None)], ks[:1])
        self.assertEqual(al[0][1], "ordinal")
        al = ft.align_blocks([dict(kernel="void bar", clean_us=None)], ks)
        self.assertEqual(al[0], (None, "unmatched"))

    def test_phase_observations_are_share_only(self):
        blocks = ft.read_phase_csvs([self.path])
        for label, bl in blocks.items():
            k = next(r for r in self.nsys.values() if r["label"] == label)["kernels"]
            for b, (ko, how) in zip(bl, ft.align_blocks(bl, k)):
                obs = ft.phase_obs("c", "bf16_proj", label, b, ko, how)
                self.assertTrue(obs)
                self.assertAlmostEqual(sum(o.share for o in obs), 1.0, delta=1e-3)       # the opcode phases partition the samples
                for o in obs:
                    self.assertEqual((o.method, o.us, o.stall_reason), ("ncu_share", None, False))
                    self.assertEqual(o.kernel_pos, ko.pos)
                    self.assertEqual(o.kernel_clean_us, ko.dur_us)
                    self.assertGreater(o.share, 0)
                self.assertTrue(any("LOW" in o.note for o in obs) == (b["samples"] < ft.LOW_SAMPLES))
        # stall reasons are an option, flagged as an independent slicing
        lab = next(l for l in blocks if "m=128" in l)                  # the cutlass block has synthetic stall reasons; the gemv blocks have none
        b, ko = blocks[lab][0], next(r for r in self.nsys.values() if r["label"] == lab)["kernels"][1]
        self.assertFalse([o for o in ft.phase_obs("c", "bf16_proj", lab, b, ko, "name+time") if o.stall_reason])
        with_r = ft.phase_obs("c", "bf16_proj", lab, b, ko, "name+time", include_reasons=True)
        self.assertTrue([o for o in with_r if o.stall_reason])
        self.assertTrue(all("independent slicing" in o.note for o in with_r if o.stall_reason))

    def test_table_rows_carry_the_share_label_and_no_gain(self):
        cfg, ctx, rows, totals, checks = build(CFG_PH)
        ph = [r for r in rows if r["op_type"] == "phase"]
        self.assertGreater(len(ph), 20)
        by_k = {}
        for r in ph:
            self.assertIn("ncu-proportion x clean time (overlap not resolved)", r["clean_pass"])
            self.assertIn("ncu-proportion x clean time (overlap not resolved)", r["phase_split_pass"])
            self.assertEqual(r["clean_us"], "")
            self.assertEqual(r["gain_nominal_us"], table.NA_SHARE)
            self.assertEqual(r["gain_achievable_us"], table.NA_SHARE)
            self.assertIn("gain: kernel-level only", r["verdict_nominal"])
            self.assertEqual(r["floor_kind"], "n/a (share only)")
            self.assertEqual(r["gain_nominal_score_pct"], "") if "gain_nominal_score_pct" in r else None
            by_k.setdefault((r["shape"], r["kernel"]), []).append(r)
        for (shape, kern), rs in by_k.items():
            kr = next(x for x in rows if x["op_type"] == "kernel" and x["shape"] == shape and x["kernel"] == kern)
            self.assertAlmostEqual(sum(x["phase_us_share_x_clean"] for x in rs), kr["clean_us"], delta=1e-3 * kr["clean_us"])
        # a kernel's phases hang on THAT kernel (two kernels in shape 14: the fill kernel and the GEMM both have phases)
        kernels14 = {k for (s, k) in by_k if "m=32" in s and "router" in s}
        self.assertEqual(len(kernels14), 2)

    def test_samples_are_deterministic_and_complete(self):
        c1 = build(CFG_PH)
        c2 = build(CFG_PH)
        strip = lambda rows: [{k: v for k, v in r.items()} for r in rows]
        self.assertEqual(strip(c1[2]), strip(c2[2]))


class FtRoutingProposed(unittest.TestCase):
    """The PROPOSED `routing` field of ftdrv.py's time records (WINDOWB_GAPS.md B1): a list of {routes, distinct, src} per pool input.
    SYNTHETIC: no window-B job writes it yet."""

    def test_pool_mean_becomes_the_actual_routing_and_the_moe_floor_uses_it(self):
        with tempfile.TemporaryDirectory() as td:
            tc = ft.task_cases(ROOT, "moe_w4a16")
            lines = []
            for t in tc:
                lines.append(json.dumps(dict(index=t["idx"], label=t["label"], weight=t["weight"], load=t["load"], n=3, p10_us=10, p50_us=14.0, p90_us=15,
                                             min_us=9, runs_us=[], task_floor_us=t["task_floor_us"], ref_floor_us=None, component_floor_us=None,
                                             route=None, overhead_ns=4000.0,
                                             routing=[dict(routes=10, distinct=4, src="input topk_ids"), dict(routes=14, distinct=6, src="input topk_ids")])))
            Path(td, "time_A.jsonl").write_text("\n".join(lines) + "\n")
            cfg = dict(problem="moe_w4a16", candidate="t", inputs=[dict(kind="ft_clean", dir=td, pair=None, routing=True)])
            ctx = inputs.load_config(cfg, ROOT)
            r = ctx.routing[inputs.sol_key(tc[0]["case"])]
            self.assertEqual((r["touched"], r["routes"]), (5.0, 12.0))
            self.assertIn("mean over 2 pool input(s)", r["source"])
            with self.assertRaises(ValueError):          # requested but not written (the real FT-2 bf16 files): loud, not silent
                inputs.load_config(dict(problem="bf16_proj", candidate="t", inputs=[dict(kind="ft_clean", dir=FIX, routing=True)]), ROOT)


class WindowBTemplates(unittest.TestCase):
    """configs/windowB/*.json: one ready config per window-B key.  They cannot build before the window (their h200/results paths do
    not exist), so this checks what can be checked now: kinds registered, repo-side inputs exist, required keys present."""

    def test_templates(self):
        files = sorted(Path(PKG, "configs", "windowB").glob("*.json"))
        self.assertEqual({f.stem for f in files}, {"bf16", "prefill", "attention", "moe", "decode", "stack10"})
        for f in files:
            cfg = json.loads(f.read_text())
            self.assertIn(cfg["problem"], PROBLEMS)
            kinds = [i["kind"] for i in cfg["inputs"]]
            self.assertTrue(set(kinds) <= set(inputs.REGISTRY), kinds)
            self.assertIn("ft_nsys", kinds)
            self.assertTrue({"ft_clean", "ft1_clean"} & set(kinds), f"{f.stem}: no clean-time input")
            if cfg["problem"] in ("decode_layer", "prefill_layer"):
                self.assertIsInstance(cfg["router_folded_into_pooler"], bool)
            for spec in cfg["inputs"]:
                for key in ("path",):
                    if spec.get(key) and not spec[key].startswith("h200/results"):
                        self.assertTrue(os.path.exists(os.path.join(ROOT, spec[key])), spec[key])
                if spec["kind"] in ("judge_profile",):
                    self.assertTrue(spec.get("sol_only"))
            if cfg.get("score_weights"):
                self.assertTrue(os.path.exists(os.path.join(ROOT, cfg["score_weights"]["path"])))
            if cfg["problem"] in ("decode_layer", "prefill_layer", "moe_w4a16"):    # hidden router terms: the SOL of the board run pins them
                self.assertIn("judge_profile", kinds, f"{f.stem}: no judge SOL for the hidden router terms")
        self.assertEqual(json.loads(Path(PKG, "configs/windowB/stack10.json").read_text())["inputs"][2]["side"], "cand")


class Ft1Clean(unittest.TestCase):
    """SYNTHETIC FT-1 `p1/time_main.json` in the structure ft1_drv.py writes (read from its source, not from a run)."""

    def _file(self, td, prob, pkey, sides=("board", "cand")):
        tc = ft.task_cases(ROOT, prob)
        shapes = {}
        for t in tc:
            row = {"idx": t["idx"], "tag": f"t{t['idx']}", "text": t["text"], "seed": 1, "T": 1, "sides": {}}
            for s in sides:
                routing = {"routes": 5 + t["idx"], "distinct": 3 + t["idx"] % 4, "src": "input topk_ids"} if pkey == "moe" else None
                row["sides"][s] = dict(routing=routing, runs_us=[10.0, 11.0, 12.0], median_us=11.0 + t["idx"], p10_us=10.0, p90_us=12.0,
                                       median_minus_ov_us=11.0 + t["idx"] - 4.0)
            shapes[str(t["idx"])] = row
        p = Path(td, "time_main.json")
        p.write_text(json.dumps(dict(problem=pkey, mode="time", overhead=dict(one_ns=1, two_ns=2, overhead_ns=4000.0), shapes=shapes)))
        return p

    def test_moe_clean_and_actual_routing(self):
        with tempfile.TemporaryDirectory() as td:
            p = self._file(td, "moe_w4a16", "moe")
            rows = ft.read_ft1_p1(p, "moe_w4a16", ROOT, "board")
            self.assertEqual(len(rows), 6)
            self.assertEqual(rows[3]["case"], dict(bs=8, sharding="ep8", load="verify 1"))      # TASK order: idx 3 = verify 1, bs 8
            self.assertAlmostEqual(rows[3]["clean_us"], 11.0 + 3 - 4.0)
            ctx = inputs.load_config(dict(problem="moe_w4a16", candidate="t", inputs=[dict(kind="ft1_clean", path=str(p), side="board", routing=True)]), ROOT)
            self.assertEqual(len(ctx.shapes), 6)
            r = ctx.routing[inputs.sol_key(rows[3]["case"])]
            self.assertEqual((r["touched"], r["routes"]), (3 + 3 % 4, 5 + 3))
            self.assertIn("ONE input (the judge case seed)", r["source"])
            self.assertAlmostEqual(ctx.shapes["bs=8 ep8 load=verify 1"].clean_event_us, 10.0)

    def test_smi_attaches_to_every_shape(self):
        with tempfile.TemporaryDirectory() as td:
            p = self._file(td, "moe_w4a16", "moe")
            ctx = inputs.load_config(dict(problem="moe_w4a16", candidate="t", inputs=[
                dict(kind="ft1_clean", path=str(p), side="board", smi=os.path.join(FIX, "smi_p1A.csv"))]), ROOT)
            self.assertEqual({so.smi["n_busy"] for so in ctx.shapes.values()}, {5})

    def test_shape_text_mismatch_is_an_error(self):
        with tempfile.TemporaryDirectory() as td:
            p = self._file(td, "moe_w4a16", "moe")
            d = json.loads(p.read_text())
            d["shapes"]["0"]["text"] = "bs 2, sharding ep8"
            p.write_text(json.dumps(d))
            with self.assertRaises(ValueError):
                ft.read_ft1_p1(p, "moe_w4a16", ROOT)

    def test_decode_two_sides_use_the_same_shape_ids_as_the_phase_labels(self):
        with tempfile.TemporaryDirectory() as td:
            p = self._file(td, "decode_layer", "decode")
            for side in ("board", "cand"):
                rows = ft.read_ft1_p1(p, "decode_layer", ROOT, side)
                self.assertEqual(len(rows), 12)
            label = "batch=1 ctx=80000 dist=soft layer=sliding load=decode 1 page=1"
            self.assertEqual(shape_id(rows[0]["case"]), shape_id(case_from_label("decode_layer", label)))


class StampsPhasesOnly(unittest.TestCase):
    """REAL round3z stamp files (bs 8 / 16) added as phases to a SYNTHETIC ft_nsys MoE job: the nsys kernel stays, the stamp phases carry the gain."""

    def test_phases_only_keeps_the_ft_kernel(self):
        paths = ["h200/results/round3z_pad/r3z_h200_p1.json", "h200/results/round3z_pad/r3z_h200_p2.json"]
        prob = "moe_w4a16"
        _, shapes = judge_profile.read(os.path.join(ROOT, BOARD_PROFILE[prob]))
        per = {shape_id(case_from_judge(prob, s["case"])): [(k[0], k[1]) for k in s["kernels"]] for s in shapes}
        with tempfile.TemporaryDirectory() as td:
            ft2_job_from_profile(td, prob, shapes, per)
            cfg = dict(table="t", problem=prob, candidate="c1b",
                       inputs=[dict(kind="ft_nsys", dir=td), dict(kind="ft_clean", dir=td), dict(kind="judge_profile", path=BOARD_PROFILE[prob], sol_only=True),
                               dict(kind="stamps_r3z", paths=paths, phases_only=True)])
            ctx, rows, totals, checks = build_table.build(cfg, ROOT)
        self.assertEqual(len(ctx.shapes), 6)           # no second, load-less shape was created
        k = [r for r in rows if r["op_type"] == "kernel"]
        self.assertTrue(all(r["clean_pass"].startswith("nsys node trace") for r in k))
        stamp = [r for r in rows if r["op_type"] == "phase" and "stamps" in r["clean_pass"]]
        self.assertEqual({r["shape"] for r in stamp}, {"bs=8 ep8 load=verify 1", "bs=16 ep8 load=decode 16"})
        self.assertTrue(any(isinstance(r["gain_nominal_us"], float) for r in stamp))
        with self.assertRaises(ValueError):             # stamps before any ft input: nothing to attach to
            build_table.build(dict(cfg, inputs=[cfg["inputs"][3]]), ROOT)


if __name__ == "__main__":
    unittest.main()
