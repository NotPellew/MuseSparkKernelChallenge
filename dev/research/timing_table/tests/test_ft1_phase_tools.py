"""Tests of the two window-B desk tools: tools/ft1_phase_split.py (FT-1 P3 ncu node report -> phase rows) and tools/ft1_stamp_phases.py
(FT-1 P1s stamps -> tt-phases-v1), plus the reader / table changes they need (explicit `no phase data` rows, `nsys_pos` alignment,
rule 8 `stamps_aa_fail`, one residual per stamped kernel).

REAL data used (labels in each test):
  * h200/results/s8d_ncu/sec.ncu-rep  (H200, --set full --import-source yes: SourceCounters; needs the LOCAL ncu, skipped without it)
  * h200/results/c7_ncu_clock/node_none.ncu-rep (H200, NO SourceCounters; same)
  * h200/results/c7_ncu_clock/c7_nsys.sqlite (H200 nsys kernel trace of the stack8d T1 graph) inside tests/fixtures/ft1_phase
  * h200/results/s9_restamp/s9/stamps_T*.npz and h200/results/round2_opus1/stp_h200_p*.json (H200 stamps; npz needs numpy: skipped
    under the system python3, run with .venv-judge/bin/python)
SYNTHETIC: the `_ft1_marker` results, the P3 / P2 plans, pick.json (tests/make_ft1_phase_fixture.py), the P1 time files and the kernels of
the single-kernel MoE shape below.  No FT-1 P3 report exists yet: the marker mapping is tested on a composite of real rows and synthetic markers.

Run:  python3 -W error::ResourceWarning -m unittest discover -s dev/research/timing_table/tests
"""
import csv
import gzip
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
sys.path.insert(0, PKG)
sys.path.insert(0, os.path.join(PKG, "tools"))

import build_table                      # noqa: E402
import ft1_phase_split as PS            # noqa: E402
import ft1_stamp_phases as SP           # noqa: E402
from tt import table                    # noqa: E402
from tt.readers import ft, stamps       # noqa: E402

ROOT = build_table.ROOT
FIX = Path(HERE) / "fixtures" / "ft1_phase"
SASS_GZ, RAW = FIX / "sec_composite.sass.csv.gz", FIX / "sec_composite.raw.csv"
NCU = PS.NCU_DEFAULT
HAVE_NCU = os.path.exists(NCU)
SEC_REP = Path(ROOT) / "h200/results/s8d_ncu/sec.ncu-rep"
C7_REP = Path(ROOT) / "h200/results/c7_ncu_clock/node_none.ncu-rep"
S9 = Path(ROOT) / "h200/results/s9_restamp/s9"
STP = [Path(ROOT) / "h200/results/round2_opus1" / f"stp_h200_p{k}.json" for k in (1, 2)]
try:
    import numpy   # noqa: F401
    HAVE_NUMPY = True
except ImportError:
    HAVE_NUMPY = False
DECODE_PROFILE = "problems/decode_layer/np2rr_v2b/profiles/cand_v2bw4.72eeacf87bc548ee.json"
MOE_PROFILE = "problems/moe_w4a16/unitready/profiles/cand_push_c1b.484c98915dbc4045.json"


def rows(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def run_fixture(out, **kw):
    msgs = []
    rc = PS.run_problem("decode", FIX, Path(out), sass_csv=SASS_GZ, raw_csv=RAW, log=msgs.append, **kw)
    return rc, msgs


class MappingAndFormat(unittest.TestCase):
    """COMPOSITE: real rows of sec.ncu-rep (+ SYNTHETIC markers) -> the plan segments of FT-1"""

    @classmethod
    def setUpClass(cls):
        cls.td = tempfile.TemporaryDirectory()
        cls.rc, cls.msgs = run_fixture(cls.td.name)
        cls.out = Path(cls.td.name) / "decode"

    @classmethod
    def tearDownClass(cls):
        cls.td.cleanup()

    def test_results_map_to_the_segments_like_ft1_ncu(self):
        res = PS.read_results(RAW)
        plan = json.loads((FIX / "decode/p3/plan_ncu_node.json").read_text())
        mapped, incomplete = PS.map_results(res, plan)
        self.assertEqual(incomplete, [])
        self.assertEqual([(m["seg"], m["k"]) for m in mapped], [(0, k) for k in range(4)] + [(1, k) for k in range(4)])
        self.assertEqual([m["result"] for m in mapped], [1, 2, 3, 4, 7, 8, 9, 10])    # result 0 / 5 / 6 / 11 are markers

    def test_incomplete_segment_is_reported(self):
        res = PS.read_results(RAW)
        plan = json.loads((FIX / "decode/p3/plan_ncu_node.json").read_text())
        cut = [r for r in res if not (PS.MARK in r["name"] and r["grid_x"] == 4098)]
        _, incomplete = PS.map_results(cut, plan)
        self.assertEqual(incomplete, [1])

    def test_end_to_end_ran(self):
        self.assertEqual(self.rc, 0)
        for side in ("board", "cand"):
            for f in (f"phase_ft1_decode_{side}_c1.csv", "kernels_n.csv", "gaps_n.csv", "shapes_n.csv"):
                self.assertTrue((self.out / side / f).exists(), f)
        self.assertTrue((self.out / "phase_split.json").exists() and (self.out / "phase_split.md").exists())

    def test_every_row_carries_the_label_and_the_time_basis(self):
        for side in ("board", "cand"):
            rs = rows(self.out / side / f"phase_ft1_decode_{side}_c1.csv")
            self.assertTrue(rs)
            self.assertEqual({r["label"] for r in rs}, {"ncu-proportion x clean time (overlap not resolved)"})
            self.assertEqual({r["time_basis"] for r in rs}, {PS.TIME_BASIS})

    def test_phase_us_is_share_times_rule_a_exclusive_of_the_same_kernel(self):
        """independent recomputation: ft1_trace rule A (via FT-1's nsys_side) x the shares of phase_attr on the same SASS block"""
        import ft1_report as R
        import phase_attr as PA
        st = R.nsys_side(FIX / "decode/p2", "board")[0]
        blocks = PA.read_blocks(SASS_GZ)
        rs = [r for r in rows(self.out / "board" / "phase_ft1_decode_board_c1.csv") if r["nsys_pos"] == "0"]
        tbl = PA.block_table(blocks[1])             # result 1 = first profiled kernel of segment 0
        exa = st["kernels"][0]["exA"]
        self.assertEqual(rs[0]["result_id"], "1")
        for r in rs:
            want = tbl["phases"][r["phase"]]["samples"] / tbl["samples"] * exa
            self.assertAlmostEqual(float(r["phase_us"]), want, places=3)
            self.assertAlmostEqual(float(r["kernel_clean_us"]), exa, places=3)
        self.assertAlmostEqual(sum(float(r["phase_us"]) for r in rs), exa, places=2)     # the shares partition the kernel
        # MEASURED values of the first block (real SASS of sec.ncu-rep result 0): 709 samples, dequant 178 (25.1 %)
        self.assertEqual(sum(int(r["samples"]) for r in rs), 709)
        self.assertEqual(next(int(r["samples"]) for r in rs if r["phase"] == "dequant"), 178)

    def test_kernels_without_a_result_get_one_explicit_no_data_row_with_the_reason(self):
        rs = rows(self.out / "board" / "phase_ft1_decode_board_c1.csv")
        nd = {int(r["nsys_pos"]): r for r in rs if r["phase"] == "no phase data"}
        self.assertEqual(sorted(nd), [1, 4, 6])             # attn_kernel, moe_fused, _boundary2
        self.assertIn("outside the top-8", nd[1]["reason"])
        self.assertIn("stem not profiled", nd[1]["reason"])
        self.assertIn("outside the top-8", nd[4]["reason"])
        self.assertIn("does not list it", nd[6]["reason"])
        for r in nd.values():
            self.assertEqual((r["samples"], r["phase_us"]), ("0", ""))
            self.assertGreater(float(r["kernel_clean_us"]), 0)
        meta = json.loads((self.out / "phase_split.json").read_text())
        self.assertEqual(len(meta["no_phase_data"]), 6)       # 3 per side
        self.assertTrue(any("_boundary2" in w for w in meta["warnings"]))     # the unlisted kernel is a warning, never silent

    def test_cand_side_uses_its_own_results_and_flags_the_short_name_match(self):
        meta = json.loads((self.out / "phase_split.json").read_text())
        self.assertTrue(any("cand d1s pos 3" in w and "short name" in w for w in meta["warnings"]))
        rb = [r for r in rows(self.out / "board" / "phase_ft1_decode_board_c1.csv") if r["nsys_pos"] == "0"]
        rc = [r for r in rows(self.out / "cand" / "phase_ft1_decode_cand_c1.csv") if r["nsys_pos"] == "0"]
        self.assertEqual({r["result_id"] for r in rb}, {"1"})
        self.assertEqual({r["result_id"] for r in rc}, {"7"})
        self.assertNotEqual([r["samples"] for r in rb], [r["samples"] for r in rc])

    def test_bridge_files_are_read_by_ft_nsys_and_keep_rule_a_b(self):
        for i, r in ft.read_nsys(self.out / "board", "decode_layer").items():
            self.assertEqual(len(r["kernels"]), 7)
            self.assertEqual(r["n"], 10)
            for k in r["kernels"]:
                self.assertGreaterEqual(k["pos"] if isinstance(k, dict) else k.pos, 0)
            # the files hold per-kernel MEDIANS over the replays (median of sums != sum of medians): equal to the span within 1 %
            for rule in ("excl_a_us", "excl_b_us"):
                tot = sum(getattr(k, rule) for k in r["kernels"]) + sum(k.gap_before_us for k in r["kernels"])
                self.assertAlmostEqual(tot / r["span_us"], 1.0, delta=0.01)
            import ft1_report as R
            st = R.nsys_side(FIX / "decode/p2", "board")[0]                  # copied exactly from FT-1's own split
            for k, f in zip(r["kernels"], st["kernels"]):
                self.assertAlmostEqual(k.excl_a_us, f["exA"], places=3)
                self.assertAlmostEqual(k.excl_b_us, f["exB"], places=3)
                self.assertAlmostEqual(k.dur_us, f["dur"], places=3)
            self.assertAlmostEqual(r["span_us"], st["span_us"], places=2)

    def test_missing_report_is_named_not_silent(self):
        with tempfile.TemporaryDirectory() as td:
            msgs = []
            rc = PS.run_problem("moe", Path(td), Path(td) / "o", log=msgs.append)
            self.assertEqual(rc, 2)
            self.assertTrue(msgs[0].startswith("PHASE DATA MISSING: moe"))

    def test_results_vs_blocks_mismatch_is_an_error(self):
        with tempfile.TemporaryDirectory() as td:
            short = Path(td) / "short.csv"
            lines = gzip.open(SASS_GZ, "rt", newline="").read().split("\r\n")
            keep, n = [], 0
            for ln in lines:
                if ln.startswith('"Kernel Name"'):
                    n += 1
                if n > 11:
                    break
                keep.append(ln)
            short.write_text("\r\n".join(keep) + "\r\n")
            with self.assertRaises(PS.Inconsistent):
                PS.run_problem("decode", FIX, Path(td) / "o", sass_csv=short, raw_csv=RAW, log=lambda m: None)


class NoSourceCounters(unittest.TestCase):
    def test_header_without_sampling_columns_gives_a_no_data_row(self):
        """SYNTHETIC block with the 2-column header of a report recorded without --set full / --import-source"""
        blk = {"name": "k", "hdr": ["Address", "Source"], "rows": [(0x10, "LDC R1, c[0x0][0x28]", {}), (0x20, "EXIT", {})]}
        rws = PS.phase_rows(blk, 5.0, dict(problem="decode", shape="s", ordinal=0, kernel="k", side="board", idx=0, tag="d1s", nsys_pos=0, result_id=3))
        self.assertEqual(len(rws), 1)
        self.assertEqual(rws[0]["phase"], "no phase data")
        self.assertIn("no SourceCounters", rws[0]["reason"])

    @unittest.skipUnless(HAVE_NCU and C7_REP.exists(), "needs the local ncu")
    def test_real_c7_node_report_has_no_sourcecounters(self):
        """REAL h200/results/c7_ncu_clock/node_none.ncu-rep: 21 results = 21 SASS blocks, none with sampling columns"""
        import phase_attr as PA
        with tempfile.TemporaryDirectory() as td:
            sass = PS.ncu_export(C7_REP, "sass", Path(td), NCU)
            raw = PS.ncu_export(C7_REP, "raw", Path(td), NCU)
            blocks, res = PA.read_blocks(sass), PS.read_results(raw)
            self.assertEqual((len(blocks), len(res)), (21, 21))
            for b, r in zip(blocks, res):
                self.assertEqual(PS.stem_of(b["name"]), PS.stem_of(r["name"]))
                rws = PS.phase_rows(b, 5.0, dict(problem="decode", shape="s", ordinal=0, kernel="k", side="b", idx=0, tag="t", nsys_pos=0, result_id=r["id"]))
                self.assertEqual([x["phase"] for x in rws], ["no phase data"])


@unittest.skipUnless(HAVE_NCU and SEC_REP.exists(), "needs the local ncu")
class RealReportImport(unittest.TestCase):
    """REAL h200/results/s8d_ncu/sec.ncu-rep through the local ncu: the path run_problem takes on a box report"""

    def test_export_matches_the_fixture_and_the_result_count(self):
        import phase_attr as PA
        with tempfile.TemporaryDirectory() as td:
            sass = PS.ncu_export(SEC_REP, "sass", Path(td), NCU)
            raw = PS.ncu_export(SEC_REP, "raw", Path(td), NCU)
            blocks, res = PA.read_blocks(sass), PS.read_results(raw)
            self.assertEqual((len(blocks), len(res)), (12, 12))                 # MEASURED: one SASS block per result
            for b, r in zip(blocks, res):
                self.assertEqual(PS.stem_of(b["name"]), PS.stem_of(r["name"]))
            fx = PA.read_blocks(SASS_GZ)
            for i in range(4):                                                   # fixture blocks 1-4 = real results 0-3, trimmed columns
                a, b = PA.block_table(blocks[i]), PA.block_table(fx[i + 1])
                self.assertEqual(a["samples"], b["samples"])
                self.assertEqual({p: t["samples"] for p, t in a["phases"].items()}, {p: t["samples"] for p, t in b["phases"].items()})
                self.assertEqual({p: t["exec"] for p, t in a["phases"].items()}, {p: t["exec"] for p, t in b["phases"].items()})
            self.assertEqual(PA.block_table(blocks[0])["samples"], 709.0)
            # cache: the second call must not call ncu again
            m1 = (Path(td) / "sec.sass.meta").stat().st_mtime_ns
            PS.ncu_export(SEC_REP, "sass", Path(td), "/nonexistent/ncu")
            self.assertEqual(m1, (Path(td) / "sec.sass.meta").stat().st_mtime_ns)


class FakeNcu(unittest.TestCase):
    def test_command_line_and_cache(self):
        """SYNTHETIC ncu stand-in: checks the arguments of the two page exports and that the cache is keyed on the report"""
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            log = td / "calls.log"
            fake = td / "ncu"
            fake.write_text(f'#!/bin/sh\necho "$@" >> {log}\ncase "$*" in *"--page source"*) echo SASS;; *) echo RAW;; esac\n')
            fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
            rep = td / "x.ncu-rep"
            rep.write_bytes(b"abc")
            s = PS.ncu_export(rep, "sass", td / "c", str(fake))
            r = PS.ncu_export(rep, "raw", td / "c", str(fake))
            PS.ncu_export(rep, "sass", td / "c", str(fake))
            calls = log.read_text().splitlines()
            self.assertEqual(len(calls), 2)
            self.assertIn("--page source --print-source sass --csv", calls[0])
            self.assertIn("--csv --page raw --print-units base", calls[1])
            self.assertEqual((s.read_text().strip(), r.read_text().strip()), ("SASS", "RAW"))
            rep.write_bytes(b"abcdef")                    # the report changed -> re-export
            PS.ncu_export(rep, "sass", td / "c", str(fake))
            self.assertEqual(len(log.read_text().splitlines()), 3)

    def test_failing_ncu_is_an_error(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            fake = td / "ncu"
            fake.write_text("#!/bin/sh\necho boom >&2\nexit 3\n")
            fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
            rep = td / "x.ncu-rep"
            rep.write_bytes(b"abc")
            with self.assertRaises(PS.Inconsistent):
                PS.ncu_export(rep, "sass", td / "c", str(fake))


class Matching(unittest.TestCase):
    def test_greedy_subsequence_and_unmatched(self):
        nsys = ["void a<(int)1>(x)", "void b<(int)2>(x)", "void a<(int)1>(x)", "_c"]
        got = PS.match_in_order(["a<1>(int)", "a<1>(int)", "zzz"], nsys)
        self.assertEqual([g[0] for g in got], [0, 2, None])

    def test_real_nsys_names_equal_real_ncu_names_for_the_t1_graph(self):
        """REAL names: the C7 nsys trace of stack8d T1 vs the sec.ncu-rep results (same sk2 family): exact normalised match for the
        board-side results (a few differ only in the trailing bool template args and match by the short name)"""
        import ft1_report as R
        nsys = R.nsys_side(FIX / "decode/p2", "board")[0]["names"]
        import phase_attr as PA
        blocks = PA.read_blocks(SASS_GZ)
        m = PS.match_in_order([blocks[i]["name"] for i in (1, 2, 3, 4)], nsys)
        self.assertEqual([j for j, _ in m], [0, 2, 3, 5])           # qkv, o, pooler, unpooler (attn / moe / boundary skipped)
        self.assertEqual([h for _, h in m], ["name"] * 4)


class TableIntegration(unittest.TestCase):
    """bridge files -> `ft_nsys` + `ft_phase` -> numeric table (COMPOSITE inputs, plumbing test)"""

    @classmethod
    def setUpClass(cls):
        cls.td = tempfile.TemporaryDirectory()
        run_fixture(cls.td.name)
        d = Path(cls.td.name) / "decode" / "board"
        cfg = {"table": "t", "problem": "decode_layer", "candidate": "v2bw4 (FT-1 P3 test)",
               "inputs": [{"kind": "judge_profile", "path": DECODE_PROFILE, "sol_only": True},
                          {"kind": "ft_nsys", "dir": str(d)},
                          {"kind": "ft_phase", "files": [str(d / "phase_ft1_decode_board_c1.csv")], "kernels": str(d / "kernels_n.csv")}],
               "router_folded_into_pooler": True}
        cls.ctx, cls.num, cls.agent, cls.chk = build_table.build(cfg, ROOT)
        cls.ph = [r for r in cls.num if r["op_type"] == "phase"]

    @classmethod
    def tearDownClass(cls):
        cls.td.cleanup()

    def test_share_rows_are_labelled_and_have_no_gain(self):
        sh = [r for r in self.ph if r["phase"] != "no phase data"]
        self.assertTrue(sh)
        for r in sh:
            self.assertIn("ncu-proportion x clean time (overlap not resolved)", r["clean_pass"])
            self.assertEqual(r["gain_nominal_us"], table.NA_SHARE)
            self.assertEqual(r["gain_achievable_us"], table.NA_SHARE)
            self.assertGreaterEqual(r["phase_us_share_x_clean"], 0)

    def test_phase_us_in_the_table_is_share_x_rule_a(self):
        """the table multiplies the share with the kernel row's clean time (= rule A): same number as the CSV's phase_us"""
        pcsv = rows(Path(self.td.name) / "decode" / "board" / "phase_ft1_decode_board_c1.csv")
        for pr in [r for r in pcsv if r["phase"] == "dequant" and r["nsys_pos"] == "0"]:
            hit = [r for r in self.ph if r["phase"] == "dequant" and r["kernel"].startswith("sk2<1,8,3")]
            self.assertAlmostEqual(hit[0]["phase_us_share_x_clean"], float(pr["phase_us"]), places=2)

    def test_no_data_rows_are_in_the_table_with_their_reason(self):
        nd = [r for r in self.ph if r["phase"] == "no phase data"]
        self.assertEqual(sorted(r["kernel"] for r in nd), sorted(["attn_kernel<1, 0, 13>", "okc::moe_fused<0>", "_boundary2"]))
        for r in nd:
            self.assertEqual(r["gain_nominal_us"], table.NA_NODATA)
            self.assertTrue(r["floor_note"])
            self.assertEqual(r["phase_share_pct"], "")


class StampPhases(unittest.TestCase):
    @unittest.skipUnless(HAVE_NUMPY and S9.exists(), "decode npz needs numpy (use .venv-judge/bin/python)")
    def test_decode_real_s9_stamps(self):
        """REAL s9 stamp npz (job s9_restamp) in the FT-1 layout p1/stamps_s9: rule 8 passes for T1 / T8 / T16"""
        with tempfile.TemporaryDirectory() as td:
            res = Path(td)
            shutil.copytree(S9, res / "decode" / "p1" / "stamps_s9")
            warn = []
            doc, rws = SP.decode_phases(res, "stack10 stamp", warn)
            self.assertIn("PROXY", doc["candidate"])
            self.assertTrue(any("stamps_s10 is missing" in w for w in warn))
            self.assertEqual([r["shape"] for r in rws], ["T1", "T8", "T16"])
            self.assertTrue(all(r["counts"] for r in rws))                       # MEASURED: A/A +0.13 / -0.41 / -0.46 %
            self.assertAlmostEqual(rws[0]["aa_pct"], 100 * (72.368 - 72.272) / 72.272, places=2)
            # T1 has qkv, o, pooler, experts, unpooler -> 5 kernels; T8 the same; T16 has no MoE stamps -> 4  (14 entries)
            self.assertEqual(len(doc["shapes"]), 14)
            e = next(s for s in doc["shapes"] if s["case"]["load"] == "decode 1" and s["kernel_role"] == "qkv")
            self.assertAlmostEqual(e["phases"][0]["us"], 0.896, places=2)       # ft1_stamps wait of qkv at T1 (MEASURED 0.9)
            self.assertAlmostEqual(e["phases"][1]["us"], 8.192, places=2)
            self.assertEqual({p["method"] for s in doc["shapes"] for p in s["phases"]}, {"stamps"})
            self.assertEqual(sorted({s["kernel_role"] for s in doc["shapes"]}), ["moe", "o", "pooler", "qkv", "unpooler"])
            out = Path(td) / "o" / "p.json"
            SP._dump(doc, out)
            obs = stamps.read_generic(str(out))                                  # the existing reader takes the file as written
            self.assertEqual(len(obs), 28)
            self.assertEqual({o.method for o in obs}, {"stamps"})

    def test_moe_real_round2_stamps_fail_rule_8(self):
        """REAL round2 STP files (c1b V1s vs V1n): the stamped arm is 3.1-3.7 % slower -> every shape fails rule 8 (shown, no gain)"""
        with tempfile.TemporaryDirectory() as td:
            res = Path(td)
            (res / "moe" / "p1").mkdir(parents=True)
            for k, p in enumerate(STP):
                shutil.copy(p, res / "moe" / "p1" / f"stp_ft1{'ab'[k]}.json")
            doc, rws = SP.moe_phases(res, "c1b", [])
            self.assertEqual([r["shape"] for r in rws], ["bs1", "bs8", "bs16"])
            self.assertFalse(any(r["counts"] for r in rws))
            self.assertAlmostEqual(rws[1]["aa_pct"], 100 * 1.464 / 47.064, places=1)
            self.assertEqual({p["method"] for s in doc["shapes"] for p in s["phases"]}, {"stamps_aa_fail"})
            for s in doc["shapes"]:                                                # 8 phases, A / B carry 2/3, 1/3 of the floor
                self.assertEqual(len(s["phases"]), 8)
                fr = {p["phase"][:7]: p["floor_frac"] for p in s["phases"] if p["floor_frac"]}
                self.assertEqual({k: v["bytes"] for k, v in fr.items()}, {"phase A": 2 / 3, "phase B": 1 / 3})

    def test_moe_through_the_table_rule_8_and_residual(self):
        """SYNTHETIC: a one-kernel MoE shape (bs 8) + REAL STP values, with the stamped arm forced to pass / fail rule 8"""
        tcs = ft.task_cases(ROOT, "moe_w4a16")
        t8 = next(t for t in tcs if t["case"]["bs"] == 8)
        raw = json.loads(STP[0].read_text())
        for k, ok in (("pass", True), ("fail", False)):
            d = json.loads(json.dumps(raw))
            c = d["cases"]["bs8"]
            c["median_us"]["V1s"] = c["median_us"]["V1n"] + (0.1 if ok else 2.0)
            c["paired_diff_us"]["V1s-V1n"][0] = 0.1 if ok else 2.0
            with tempfile.TemporaryDirectory() as td:
                res = Path(td) / "ft1"
                (res / "moe" / "p1").mkdir(parents=True)
                (res / "moe" / "p1" / "stp_a.json").write_text(json.dumps(d))
                doc, rws = SP.moe_phases(res, "c1b stamps", [])
                doc = {**doc, "shapes": [s for s in doc["shapes"] if s["case"]["bs"] == 8]}
                SP._dump(doc, Path(td) / "ph.json")
                n = Path(td) / "n"
                n.mkdir()
                lab = t8["label"]
                (n / "kernels_n.csv").write_text("shape_idx,shape,weight,ordinal,kernel,dur_us,dur_p10,dur_p90,excl_us,overlap_us,start_us,exclb_us\n"
                                                 f'{tcs.index(t8)},{lab},60,0,void okc::moe_fused<0>(x),46.0,,,46.0,0,0,46.0\n')
                (n / "shapes_n.csv").write_text("shape_idx,shape,weight,n,n_odd,n_kernels,span_us,span_p10,span_p90,head_us\n"
                                                f"{tcs.index(t8)},{lab},60,24,0,1,46.0,45.0,,\n")
                cfg = {"table": "t", "problem": "moe_w4a16", "candidate": "c1b",
                       "inputs": [{"kind": "judge_profile", "path": MOE_PROFILE, "sol_only": True}, {"kind": "ft_nsys", "dir": str(n)},
                                  {"kind": "phases_json", "path": str(Path(td) / "ph.json")}]}
                _, num, _, _ = build_table.build(cfg, ROOT)
                ph = [r for r in num if r["op_type"] == "phase"]
                self.assertEqual(len(ph), 8)
                if ok:
                    self.assertTrue(all(not str(r["gain_nominal_us"]).startswith("n/a") for r in ph))
                    self.assertEqual(len([r for r in num if r["op_type"] == "residual"]), 1)
                else:
                    self.assertTrue(all(r["gain_nominal_us"] == table.NA_RULE8 for r in ph))
                    self.assertEqual([r for r in num if r["op_type"] == "residual"], [])
                    self.assertTrue(all(r["clean_us"] != "" for r in ph))               # the us stays visible

    def test_one_residual_per_stamped_kernel(self):
        """SYNTHETIC: two stamped kernels of one shape, each with a clean time -> two residual rows (was one for the first kernel only)"""
        tcs = ft.task_cases(ROOT, "decode_layer")
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            n = td / "n"
            n.mkdir()
            lab = tcs[0]["label"]
            (n / "kernels_n.csv").write_text("shape_idx,shape,weight,ordinal,kernel,dur_us,dur_p10,dur_p90,excl_us,overlap_us,start_us,exclb_us\n"
                                             f'0,{lab},46,0,"void sk2_kernel<(int)1, (int)8, (int)3, (int)1, (int)4, (int)2, (int)6, (bool)1>(x)",10,,,10,0,0,10\n'
                                             f'0,{lab},46,1,"void sk2_kernel<(int)1, (int)16, (int)4, (int)1, (int)8, (int)1, (int)5, (bool)1>(x)",8,,,8,0,10,8\n')
            (n / "shapes_n.csv").write_text("shape_idx,shape,weight,n,n_odd,n_kernels,span_us,span_p10,span_p90,head_us\n" f"0,{lab},46,24,0,2,18,17,,\n")
            doc = {"format": "tt-phases-v1", "candidate": "x", "problem": "decode_layer", "source": "synthetic",
                   "shapes": [{"case": tcs[0]["case"], "kernel_role": r, "kernel_clean_us": c,
                               "phases": [{"phase": "wait", "us": 1.0, "method": "stamps"}, {"phase": "work", "us": 7.0, "method": "stamps", "floor_frac": {"bytes": 1.0, "flops": 1.0}}]}
                              for r, c in (("qkv", 10.0), ("pooler", 8.0))]}
            (td / "p.json").write_text(json.dumps(doc))
            cfg = {"table": "t", "problem": "decode_layer", "candidate": "x",
                   "inputs": [{"kind": "judge_profile", "path": DECODE_PROFILE, "sol_only": True}, {"kind": "ft_nsys", "dir": str(n)},
                              {"kind": "phases_json", "path": str(td / "p.json")}], "router_folded_into_pooler": True}
            _, num, _, _ = build_table.build(cfg, ROOT)
            res = [r for r in num if r["op_type"] == "residual"]
            self.assertEqual(len(res), 2)
            self.assertEqual(sorted(round(r["clean_us"], 6) for r in res), [0.0, 2.0])      # qkv 10 - 8, pooler 8 - 8
            self.assertEqual({r["role"] for r in res}, {"qkv", "pooler"})


class Option2Templates(unittest.TestCase):
    """configs/windowB_ft1/*.json: they build only after the window; check the kinds, the repo-side inputs and that the file names agree
    with what the two tools write (default out = <res>/phase_split)"""

    def test_templates_agree_with_the_tools(self):
        from tt import inputs
        files = sorted(Path(PKG, "configs", "windowB_ft1").glob("*.json"))
        self.assertEqual({f.stem for f in files}, {"decode_board", "decode_stack10", "moe", "attention"})
        for f in files:
            cfg = json.loads(f.read_text())
            kinds = [i["kind"] for i in cfg["inputs"]]
            self.assertTrue(set(kinds) <= set(inputs.REGISTRY), kinds)
            p = {"decode_layer": "decode", "moe_w4a16": "moe", "attention_decode": "attn"}[cfg["problem"]]
            ph = next(i for i in cfg["inputs"] if i["kind"] == "ft_phase")
            nsys = next(i for i in cfg["inputs"] if i["kind"] == "ft_nsys")
            clean = next(i for i in cfg["inputs"] if i["kind"] == "ft1_clean")
            side = clean["side"]
            sd = "cand" if side == "cand" else "board"
            self.assertEqual(nsys["dir"], f"h200/results/ft1/phase_split/{p}/{sd}")
            self.assertEqual(ph["files"], [f"{nsys['dir']}/phase_ft1_{p}_{sd}_c1.csv"])
            self.assertEqual(ph["kernels"], f"{nsys['dir']}/kernels_n.csv")
            self.assertEqual(clean["path"], f"h200/results/ft1/{p}/p1/time_main.json")
            for spec in cfg["inputs"]:
                if spec["kind"] == "phases_json":
                    self.assertEqual(spec["path"], f"h200/results/ft1/phase_split/{p}/phases_stamps.json")
                if spec["kind"] == "judge_profile":
                    self.assertTrue(os.path.exists(os.path.join(ROOT, spec["path"])))
            if cfg.get("score_weights"):
                self.assertTrue(os.path.exists(os.path.join(ROOT, cfg["score_weights"]["path"])))
        self.assertEqual(json.loads(Path(PKG, "configs/windowB_ft1/decode_stack10.json").read_text())["inputs"][2]["side"], "cand")
        self.assertEqual(Path(PS.__file__).name, "ft1_phase_split.py")
        self.assertEqual(PS.run_problem.__defaults__[0:1], (PS.NCU_DEFAULT,))


if __name__ == "__main__":
    unittest.main()
