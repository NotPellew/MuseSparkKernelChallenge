"""Tests of agent_kit/merge.py (validate + merge) on FABRICATED reviewer answers against the REAL window-B final agent CSVs.

Every test builds its answers in a temp dir; the tables are read from dev/research/windowB_results_2026-10-31/final/ (skipped if absent).
Covered: a valid answer; every invalid kind (identity, schema, rules 0-6, numbers/locators, stop rule); agree / disagree / low confidence / single valid /
two-of-three (NO majority vote) in the merge; the output files.
"""
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
KIT = ROOT / "dev/research/timing_table/agent_kit"
FINAL = ROOT / "dev/research/windowB_results_2026-10-31/final"
sys.path.insert(0, str(KIT))
import merge as M          # noqa: E402

AGENT = FINAL / "decode_stack10_agent.csv"
HAVE = AGENT.is_file() and (FINAL / "decode_stack10_numeric.csv").is_file()


def base_answer(ctx, i):
    """a VALID answer for row i: no numbers in the text, why_kind untested_hypothesis with a causal falsifier"""
    r = ctx.rows[i]
    return {"table_md5": ctx.md5, "row": i, "row_key": {k: r.get(k, "") for k in M.ROW_KEY_FIELDS},
            "mechanism": "waits for the predecessor kernel", "why_lost": "the kernel is bound by its weight loads",
            "why_kind": "untested_hypothesis", "evidence": [{"source": "decode_stack10_numeric.csv", "method": "nsys"}],
            "falsifier": "bytes-only ablation of this kernel; expected 10 us if the hypothesis holds",
            "needed": "unknown", "needed_reason": "no causal arm yet", "how_to_cut": "none until tested", "cut_kind": "none",
            "est_us": None, "est_status": None, "est_basis": "", "numbers": [], "time_moves_to": "nowhere: the time stays in this kernel",
            "rule_risk": "none", "confidence": "medium"}


def all_answers(ctx):
    return [base_answer(ctx, i) for i in range(len(ctx.rows))]


@unittest.skipUnless(HAVE, "window-B final tables not present")
class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ctx = M.Ctx(AGENT)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    @staticmethod
    def cli(argv):
        with contextlib.redirect_stdout(io.StringIO()):
            return M.main(argv)

    def write(self, answers, name="a.json"):
        p = self.dir / name
        p.write_text(json.dumps(answers))
        return p

    def check_row(self, i, mutate, ctx=None):
        """validate row i of an otherwise valid answer after mutate(answer) -> RowResult"""
        ctx = ctx or self.ctx
        a = base_answer(ctx, i)
        mutate(a)
        return M.validate_row(ctx, i, a, M.ident_ints_of(ctx.rows[i], ctx.headers))

    def first_row(self, pred):
        for i in range(len(self.ctx.rows)):
            if pred(self.ctx.rows[i], M.row_facts(self.ctx, i)):
                return i
        self.skipTest("no row with that property in the table")

    def assertInvalid(self, R, needle):
        self.assertFalse(R.valid, "expected INVALID")
        self.assertTrue(any(needle in x for x in R.reasons), f"{needle!r} not in {R.reasons}")


class TestValidFile(Base):
    def test_valid_answer_all_rows(self):
        F = M.validate_file(self.ctx, self.write(all_answers(self.ctx)))
        bad = [(r.i, r.reasons) for r in F.rows if not r.valid]
        self.assertEqual(bad, [])
        self.assertTrue(F.file_ok)
        self.assertEqual(F.n_valid, len(self.ctx.rows))

    def test_code_fence_is_tolerated_other_prose_is_not(self):
        txt = json.dumps(all_answers(self.ctx))
        p = self.dir / "fence.json"
        p.write_text("```json\n" + txt + "\n```")
        self.assertEqual(M.validate_file(self.ctx, p).n_valid, len(self.ctx.rows))
        p.write_text("Here is my answer:\n" + txt)
        F = M.validate_file(self.ctx, p)
        self.assertEqual(F.n_valid, 0)
        self.assertFalse(F.file_ok)

    def test_cli_validate_exit_codes_and_report(self):
        p = self.write(all_answers(self.ctx))
        self.assertEqual(self.cli(["validate", str(p), "--table", str(AGENT)]), 0)
        a = all_answers(self.ctx)
        a[3]["why_kind"] = "nonsense"
        p = self.write(a, "bad.json")
        self.assertEqual(self.cli(["validate", str(p), "--table", str(AGENT)]), 1)
        F = M.validate_file(self.ctx, p)
        rep = M.report_validate(self.ctx, F)
        self.assertIn("row   3 INVALID", rep)
        self.assertIn("row   2 VALID", rep)
        js = json.loads(M.report_validate(self.ctx, F, as_json=True))
        self.assertEqual(js["rows"][3]["status"], "INVALID")
        self.assertEqual(js["rows"][0]["status"], "VALID")


class TestIdentityAndSchema(Base):
    def test_missing_row_and_wrong_length(self):
        a = all_answers(self.ctx)[:-1]
        F = M.validate_file(self.ctx, self.write(a))
        self.assertFalse(F.file_ok)
        self.assertFalse(F.rows[-1].valid)
        self.assertIn("missing", F.rows[-1].reasons[0])
        self.assertTrue(all(r.valid for r in F.rows[:-1]))

    def test_out_of_order(self):
        a = all_answers(self.ctx)
        a[0], a[1] = a[1], a[0]
        F = M.validate_file(self.ctx, self.write(a))
        self.assertFalse(F.rows[0].valid)
        self.assertFalse(F.rows[1].valid)
        self.assertTrue(any("row index" in x for x in F.rows[0].reasons))

    def test_row_key_mismatch(self):
        self.assertInvalid(self.check_row(2, lambda a: a["row_key"].update(role="nonsense")), "row_key does not match")

    def test_table_md5_mismatch(self):
        self.assertInvalid(self.check_row(2, lambda a: a.update(table_md5="0" * 32)), "table_md5")

    def test_missing_key_and_extra_key(self):
        self.assertInvalid(self.check_row(1, lambda a: a.pop("confidence")), "missing keys: confidence")
        R = self.check_row(1, lambda a: a.update(bonus=1))
        self.assertTrue(R.valid)
        self.assertTrue(any("extra keys" in w for w in R.warnings))

    def test_enums(self):
        for k, bad in (("why_kind", "guess"), ("needed", "maybe"), ("cut_kind", "magic"), ("confidence", "certain"), ("est_status", "sure")):
            self.assertFalse(self.check_row(1, lambda a: a.update({k: bad})).valid, k)

    def test_est_us_string_null_is_invalid(self):
        self.assertInvalid(self.check_row(1, lambda a: a.update(est_us="null")), "est_us")

    def test_est_us_needs_status(self):
        self.assertInvalid(self.check_row(1, lambda a: a.update(est_us=Decimal("3.5"), est_status=None)), "est_status is null")

    def test_rule_risk_form(self):
        self.assertInvalid(self.check_row(1, lambda a: a.update(rule_risk="maybe")), "rule_risk")
        self.assertTrue(self.check_row(1, lambda a: a.update(rule_risk="rule-break: caching derived from data")).valid)

    def test_error_element_inside_row_list(self):
        R = M.validate_row(self.ctx, 0, {"error": "non-H200 table"}, frozenset())
        self.assertInvalid(R, "error element")


class TestRules(Base):
    CAUSAL_EV = [{"source": "h200/results/ft1/phase_split/decode/phases_stamps.json", "method": "stamps"}]

    def test_measured_needs_causal_evidence(self):
        for m in ("ncu_share", "nsys", "other"):
            R = self.check_row(0, lambda a: a.update(why_kind="measured", falsifier="", evidence=[{"source": "x.csv", "method": m}]))
            self.assertInvalid(R, "no causal evidence")
        R = self.check_row(0, lambda a: a.update(why_kind="measured", falsifier="", evidence=[]))
        self.assertInvalid(R, "no causal evidence")

    def test_measured_with_stamps_is_valid(self):
        self.assertTrue(self.check_row(0, lambda a: a.update(why_kind="measured", falsifier="", evidence=self.CAUSAL_EV)).valid)

    def test_ncu_share_file_cannot_be_labelled_causal(self):
        ev = [{"source": "h200/results/ft1/phase_split/decode/cand/phase_n_p3.csv", "method": "causal"}]
        R = self.check_row(0, lambda a: a.update(why_kind="measured", falsifier="", evidence=ev))
        self.assertInvalid(R, "ncu-share file")

    def test_causal_source_must_exist(self):
        ev = [{"source": "no/such/ablation_arm.json", "method": "ablation"}]
        R = self.check_row(0, lambda a: a.update(why_kind="measured", falsifier="", evidence=ev))
        self.assertInvalid(R, "source file not found")

    def test_untested_needs_falsifier_with_arm_and_us(self):
        self.assertInvalid(self.check_row(0, lambda a: a.update(falsifier="")), "needs a falsifier")
        self.assertInvalid(self.check_row(0, lambda a: a.update(falsifier="ncu shows the stall drop; expected 4 us")), "no causal arm")
        self.assertInvalid(self.check_row(0, lambda a: a.update(falsifier="ablation of the barrier")), "no expected time")
        for f in ("compute-only variant; expected 3.2 us", "barrier removed -> 2-4 us saved", "kernel removed: -7 µs", "stamps around the wait: 1.5 us"):
            self.assertTrue(self.check_row(0, lambda a: a.update(falsifier=f)).valid, f)

    def test_est_measured_needs_causal_arm(self):
        R = self.check_row(0, lambda a: a.update(est_us=Decimal("2"), est_status="measured"))
        self.assertInvalid(R, "`measured` needs a causal arm")
        R = self.check_row(0, lambda a: a.update(est_us=Decimal("2"), est_status="measured", evidence=self.CAUSAL_EV))
        self.assertTrue(R.valid, R.reasons)
        self.assertTrue(self.check_row(0, lambda a: a.update(est_us=Decimal("2"), est_status="claimed")).valid)

    def test_share_only_rows(self):
        i = self.first_row(lambda r, f: f["share_only"])
        self.assertInvalid(self.check_row(i, lambda a: a.update(est_us=Decimal("1"), est_status="claimed")), "est_us must be null")
        self.assertInvalid(self.check_row(i, lambda a: a.update(needed="cuttable")), "share basis alone")
        # a causal arm lifts the `cuttable` restriction (the prompt: not on that basis ALONE)
        R = self.check_row(i, lambda a: a.update(needed="cuttable", evidence=self.CAUSAL_EV))
        self.assertTrue(R.valid, R.reasons)

    def test_at_floor_ratio_and_none(self):
        hi = self.first_row(lambda r, f: f["ratio_ach"] is not None and f["ratio_ach"] > Decimal("1.05") and not f["floor_none"])
        self.assertInvalid(self.check_row(hi, lambda a: a.update(why_kind="at_floor", falsifier="")), "needs the achievable ratio <= 1.05")
        lo = self.first_row(lambda r, f: f["ratio_ach"] is not None and f["ratio_ach"] <= Decimal("1.05") and not f["floor_none"] and not f["placeholder"])
        R = self.check_row(lo, lambda a: a.update(why_kind="at_floor", falsifier=""))
        self.assertTrue(R.valid, R.reasons)
        nn = self.first_row(lambda r, f: f["floor_none"])
        self.assertInvalid(self.check_row(nn, lambda a: a.update(why_kind="at_floor", falsifier="")), "at_floor is forbidden")

    def test_at_floor_without_ratio(self):
        i = self.first_row(lambda r, f: f["ratio_ach"] is None and not f["floor_none"])
        self.assertInvalid(self.check_row(i, lambda a: a.update(why_kind="at_floor", falsifier="")), "no achievable ratio")

    def test_at_floor_placeholder_needs_nominal_ratio_too(self):
        i = self.first_row(lambda r, f: f["ratio_ach"] is not None and f["ratio_ach"] <= Decimal("1.05") and not f["floor_none"])
        orig = M.row_facts
        try:
            M.row_facts = lambda ctx, j: dict(orig(ctx, j), placeholder=True, ratio_nom_median=Decimal("1.2"))
            self.assertInvalid(self.check_row(i, lambda a: a.update(why_kind="at_floor", falsifier="")), "PLACEHOLDER")
            M.row_facts = lambda ctx, j: dict(orig(ctx, j), placeholder=True, ratio_nom_median=Decimal("1.02"))
            self.assertTrue(self.check_row(i, lambda a: a.update(why_kind="at_floor", falsifier="")).valid)
        finally:
            M.row_facts = orig

    def test_time_moved(self):
        i = self.first_row(lambda r, f: f["moved"])
        self.assertInvalid(self.check_row(i, lambda a: a.update(time_moves_to="")), "time_moves_to must address")
        self.assertInvalid(self.check_row(i, lambda a: a.update(time_moves_to="nowhere")), "needs one sentence")
        self.assertTrue(self.check_row(i, lambda a: a.update(time_moves_to="moves to the next kernel's PDL wait")).valid)
        self.assertTrue(self.check_row(i, lambda a: a.update(time_moves_to="nowhere: both ends are inside this kernel")).valid)


class TestNumbers(Base):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.i = next(i for i, r in enumerate(cls.ctx.rows) if r["row_kind"] == "GROUP" and r.get("us@decode 32 sliding"))
        cls.us = Decimal(cls.ctx.rows[cls.i]["us@decode 32 sliding"])

    def num(self, v, loc="us@decode 32 sliding", src="decode_stack10_agent.csv", unit="us"):
        return {"value": v, "unit": unit, "source": src, "locator": loc}

    def test_number_in_text_must_be_in_numbers(self):
        R = self.check_row(self.i, lambda a: a.update(why_lost="the kernel takes 88.1 us"))
        self.assertInvalid(R, "the number 88.1 is not in `numbers`")

    def test_every_text_field_is_scanned(self):
        for k in ("mechanism", "needed_reason", "how_to_cut", "est_basis"):
            self.assertInvalid(self.check_row(self.i, lambda a: a.update({k: "saves 3.5 us"})), "the number 3.5")

    def test_number_found_at_agent_header_locator(self):
        R = self.check_row(self.i, lambda a: a.update(why_lost=f"takes {self.us} us", numbers=[self.num(self.us)]))
        self.assertTrue(R.valid, R.reasons)

    def test_rounded_number_matches(self):
        v = self.us.quantize(Decimal("0.1"))
        R = self.check_row(self.i, lambda a: a.update(why_lost=f"takes {v} us", numbers=[self.num(v)]))
        self.assertTrue(R.valid, R.reasons)
        # more precise in `numbers` than in the text is fine; less precise in `numbers` than in the text is not
        R = self.check_row(self.i, lambda a: a.update(why_lost=f"takes {self.us} us", numbers=[self.num(self.us.quantize(Decimal("1")))]))
        self.assertFalse(R.valid)

    def test_wrong_value_at_locator_is_a_miss(self):
        R = self.check_row(self.i, lambda a: a.update(why_lost="takes 12345.6 us", numbers=[self.num(Decimal("12345.6"))]))
        self.assertInvalid(R, "numbers[0]")

    def test_unknown_column_unknown_file_and_row_range(self):
        self.assertInvalid(self.check_row(self.i, lambda a: a.update(numbers=[self.num(self.us, loc="no_such_column")])), "no column")
        self.assertInvalid(self.check_row(self.i, lambda a: a.update(numbers=[self.num(self.us, src="no_such_file.csv")])), "source file not found")
        self.assertInvalid(self.check_row(self.i, lambda a: a.update(numbers=[self.num(self.us, loc="row=9999;us@decode 32 sliding")])), "out of range")

    def test_explicit_row_selector(self):
        col = "us@decode 32 sliding"
        j = next((k for k, r in enumerate(self.ctx.rows) if r[col] and Decimal(r[col]) != self.us and not M.matches(self.us, Decimal(r[col]))), None)
        if j is None:
            self.skipTest("no row with a distinct value")
        other = Decimal(self.ctx.rows[j][col])
        R = self.check_row(self.i, lambda a: a.update(numbers=[self.num(other, loc=f"row={j}; {col}")]))
        self.assertTrue(R.valid, R.reasons)
        # without the row clause another row's value is only a weak (any-row) hit: a warning, a miss with --strict
        R = self.check_row(self.i, lambda a: a.update(numbers=[self.num(other)]))
        self.assertTrue(R.valid)
        self.assertTrue(any("weak" in w for w in R.warnings))
        strict = M.Ctx(AGENT, strict=True)
        a = base_answer(strict, self.i)
        a["numbers"] = [self.num(other)]
        self.assertFalse(M.validate_row(strict, self.i, a, M.ident_ints_of(strict.rows[self.i], strict.headers)).valid)
        # a wrong row index is a miss
        wrong = (j + 1) % len(self.ctx.rows)
        if not M.matches(other, Decimal(self.ctx.rows[wrong][col] or "-1")):
            self.assertFalse(self.check_row(self.i, lambda a: a.update(numbers=[self.num(other, loc=f"row={wrong}; {col}")])).valid)

    def test_numeric_csv_row_id_and_shape_column(self):
        num = self.ctx.numeric[0]
        v = Decimal(num["clean_us"])
        R = self.check_row(self.i, lambda a: a.update(numbers=[self.num(v, loc=f"row_id={num['row_id']}; clean_us", src="decode_stack10_numeric.csv")]))
        self.assertTrue(R.valid, R.reasons)
        R = self.check_row(self.i, lambda a: a.update(numbers=[self.num(v + 1000, loc=f"row_id={num['row_id']}; clean_us", src="decode_stack10_numeric.csv")]))
        self.assertInvalid(R, "numbers[0]")

    def test_numeric_csv_identity_rows_with_shape_label(self):
        # GROUP row: the numeric rows of its role / phase, column@shape with the `<load> <layer>` label of the agent header
        r = self.ctx.rows[self.i]
        want = [n for n in self.ctx.numeric if (n["role"], n["phase"], n["op_type"]) == (r["role"], r["phase"], r["op_type"]) and "decode 32" in n["shape"] and "layer=sliding" in n["shape"]]
        v = Decimal(want[0]["clean_us"])
        R = self.check_row(self.i, lambda a: a.update(numbers=[self.num(v, loc="clean_us@decode 32 sliding", src="decode_stack10_numeric.csv")]))
        self.assertTrue(R.valid, R.reasons)
        self.assertTrue(not R.warnings or all("weak" not in w for w in R.warnings), R.warnings)

    def test_json_path(self):
        chk = json.loads((FINAL / "decode_stack10_checks.json").read_text(), parse_float=Decimal, parse_int=Decimal)
        shape = next(iter(chk))
        v = chk[shape]["sol_ns"]
        loc = f"{shape}.sol_ns"
        R = self.check_row(self.i, lambda a: a.update(numbers=[self.num(v, loc=loc, src="decode_stack10_checks.json", unit="ns")]))
        self.assertTrue(R.valid, R.reasons)
        R = self.check_row(self.i, lambda a: a.update(numbers=[self.num(v + 7, loc=loc, src="decode_stack10_checks.json", unit="ns")]))
        self.assertInvalid(R, "holds")
        R = self.check_row(self.i, lambda a: a.update(numbers=[self.num(v, loc=f"{shape}.no_key", src="decode_stack10_checks.json", unit="ns")]))
        self.assertInvalid(R, "not found")
        R = self.check_row(self.i, lambda a: a.update(numbers=[self.num(v, loc=shape, src="decode_stack10_checks.json", unit="ns")]))
        self.assertInvalid(R, "container")

    def test_text_file_line_locator(self):
        md = FINAL / "decode_stack10_agent.md"
        lines = md.read_text().splitlines()
        n = next(k for k, l in enumerate(lines, 1) if l.startswith("| GROUP | moe"))
        v = M.cell_tokens(lines[n - 1])[0]
        R = self.check_row(self.i, lambda a: a.update(numbers=[self.num(v, loc=f"line {n}", src="decode_stack10_agent.md")]))
        self.assertTrue(R.valid, R.reasons)
        R = self.check_row(self.i, lambda a: a.update(numbers=[self.num(Decimal("987654.321"), loc=f"line {n}", src="decode_stack10_agent.md")]))
        self.assertInvalid(R, "does not contain")

    def test_exempt_tokens_in_text(self):
        t = "per rule 4 and TASK.md:97-101, fp8 E4M3 on moe_fused<0> in `okc_attn::attn_prep_kernel<2>`, see 2026-10-31 (section 2)"
        self.assertEqual(M.text_numbers(t), [])
        # integers of the row's own shape name are identifiers, not measurements
        self.assertEqual(M.text_numbers("at decode 32", frozenset({32})), [])
        self.assertEqual([x[0] for x in M.text_numbers("at decode 32 it takes 7.5 us (2x)", frozenset({32}))], ["7.5", "2"])
        self.assertEqual([x[0] for x in M.text_numbers("1) first 3.5 us\n2) second")], ["3.5"])

    def test_matches_rounding(self):
        D = Decimal
        self.assertTrue(M.matches(D("7.14"), D("7.1423")))
        self.assertTrue(M.matches(D("7.15"), D("7.145")))
        self.assertTrue(M.matches(D("7.14"), D("7.145")))
        self.assertFalse(M.matches(D("7.2"), D("7.1423")))
        self.assertTrue(M.matches(D("7"), D("7.4")))
        self.assertFalse(M.matches(D("7.4"), D("7")))
        self.assertTrue(M.matches(D("-0.5"), D("0.5")))


class TestStopRule(Base):
    def test_non_h200_table_is_answered_by_the_error_list_only(self):
        src = AGENT.read_text().replace("stack10 (submit hold)", "stack10 LOCAL (not H200)", 1)
        t = self.dir / "local_agent.csv"
        t.write_text(src)
        ctx = M.Ctx(t)
        self.assertTrue(ctx.non_h200)
        ok = self.write([{"error": "non-H200 table"}], "stop.json")
        F = M.validate_file(ctx, ok)
        self.assertTrue(F.stop and F.file_ok)
        self.assertEqual(self.cli(["validate", str(ok), "--table", str(t)]), 0)
        bad = self.write(all_answers(ctx), "full.json")
        F = M.validate_file(ctx, bad)
        self.assertFalse(F.file_ok)
        self.assertEqual(F.n_valid, 0)

    def test_synthetic_marker(self):
        t = self.dir / "syn_agent.csv"
        t.write_text(AGENT.read_text().replace("stack10 (submit hold)", "SYNTHETIC fixture", 1))
        self.assertTrue(M.Ctx(t).non_h200)

    def test_error_answer_on_an_h200_table_is_invalid(self):
        F = M.validate_file(self.ctx, self.write([{"error": "non-H200 table"}], "err.json"))
        self.assertFalse(F.file_ok)
        self.assertEqual(F.n_valid, 0)
        self.assertIn("stop rule misused", F.reasons[0])


class TestMerge(Base):
    def files(self, *answer_sets, names=None):
        out = []
        for k, a in enumerate(answer_sets):
            label = (names or "ABCD")[k]
            out.append(M.validate_file(self.ctx, self.write(a, f"{label}.json"), label))
        return out

    def variant(self, **kw):
        a = all_answers(self.ctx)
        for i, patch in kw.items():
            a[int(i[1:])].update(patch)
        return a

    def test_agree_is_confirmed(self):
        rows = M.merge(self.ctx, self.files(all_answers(self.ctx), all_answers(self.ctx)))
        self.assertEqual({r["status"] for r in rows}, {"CONFIRMED"})
        self.assertEqual(rows[0]["agreed"], {"why_kind": "untested_hypothesis", "needed": "unknown", "cut_kind": "none"})

    def test_disagree_on_each_of_the_three_labels(self):
        for k, v in (("needed", "cuttable"), ("cut_kind", "fewer_bytes"), ("why_kind", "measured")):
            patch = {k: v}
            if k == "why_kind":
                patch.update(falsifier="", evidence=[{"source": "h200/results/ft1/phase_split/decode/phases_stamps.json", "method": "stamps"}])
            if k == "needed":
                patch.update(evidence=[{"source": "h200/results/ft1/phase_split/decode/phases_stamps.json", "method": "stamps"}])
            files = self.files(all_answers(self.ctx), self.variant(r1=patch))
            rows = M.merge(self.ctx, files)
            self.assertEqual(rows[1]["status"], "DISAGREE", k)
            self.assertIn(f"{k} differs", rows[1]["reason"])
            self.assertEqual(rows[0]["status"], "CONFIRMED")
            self.assertEqual(len(rows[1]["reviewers"]), 2)

    def test_low_confidence_never_confirms(self):
        rows = M.merge(self.ctx, self.files(all_answers(self.ctx), self.variant(r2={"confidence": "low"})))
        self.assertEqual(rows[2]["status"], "DISAGREE")
        self.assertIn("confidence low: B", rows[2]["reason"])
        self.assertEqual(rows[3]["status"], "CONFIRMED")

    def test_no_majority_vote(self):
        rows = M.merge(self.ctx, self.files(all_answers(self.ctx), all_answers(self.ctx), self.variant(r4={"needed": "needed"})))
        self.assertEqual(rows[4]["status"], "DISAGREE")        # 2 of 3 agree: still DISAGREE
        self.assertEqual(len(rows[4]["reviewers"]), 3)
        self.assertEqual(rows[5]["status"], "CONFIRMED")

    def test_invalid_rows_do_not_count(self):
        bad = self.variant(r6={"why_kind": "bogus"})
        rows = M.merge(self.ctx, self.files(all_answers(self.ctx), all_answers(self.ctx), bad))
        self.assertEqual(rows[6]["status"], "CONFIRMED")      # the invalid third answer is ignored (and listed)
        self.assertEqual(rows[6]["n_valid"], 2)
        self.assertEqual([x["reviewer"] for x in rows[6]["invalid"]], ["C"])
        # an invalid answer that WOULD have disagreed does not create a disagreement
        bad2 = self.variant(r7={"needed": "needed", "est_us": "null"})
        rows = M.merge(self.ctx, self.files(all_answers(self.ctx), all_answers(self.ctx), bad2))
        self.assertEqual(rows[7]["status"], "CONFIRMED")

    def test_single_valid_answer_is_unconfirmed_and_none_is_no_valid(self):
        bad = self.variant(r8={"why_kind": "bogus"})
        rows = M.merge(self.ctx, self.files(all_answers(self.ctx), bad))
        self.assertEqual(rows[8]["status"], "UNCONFIRMED")
        rows = M.merge(self.ctx, self.files(bad, bad))
        self.assertEqual(rows[8]["status"], "NO_VALID")
        rows = M.merge(self.ctx, self.files(all_answers(self.ctx)))
        self.assertEqual({r["status"] for r in rows}, {"UNCONFIRMED"})

    def test_reviewer_with_unreadable_file_counts_as_all_invalid(self):
        p = self.dir / "garbage.json"
        p.write_text("not json")
        files = [M.validate_file(self.ctx, self.write(all_answers(self.ctx), "ok.json"), "ok"), M.validate_file(self.ctx, p, "garbage")]
        rows = M.merge(self.ctx, files)
        self.assertEqual({r["status"] for r in rows}, {"UNCONFIRMED"})

    def test_write_files_and_cli(self):
        a1 = self.write(all_answers(self.ctx), "kimi.json")
        a2 = self.write(self.variant(r1={"needed": "needed"}), "ds.json")
        out = self.dir / "out"
        self.assertEqual(self.cli(["merge", f"kimi={a1}", f"deepseek={a2}", "--table", str(AGENT), "--out", str(out)]), 0)
        md, js = out / "merged_decode_stack10.md", out / "merged_decode_stack10.json"
        self.assertTrue(md.is_file() and js.is_file())
        data = json.loads(js.read_text())
        self.assertEqual(data["table_md5"], self.ctx.md5)
        self.assertEqual(data["counts"]["DISAGREE"], 1)
        self.assertEqual(data["counts"]["CONFIRMED"], len(self.ctx.rows) - 1)
        self.assertEqual([r["label"] for r in data["reviewers"]], ["kimi", "deepseek"])
        text = md.read_text()
        self.assertIn("No majority vote", text)
        self.assertIn("### row 1:", text)
        self.assertIn("why_lost:", text)
        self.assertIn("falsifier:", text)
        self.assertIn("**kimi**", text)
        self.assertIn("**deepseek**", text)


if __name__ == "__main__":
    unittest.main()
