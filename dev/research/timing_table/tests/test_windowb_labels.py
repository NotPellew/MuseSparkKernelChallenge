"""31v label fixes on the FINAL window-B tables (KernelLab 31v rulings 1-3): labels only, read from the built files in windowB_results_2026-10-31/final/.
(Skipped when the final tables are not built.)"""
import csv
import hashlib
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
FINAL = ROOT / "dev/research/windowB_results_2026-10-31/final"
TABLES = ("bf16", "prefill", "attention", "decode_v2bw4", "decode_stack10", "moe")


def rows(p):
    with open(p, newline="") as fh:
        return list(csv.DictReader(fh))


@unittest.skipUnless((FINAL / "MANIFEST.md").is_file(), "final tables not built")
class TestFinalLabels(unittest.TestCase):
    def test_p2_nsys_node_label_and_residual_rows(self):
        for kind in ("agent", "numeric"):
            txt = (FINAL / f"decode_stack10_{kind}.csv").read_text()
            self.assertNotIn("P2 node duration", txt)
            self.assertNotIn("clean event time", txt)
            self.assertIn("P2 nsys node", txt)
        resid = [r for r in rows(FINAL / "decode_stack10_numeric.csv") if r["op_type"] == "residual"]
        self.assertEqual(len(resid), 14)
        for r in resid:
            self.assertIn("descriptive, cross-pass (includes stamp overhead and A/A noise up to 1.7 %)", r["operation"] + r["clean_pass"])
            self.assertIn("P2 nsys node", r["operation"])
        agent_resid = [r for r in rows(FINAL / "decode_stack10_agent.csv") if r["op_type"] == "residual"]
        self.assertTrue(agent_resid)
        for r in agent_resid:
            self.assertIn("descriptive, cross-pass", r["unit_source_note"])
        self.assertIn("P2 nsys node", (FINAL / "decode_stack10_agent.md").read_text())

    def test_other_tables_have_no_residual_label(self):
        for t in TABLES:
            if t != "decode_stack10":
                self.assertNotIn("cross-pass", (FINAL / f"{t}_agent.csv").read_text())

    def test_prefill_header_says_prep_regex_covers_both(self):
        md = (FINAL / "prefill_agent.md").read_text()
        self.assertIn("`attn_prep_kernel<`", md)
        self.assertIn("`<1>` as well as `<2>`", md)
        self.assertIn("prefill_dropped_share_rows.csv", md)

    def test_dropped_share_file_is_separate_descriptive_and_complete(self):
        p = FINAL / "prefill_dropped_share_rows.csv"
        r = rows(p)
        self.assertEqual(len(r), 482)
        self.assertEqual({x["row_kind"] for x in r}, {"in_group_kernel", "unmatched_ncu_block"})
        self.assertTrue(all("DESCRIPTIVE" in x["label"] for x in r))
        self.assertEqual(sum(1 for x in r if x["affected_by_ruling4"].startswith("yes")), 181)       # the 174 + 7 rows of the ruling-4 effect
        # outside the agent CSV: not a column or a row of any agent csv
        for t in TABLES:
            self.assertNotIn("prefill_dropped", (FINAL / f"{t}_agent.csv").read_text())
        # kept + dropped = all ncu_share observations (asserted by the tool); the kept ones are in the numeric table
        kept = sum(1 for x in rows(FINAL / "prefill_numeric.csv") if x["op_type"] == "phase")
        self.assertEqual(kept + len(r), 535)

    def test_gemm_pass_wording(self):
        for f in ("prefill_agent.md", "moe_agent.md", "floors_pass_p4.md", "floors_curves.md"):
            t = (FINAL / f).read_text()
            self.assertNotIn("INVALID (ruling)", t)
        t = (FINAL / "prefill_agent.md").read_text()
        self.assertIn("INSUFFICIENT (8 < 10 busy samples, frozen tool)", t)
        self.assertIn("clock-perturbed (SM 1440-1830 MHz, SW power cap in 3/8 busy samples)", t)
        self.assertNotIn("P4 INVALID (SM 1440-1830", t)

    def test_manifest_lists_each_agent_csv_md5_and_matches_the_files(self):
        m = (FINAL / "MANIFEST.md").read_text()
        for t in TABLES:
            h = hashlib.md5((FINAL / f"{t}_agent.csv").read_bytes()).hexdigest()
            self.assertRegex(m, rf"\| {t} \| {h} \|")
        for f in sorted(FINAL.glob("*")):
            if f.name != "MANIFEST.md":
                h = hashlib.md5(f.read_bytes()).hexdigest()
                self.assertIn(f"| {f.name} | {h} | {f.stat().st_size} |", m)
        self.assertIn("prefill_dropped_share_rows.csv", m)


if __name__ == "__main__":
    unittest.main()
