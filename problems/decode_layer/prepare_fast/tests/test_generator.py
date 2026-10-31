"""Generator tests: determinism, refusal of production emission, fail-closed anchors, no candidate file ever written."""
import hashlib
import json
import os
import shutil
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pf_fixture as F  # noqa: E402

pf_patch = F.pf_patch


def md5f(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()


class Generator(unittest.TestCase):
    def test_deterministic(self):
        for base in (F.RNX2, F.RNX2W):
            for items in ([1], [3], [1, 3]):
                a = pf_patch.build(base, items)[1].text
                b = pf_patch.build(base, items)[1].text
                self.assertEqual(a, b)

    def test_diag_delta_writes_only_diff_and_manifest(self):
        with tempfile.TemporaryDirectory() as d:
            pf_patch.main(["--base", F.RNX2, "--items", "13", "--mode", "diag-delta", "--outdir", d])
            self.assertEqual(sorted(os.listdir(d)), ["cand_stack10rnx2.pf13.delta.diff", "cand_stack10rnx2.pf13.manifest.json"])
            m = json.load(open(os.path.join(d, "cand_stack10rnx2.pf13.manifest.json")))
            self.assertEqual(m["mode"], "diag-delta")
            self.assertEqual(m["base_md5"], "6e47bc19e6871d9d35e0a66f95344e15")
            self.assertIn("NEEDS_FIX", m["base_status"])
            self.assertTrue(m["kernel_fn_ast_identical"])
            self.assertTrue(m["all_other_top_level_nodes_ast_identical"])

    def test_emit_candidate_refused_on_needs_fix_snapshots_and_unapproved_hashes(self):
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "cand_new.py")
            for base in (F.RNX2, F.RNX2W):
                with self.assertRaises(SystemExit) as cm:
                    pf_patch.main(["--base", base, "--items", "13", "--mode", "emit-candidate", "--out", out, "--outdir", d])
                self.assertIn("REFUSED", str(cm.exception))
                self.assertFalse(os.path.exists(out))
            other = os.path.join(d, "other_base.py")
            shutil.copy(F.RNX2, other)
            with open(other, "a") as f:
                f.write("\n# an unapproved successor\n")
            with self.assertRaises(SystemExit) as cm:
                pf_patch.main(["--base", other, "--items", "13", "--mode", "emit-candidate", "--out", out, "--outdir", d])
            self.assertIn("not in APPROVED_BASES.json", str(cm.exception))
            self.assertFalse(os.path.exists(out))
            self.assertEqual(os.listdir(d), ["other_base.py"])   # not even a diff / manifest on a refusal

    def test_anchor_mismatch_fails_closed(self):
        text = F.Src.from_path(F.RNX2).text
        mut = text.replace("    errs = []\n    np_failed = set()\n", "    errs = []\n    np_failed = set()   # moved\n", 1)
        self.assertNotEqual(mut, text)
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "mut.py")
            open(p, "w").write(mut.replace("    def _build(fn):\n        try:\n            fn()\n", "    def _build(fn):\n        try:\n            fn(  )\n", 1))
            with self.assertRaises(pf_patch.AnchorMismatch):
                pf_patch.build(p, [1])
            with self.assertRaises(pf_patch.AnchorMismatch):   # item 3 alone does not need that anchor: it still applies
                p3 = os.path.join(d, "mut3.py")
                open(p3, "w").write(text.replace("SGLang JIT cache probe", "SGLang jit cache probe", 1))
                pf_patch.build(p3, [3])

    def test_unapproved_emission_never_overwrites(self):
        with tempfile.TemporaryDirectory() as d:
            existing = os.path.join(d, "exists.py")
            open(existing, "w").write("keep")
            rec = os.path.join(pf_patch.HERE, "APPROVED_BASES.json")
            self.assertEqual(json.load(open(rec))["approved"], [])   # nothing approved in this delivery
            with self.assertRaises(SystemExit):
                pf_patch.main(["--base", F.RNX2, "--items", "13", "--mode", "emit-candidate", "--out", existing, "--outdir", d])
            self.assertEqual(open(existing).read(), "keep")

    def test_base_files_untouched(self):
        self.assertEqual(md5f(F.RNX2), "6e47bc19e6871d9d35e0a66f95344e15")
        self.assertEqual(md5f(F.RNX2W), "ae0e81fbe59dafdd818c769df12174a2")


if __name__ == "__main__":
    unittest.main(verbosity=2)
