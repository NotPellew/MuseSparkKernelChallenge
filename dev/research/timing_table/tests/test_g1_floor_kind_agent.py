"""G1 (KernelLab zza): the agent table carries floor_kind / floor_note, and binding_modes never says `bytes` for a row the
numeric table marks floor_kind `none` (latency-bound, ceiling)."""
import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tt import grouping


def _row(shape, label, kind, bind, note="", us=4.5, floor=0.1):
    return {"problem": "decode", "candidate": "x", "op_type": "kernel", "role": "glue", "phase": "", "shape": shape, "_label": label,
            "kernel": "_boundary2", "clean_us": us, "floor_nominal_us": floor, "excess_ratio_nominal": us / floor,
            "gain_nominal_us": us - floor, "gain_achievable_us": us - floor, "binding_nominal": bind, "floor_kind": kind,
            "floor_note": note, "time_moved": "", "time_moved_detail": "", "moved_to_from": "", "row_id": shape,
            "phase_split_source": "", "clean_source": "f.csv", "clean_pass": "clean", "gain_nominal_score_pct": ""}


class G1(unittest.TestCase):
    def test_none_rows_not_labelled_bytes(self):
        rows = [_row("T1", "T1", "none", "bytes", "ceiling, no latency floor"), _row("T8", "T8", "none", "bytes", "ceiling, no latency floor")]
        fn = grouping.agent_table
        self.assertIsNotNone(fn, "grouping entry point not found")
        try:
            out, labels = fn(rows, top_n=10, basis="nominal")
        except TypeError:
            out, labels = fn(rows)
        cols = grouping.agent_columns(labels)
        self.assertIn("floor_kinds", cols)
        self.assertIn("floor_note", cols)
        g = [r for r in out if r["row_kind"] == "GROUP"][0]
        self.assertNotIn("bytes", g["binding_modes"])
        self.assertEqual(g["binding_modes"], "none (ceiling)")
        self.assertEqual(g["floor_kinds"], "none")
        self.assertIn("ceiling, no latency floor", g["floor_note"])

    def test_bytes_rows_keep_binding(self):
        rows = [_row("T1", "T1", "bytes", "bytes", us=10.0, floor=8.0)]
        fn = grouping.agent_table
        try:
            out, labels = fn(rows, top_n=10, basis="nominal")
        except TypeError:
            out, labels = fn(rows)
        g = [r for r in out if r["row_kind"] == "GROUP"][0]
        self.assertEqual(g["binding_modes"], "bytes")


if __name__ == "__main__":
    unittest.main()
