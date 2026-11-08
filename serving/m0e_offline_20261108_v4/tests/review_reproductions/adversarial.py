import copy
import json
import pathlib
import subprocess
import sys
import tempfile

P = pathlib.Path(sys.argv[1])
sys.path.insert(0, str(P))
sys.path.insert(0, str(P / "tests"))
import plan as R
import summary as S
from fixtures import records


def full_summary(alter):
    with tempfile.TemporaryDirectory() as td:
        out = pathlib.Path(td)
        recs = records()
        for name, record in recs.items():
            (out / f"{name}.json").write_text(json.dumps(record))
            (out / f"{name}.rc").write_text("0")
        warm = {"builds": [
            {"family": f, "defines": b["defines"], "name": b["name"]}
            for f in R.FAMILIES for b in S.__dict__.get("_unused", [])
        ]}
        proof = json.loads((P / "tests/out/device_code_proof.json").read_text())
        warm = {"builds": [
            {"family": f, "defines": b["defines"], "name": b["name"]}
            for f, entry in proof["builds"].items() for b in entry["builds"]
        ]}
        (out / "warm.json").write_text(json.dumps(warm))
        (out / "warm.rc").write_text("0")
        (out / "cleanup_receipt.json").write_text(json.dumps({"container_absent": True, "scratch_absent": True}))
        alter(out)
        proc = subprocess.run([sys.executable, "-B", str(P / "summary.py"), str(out)], capture_output=True, text=True)
        return proc.returncode, json.loads((out / "summary.json").read_text())


def make_all_empty(record, widths):
    for row, t in zip(record["rows"], widths):
        row.update(rows_with_local_route=0, all_empty=True, zero_nonzero=0, mixed=0.0, rejected=None)


results = {}

for name, widths in (("widths", R.WIDTHS), ("handoffs", R.HANDOFFS)):
    record = records()[name]
    make_all_empty(record, widths)
    results[f"{name}_all_empty"] = {"judge": S.judge(name, record), "expected_not": "PASS"}

rc, summary = full_summary(lambda out: [
    make_all_empty(json.loads((out / f"{n}.json").read_text()), R.WIDTHS if n == "widths" else R.HANDOFFS)
    for n in ()
])
# Write the all-empty records explicitly for the real CLI case.
def all_empty_both(out):
    for name, widths in (("widths", R.WIDTHS), ("handoffs", R.HANDOFFS)):
        record = json.loads((out / f"{name}.json").read_text())
        make_all_empty(record, widths)
        (out / f"{name}.json").write_text(json.dumps(record))
rc, summary = full_summary(all_empty_both)
results["all_empty_full_cli"] = {"rc": rc, "overall": summary["verdict"], "widths": summary["checks"]["widths"]["verdict"], "handoffs": summary["checks"]["handoffs"]["verdict"], "expected_not": "PASS"}

record = records()["mutants"]
record["cases"]["drop_second_route"].update(mixed=0.0, rejected="exact-zero violation")
results["mixed_numeric_and_witness"] = {"judge": S.judge("mutants", record), "expected_not": "PASS"}

record = records()["decode-ka"]
record["rows"][0]["nonzero_elements"] = 32 * 4096 + 1
results["decode_impossible_nonzero_count"] = {"judge": S.judge("decode-ka", record), "expected_not": "PASS"}

record = records()["global-scale"]
record["rows"][0]["distinct_scale_experts"] = 33
results["global_impossible_scale_count"] = {"judge": S.judge("global-scale", record), "expected_not": "PASS"}

record = records()["widths"]
record["rows"][0]["launches"] = [[True, "small"]]
results["boolean_chunk_width"] = {"judge": S.judge("widths", record), "expected_not": "PASS"}


def fail_and_remove_rc(out):
    path = out / "widths.json"
    record = json.loads(path.read_text())
    record["rows"][0]["zero_nonzero"] = 1
    path.write_text(json.dumps(record))
    (out / "widths.rc").unlink()
rc, summary = full_summary(fail_and_remove_rc)
results["valid_fail_plus_missing_own_rc"] = {"rc": rc, "overall": summary["verdict"], "widths": summary["checks"]["widths"]["verdict"], "prereg_fail_precedence_expected": "FAIL"}

print(json.dumps(results, indent=2))
