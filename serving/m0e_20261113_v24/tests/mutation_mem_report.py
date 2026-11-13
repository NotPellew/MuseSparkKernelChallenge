#!/usr/bin/env python3
"""Mutation test of box/mem_report.py on its INPUTS (v24 memory part, REPORT ONLY; v23's mutation_scorers.py method): every
field of the three clean raw records (tests/fixtures_mem_report.py's clean PASS case) is mutated in turn: deleted, set to
null, a string, a bool, a list, a float for an int, a negative or non-finite number; list fields also lose, repeat or
reorder an element. A mutant may PASS only when the field is one the report does not judge (REPORT_ONLY below); any other
PASS is a false PASS. No mutant may crash the report. CPU, stdlib only.
  python3 -I -B serving/m0e_20261113_v24/tests/mutation_mem_report.py"""
import copy
import importlib.util
import json
import sys
import tempfile
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("fixtures_mem_report", HERE / "fixtures_mem_report.py")
FX = importlib.util.module_from_spec(spec)
spec.loader.exec_module(FX)
MR = FX.MR
# fields the report records but does not judge (a mutant of these may keep PASS): per snapshot, everything but the three
# raw readings it derives from; per record, the descriptive fields
REPORT_ONLY_SNAP = {"phase", "utc", "inactive_split_bytes", "max_allocated", "max_reserved", "total", "nvml_used"}
REPORT_ONLY_REC = {"stage", "rank", "torch_version", "pytorch_cuda_alloc_conf", "ended_utc"}


def is_report_only(path: tuple) -> bool:
    if len(path) >= 4 and path[1] == "snapshots" and path[3] in REPORT_ONLY_SNAP:
        return True
    if len(path) >= 4 and path[1] == "per_layer" and path[3] == "defines":   # the SC6 count (Opus N2): report only
        return True
    return len(path) >= 2 and path[1] in REPORT_ONLY_REC


def leaves(obj, path=()):
    yield path, obj
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from leaves(v, path + (k,))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from leaves(v, path + (i,))


def get_parent(recs, path):
    o = recs
    for k in path[:-1]:
        o = o[k]
    return o


def mutations(value):
    out = [("null", None), ("string", "x"), ("bool", True), ("list", [1])]
    if isinstance(value, bool):
        out += [("flip", not value)]
    elif isinstance(value, int):
        out += [("float", value + 0.5), ("negative", -abs(value) - 1)]
    elif isinstance(value, float):
        out += [("negative", -abs(value) - 1.0), ("nan", float("nan")), ("inf", float("inf"))]
    elif isinstance(value, list) and value:
        out += [("drop_last", value[:-1]), ("repeat_first", [value[0]] + value), ("reverse", value[::-1]), ("empty", [])]
    elif isinstance(value, dict):
        out += [("empty", {})]
    return out


def main() -> int:
    base = FX.clean()
    with tempfile.TemporaryDirectory() as td:
        FX.write(Path(td), base)
        want = MR.report(Path(td))["status"]
    if want != "PASS":
        print(f"the clean records are not PASS ({want}): no mutation test")
        return 1
    n = not_pass = pass_ok = false_pass = crashes = 0
    bad = []
    for path, value in list(leaves(base)):
        if len(path) < 2:
            continue
        muts = mutations(value) + [("delete", "__DELETE__")]
        for label, new in muts:
            if not (isinstance(new, str) and new == "__DELETE__") and type(new) is type(value) and new == value:
                continue   # a no-op (e.g. null on a field that is already null): not a mutant
            recs = copy.deepcopy(base)
            parent = get_parent(recs, path)
            if new == "__DELETE__":
                if isinstance(parent, dict):
                    del parent[path[-1]]
                else:
                    parent.pop(path[-1])
            else:
                parent[path[-1]] = new
            n += 1
            try:
                with tempfile.TemporaryDirectory() as td:
                    FX.write(Path(td), recs)
                    st = MR.report(Path(td))["status"]
            except Exception:  # noqa: BLE001
                crashes += 1
                bad.append(("CRASH", path, label, traceback.format_exc()[-300:]))
                continue
            if st != "PASS":
                not_pass += 1
            elif is_report_only(path):
                pass_ok += 1
            else:
                false_pass += 1
                bad.append(("FALSE PASS", path, label))
    for b in bad[:20]:
        print(*b)
    print(f"mutants {n}: not PASS {not_pass}, PASS on report-only fields {pass_ok}, false PASS {false_pass}, crashes {crashes}")
    (HERE / "out").mkdir(exist_ok=True)
    (HERE / "out/mutation_mem_report.json").write_text(json.dumps({"mutants": n, "not_pass": not_pass, "pass_report_only": pass_ok,
                                                                    "false_pass": false_pass, "crashes": crashes,
                                                                    "bad": [list(map(str, b)) for b in bad]}, indent=1) + "\n")
    if false_pass or crashes or not_pass == 0:
        print("M0E_MEM_REPORT_MUTATION FAIL")
        return 1
    print(f"M0E_MEM_REPORT_MUTATION OK: {n} mutants, 0 false PASS, 0 crashes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
