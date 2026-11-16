#!/usr/bin/env python3
"""Mutation test of box/mem_report.py on its INPUTS (v24 memory part, REPORT ONLY; v23's mutation_scorers.py method): every
field of the three clean raw records (tests/fixtures_mem_report.py's clean PASS case) is mutated in turn: deleted, set to
null, a string, a bool, a list, a float for an int, a negative or non-finite number; list fields also lose, repeat or
reorder an element. A mutant may PASS only when the field is one the report does not judge (REPORT_ONLY below); any other
PASS is a false PASS. No mutant may crash the report. CPU, stdlib only.
v25 (Sol's v24 QA, B1: the catalogue above changes types and signs, not values, so it could not see a zeroed reserved):
part 2, the COUNTER mutants. On four non-PASS baselines (line 2a FAIL, line 2b FAIL, line 3 FAIL, line 1 not shown =
INCOMPLETE), every counter of every snapshot of every arm (allocated, reserved, inactive_split_bytes, max_allocated,
max_reserved, free, total, nvml_used) is zeroed, negated (-1 if it was 0), swapped with every other counter of its
snapshot, and swapped with the same counter of every other phase. None may read PASS; none may crash. The same mutants on
the clean PASS records must not crash (their PASS / not-PASS split is printed, not judged: a counter no line uses may
keep a PASS). With M0E_MEM_REPORT_PATH (the runner's fail-first) the same catalogue runs on another report.
v27 (Fable's v25 design call, section 7): on the PASS records the counter mutants are now judged for the inputs of the
three lines only: a mutant that changes allocated, reserved, free or total may not read PASS, unless it is equivalent
within the report's own pre-registered noise tolerance: every derived value of every arm (stranded, SGLang's number, the
device total) within OUTSIDE_TOL (32 MiB) of the clean record's and the hook medians unchanged. Such a mutant cannot be told
from a real record by any rule, and it cannot move a line by more than the tolerance; each is listed and counted, never
hidden. A mutant that changes only diagnostics (the peaks, inactive_split_bytes, nvml_used, nvml_total) is printed, not
judged: they are not certified.
  python3 -I -B serving/m0e_20261116_v29/tests/mutation_mem_report.py"""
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
# fields the report records but does not judge (a mutant of these may keep PASS): per snapshot only its labels (v25: every
# counter is judged now); per record, the descriptive fields (v25: rank is judged, for the residency check)
REPORT_ONLY_SNAP = {"phase", "utc", "nvml_total"}   # v27: NVML's own total is a diagnostic (printed, not certified)
REPORT_ONLY_REC = {"stage", "torch_version", "pytorch_cuda_alloc_conf", "ended_utc"}
COUNTERS = ("allocated", "reserved", "inactive_split_bytes", "max_allocated", "max_reserved", "free", "total", "nvml_used",
            "nvml_total")
INPUTS = {"allocated", "reserved", "free", "total"}   # v27: the counters the three lines are derived from
NOISE_TOL = getattr(MR, "OUTSIDE_TOL", 32 * FX.MiB)   # the report's own pre-registered noise tolerance (v24's report has none)
PHASES = ("P0", "P1", "P2", "P2e")


def is_report_only(path: tuple, label: str = "") -> bool:
    if len(path) >= 4 and path[1] == "snapshots" and path[3] in REPORT_ONLY_SNAP:
        return True
    if len(path) == 4 and path[1] == "snapshots" and path[3] == "nvml_used" and label == "null":   # pynvml missing: allowed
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


def max_move(clean_arms: dict, arms: dict):
    """v27: the largest move of a derived value (stranded, SGLang's number, total) over the arms against the clean record,
    or None if an arm is unusable or a hook median moved (then nothing is equivalent)."""
    if not all(arms.get(a) and clean_arms.get(a) for a in ("stock", "v2c", "v2d")):
        return None
    if any(arms[a]["hook"] != clean_arms[a]["hook"] for a in arms):
        return None
    # the values both reports derive (v24's, which the runner's fail-first control runs this on, has no total per arm)
    return max(abs(arms[a][k] - clean_arms[a][k]) for a in arms for k in ("stranded", "sglang", "total") if k in arms[a] and k in clean_arms[a])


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
            elif is_report_only(path, label):
                pass_ok += 1
            else:
                false_pass += 1
                bad.append(("FALSE PASS", path, label))
    # ---- part 2 (v25): counter mutants on non-PASS baselines (none may read PASS) and on the PASS records (no crash)
    baselines = {"line 2a FAIL": FX.set_sglang("v2d", FX.STOCK_SG + FX.GiB),
                 "line 2b FAIL": FX.set_stranded("v2d", 20 * FX.MiB + FX.GiB),
                 "line 3 FAIL": FX.set_hooks("v2d", [5.0] * 12),
                 "line 1 not shown": FX.set_stranded("v2c", 100 * FX.MiB)}
    want_base = {"line 2a FAIL": "FAIL", "line 2b FAIL": "FAIL", "line 3 FAIL": "FAIL", "line 1 not shown": "INCOMPLETE"}
    n2 = fp2 = cr2 = 0
    pass_split = {"PASS": 0, "not PASS": 0}
    equivalent = []   # v27: input mutants on the PASS records that read PASS within the noise tolerance (listed)
    with tempfile.TemporaryDirectory() as td:
        FX.write(Path(td), FX.clean())
        clean_arms = MR.report(Path(td))["arms"]
    for bname, mk in list(baselines.items()) + [("clean PASS", None)]:
        base_recs = FX.clean()
        if mk:
            mk(base_recs)
        with tempfile.TemporaryDirectory() as td:
            FX.write(Path(td), base_recs)
            st0 = MR.report(Path(td))["status"]
        if mk and st0 != want_base[bname]:
            print(f"baseline {bname} is {st0}, not {want_base[bname]}: no counter mutation test")
            return 1
        for arm in ("stock", "v2c", "v2d"):
            for ph in PHASES:
                for c in COUNTERS:
                    v = base_recs[arm]["snapshots"][ph][c]
                    muts = [("zero", {(ph, c): 0}), ("negate", {(ph, c): -v if v else -1})]
                    muts += [(f"swap {c} <-> {c2}", {(ph, c): base_recs[arm]["snapshots"][ph][c2], (ph, c2): v})
                             for c2 in COUNTERS if c2 != c]
                    muts += [(f"swap {ph} <-> {ph2}", {(ph, c): base_recs[arm]["snapshots"][ph2][c], (ph2, c): v})
                             for ph2 in PHASES if ph2 != ph]
                    for label, setv in muts:
                        if all(base_recs[arm]["snapshots"][a][b] == x for (a, b), x in setv.items()):
                            continue   # a no-op (e.g. zeroing a counter that is already 0)
                        recs = copy.deepcopy(base_recs)
                        for (a, b), x in setv.items():
                            recs[arm]["snapshots"][a][b] = x
                        n2 += 1
                        try:
                            with tempfile.TemporaryDirectory() as td:
                                FX.write(Path(td), recs)
                                rep = MR.report(Path(td))
                                st = rep["status"]
                        except Exception:  # noqa: BLE001
                            cr2 += 1
                            bad.append(("CRASH", bname, arm, ph, c, label, traceback.format_exc()[-300:]))
                            continue
                        if mk is None and not any(b in INPUTS for (_, b) in setv):
                            pass_split["PASS" if st == "PASS" else "not PASS"] += 1   # diagnostics only: not judged
                        elif mk is None and st == "PASS" and (moved := max_move(clean_arms, rep["arms"])) is not None \
                                and moved <= NOISE_TOL:
                            equivalent.append((arm, ph, c, label, moved))
                        elif st == "PASS":
                            fp2 += 1
                            bad.append(("FALSE PASS", bname, arm, ph, c, label))
    print(f"input counter mutants on the PASS records reading PASS within the {NOISE_TOL // FX.MiB}-MiB noise tolerance "
          f"(equivalent, listed): {len(equivalent)}; the largest derived-value move {max((e[4] for e in equivalent), default=0)} B")
    for e in equivalent:
        print("  EQUIVALENT", *e)
    n += n2
    crashes += cr2
    false_pass += fp2
    print(f"counter mutants {n2} on 4 non-PASS baselines and the PASS records: false PASS {fp2}, crashes {cr2}; "
          f"on the PASS records, diagnostics only (not judged): {pass_split}")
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
