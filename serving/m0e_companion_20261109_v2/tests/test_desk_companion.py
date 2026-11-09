#!/usr/bin/env python3
"""Fixtures, mutants and the fail-first table for tools/desk_companion.py (PC only, stdlib only; no VM, no GPU).

  python3 -I -B serving/m0e_companion_20261109_v2/tests/test_desk_companion.py [--json OUT.json]

Bases (tests/fixtures/real_pytest/, MEASURED: real pytest 9.2.0 runs of the companion's files, CUDA hidden, written in
box/run_m0e.sh comp_stage's layout by tests/record_real_pytest.sh): the GPU file (141 cases, all skipped without CUDA),
GPU_RUN.md's CPU check (72 passed) and a probe file (1 failed, 5 passed, 2 skipped). Derived records are SYNTHETIC:
"gpu_pass" (every GPU case passed: the record a passing H200 run would write, CLAIMED shape) and "gpu_fail3".
  F  fixtures: every defect class of the brief (envelope, duplicates, totals vs cases vs log, inventory, exit code), Sol's
     companion-v1 reproductions (a short-summary FAILED / ERROR line and an off-inventory FAILED line beside an all-pass
     record) and v2's classes (result-shaped lines outside their section, the short summary and the FAILURES / ERRORS
     sections against the JUnit, second or conflicting summaries, the collected count, the section grammar), each built
     so that ONE check is its sole reason; the controls are PASS / FAIL / SKIPPED.
  P  property: only a PASS run's output (json, md, stdout) says "<n> passed"; no FAIL, SKIPPED or INCOMPLETE run does.
  M  mutants: each source edit removes one check; each must flip at least one fixture's status or headline.
  V1 fail-first against companion v1's parser (serving/m0e_companion_20261109/tools/desk_companion.py, loaded read-only):
     Sol's reproductions and every v2 class must get a pass claim ("COMPLETE, <n> passed") there and INCOMPLETE here.
  V  the v15 report-only JUnit reader (serving/m0e_20261109_v15/box/companion.py junit() + findings()), kept from v1.
"""
import copy
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
import types
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
PKT = HERE.parent
REPO = PKT.parents[1]
TOOL = PKT / "tools/desk_companion.py"
FIX = HERE / "fixtures/real_pytest"
V15 = REPO / "serving/m0e_20261109_v15/box/companion.py"
V1TOOL = REPO / "serving/m0e_companion_20261109/tools/desk_companion.py"
RESULTS = []
PASSED_RE = re.compile(r"\b[0-9]+ passed\b")


def check(name, cond, detail=""):
    RESULTS.append(bool(cond))
    print(f"{'OK  ' if cond else 'FAIL'} {name}" + (f"  [{str(detail)[:300]}]" if detail and not cond else ""), flush=True)


def load(src=None, tool=TOOL):
    mod = types.ModuleType("desk_companion")
    mod.__file__ = str(tool)
    exec(compile(src if src is not None else tool.read_text(), str(tool), "exec"), mod.__dict__)
    return mod


# ------------------------------------------------------------------------------------------ records
class Rec:
    """One run's record: the XML tree, the log lines, the exit code and the cap (all editable)."""

    def __init__(self, name):
        d = FIX / name
        self.xml = (d / f"{name}_companion.xml").read_bytes()
        self.log = (d / f"{name}.log").read_text().splitlines()
        self.rc = (d / "exitcode").read_text()
        self.cap = "780\n" if name == "gpu" else "120\n"
        self.extra = {}

    def tree(self):
        return ET.fromstring(self.xml)

    def set_tree(self, root):
        self.xml = b'<?xml version="1.0" encoding="utf-8"?>' + ET.tostring(root)


def summary(counts, secs="1.49s"):
    order = [("failed", "failed"), ("passed", "passed"), ("skipped", "skipped"), ("error", "errors")]
    body = ", ".join(f"{counts[k]} {w}" for k, w in order if counts.get(k))
    return f"=================== {body}, 1 warning in {secs} ===================="


def to_outcomes(rec, outcomes):
    """Rewrite a record so each case has the given outcome (dict name -> passed/failed/error/skipped; others passed)."""
    root = rec.tree()
    suite = root[0]
    n = {"failed": 0, "error": 0, "skipped": 0, "passed": 0}
    for tc in suite:
        for c in list(tc):
            if c.tag in ("failure", "error", "skipped"):
                tc.remove(c)
        o = outcomes.get(tc.get("name"), "passed")
        if o != "passed":
            ET.SubElement(tc, {"failed": "failure", "error": "error", "skipped": "skipped"}[o], message="synthetic")
        n[o] += 1
    suite.set("tests", str(sum(n.values())))
    suite.set("failures", str(n["failed"]))
    suite.set("errors", str(n["error"]))
    suite.set("skipped", str(n["skipped"]))
    rec.set_tree(root)
    word = {"passed": "PASSED", "failed": "FAILED", "error": "ERROR", "skipped": "SKIPPED (synthetic)"}
    out = []
    for ln in rec.log:
        m = re.match(r"^(test/registered/\S+\.py::(\S+)) (PASSED|FAILED|SKIPPED|ERROR)\b.*?(\[\s*[0-9]+%\])$", ln)
        if m:
            ln = f"{m.group(1)} {word[outcomes.get(m.group(2), 'passed')]} {m.group(4)}"
        out.append(ln)
    out[-1] = summary(n)
    node = {m.group(2): m.group(1) for m in (re.match(r"^(test/registered/\S+\.py::(\S+)) ", ln) for ln in out) if m}
    failed = [k for k, o in outcomes.items() if o == "failed"]
    errored = [k for k, o in outcomes.items() if o == "error"]
    diag = []
    if errored:
        diag += ["==================================== ERRORS ===================================="]
        for k in errored:
            diag += [f"______________ ERROR at setup of {k} ______________", "", "E   RuntimeError: synthetic", ""]
    if failed:
        diag += ["=================================== FAILURES ==================================="]
        for k in failed:
            diag += [f"______________ {k} ______________", "", ">       assert False", "E       AssertionError: synthetic", ""]
    if diag:
        w = next(i for i, ln in enumerate(out) if ln.startswith("=") and "warnings summary" in ln)
        out[w:w] = diag
        out[-1:-1] = (["=========================== short test summary info ============================"]
                      + [f"FAILED {node[k]} - AssertionError: synthetic" for k in failed]
                      + [f"ERROR {node[k]} - RuntimeError: synthetic" for k in errored])
    rec.log = out
    rec.rc = "1\n" if n["failed"] + n["error"] else "0\n"
    return rec


def gpu_pass():
    return to_outcomes(Rec("gpu"), {})


def gpu_fail3():
    names = [tc.get("name") for tc in Rec("gpu").tree()[0]]
    return to_outcomes(Rec("gpu"), {names[0]: "failed", names[50]: "failed", names[140]: "failed"})


def write(td: Path, gpu: Rec, cpu: Rec, job=None) -> Path:
    r = Path(tempfile.mkdtemp(dir=td))
    (r / "40_companion").mkdir()
    for name, rec in (("gpu", gpu), ("cpu", cpu)):
        if rec is None:
            continue
        d = r / "40_companion" / name
        d.mkdir()
        files = {"cap": rec.cap, "exitcode": rec.rc, f"{name}_companion.xml": rec.xml,
                 f"{name}.log": None if rec.log is None else "\n".join(rec.log) + "\n"}
        files.update(rec.extra)
        for k, v in files.items():
            if v is None:
                continue
            (d / k).write_bytes(v if isinstance(v, bytes) else v.encode())
    j = {"patch_md5.txt": "8c74d628c594bf6cc44854312005b360\n",
         "cuda_sha256.txt": "b3a158cece92cfef99bc788c259fa288966034465a9573259c8c95c32bff1ab9\n",
         "companion_tests.md5": (PKT / "manifest/companion_tests.md5").read_text(),
         "cleanup_receipt.json": '{"verified": true, "by": "launcher"}\n'}
    j.update(job or {})
    for k, v in j.items():
        if v is None:
            continue
        p = r / k
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(v)
    return r


# ------------------------------------------------------------------------------------------ fixtures
def edit_xml(rec, fn):
    root = rec.tree()
    fn(root)
    rec.set_tree(root)
    return rec


def first_case_line(rec):
    return next(i for i, ln in enumerate(rec.log) if ln.startswith("test/registered/"))


def fx_dup_extra():  # one case repeated as an EXTRA case; totals and log consistent with 142 (the inventory set holds)
    r = gpu_pass()
    root = r.tree()
    root[0].append(copy.deepcopy(root[0][0]))
    root[0].set("tests", "142")
    r.set_tree(root)
    r.log[-1] = summary({"passed": 142})
    return r


def fx_renamed():  # one planned case replaced by an unplanned name in the JUnit; its log line absent; totals consistent
    r = gpu_pass()
    root = r.tree()
    old = root[0][5].get("name")
    root[0][5].set("name", "test_kernel_matches_the_reference[lut-2]")
    r.set_tree(root)
    r.log = [ln for ln in r.log if f"::{old} " not in ln]
    return r


def fx_two_outcomes():  # one case with a failure AND an error; totals counted as one failure (consistent otherwise)
    r = to_outcomes(Rec("gpu"), {"test_kernel_matches_the_reference[lut-1]": "failed"})
    root = r.tree()
    ET.SubElement(root[0][0], "error", message="teardown")
    r.set_tree(root)
    return r


def fx_dtd():  # an otherwise valid record whose suite name comes through an internal entity
    r = gpu_pass()
    s = r.xml.decode()
    s = s.replace('<?xml version="1.0" encoding="utf-8"?>', '<?xml version="1.0" encoding="utf-8"?><!DOCTYPE testsuites [<!ENTITY e "pytest">]>')
    s = s.replace('<testsuite name="pytest"', '<testsuite name="&e;"', 1)
    r.xml = s.encode()
    return r


def fx_log_line(fn):
    r = gpu_pass()
    fn(r)
    return r


def nid(rec, i):
    return [ln.split(" ", 1)[0] for ln in rec.log if ln.startswith("test/registered/")][i]


def before_summary(rec, fn):
    x = fn(rec)
    rec.log[-1:-1] = x if isinstance(x, list) else [x]
    return rec


def fx_insert_before_warnings(rec, lines):
    w = next(i for i, ln in enumerate(rec.log) if ln.startswith("=") and "warnings summary" in ln)
    rec.log[w:w] = lines
    return rec


def section_bounds(rec, title):
    i = next(k for k, ln in enumerate(rec.log) if ln.startswith("=") and f" {title} " in ln)
    j = next((k for k in range(i + 1, len(rec.log)) if rec.log[k].startswith("=")), len(rec.log) - 1)
    return i, j


def fx_drop_section(rec, title):
    i, j = section_bounds(rec, title)
    del rec.log[i:j]
    return rec


def fx_short_swap(other=None):
    r = gpu_fail3()
    i, j = section_bounds(r, "short test summary info")
    k = i + 1
    who = other or nid(r, 1)
    r.log[k] = f"FAILED {who} - AssertionError: synthetic"
    return r


def fx_short_extra(line):
    r = gpu_fail3()
    i, j = section_bounds(r, "short test summary info")
    r.log.insert(j, line)
    return r


def fx_short_first():
    r = gpu_fail3()
    i, j = section_bounds(r, "short test summary info")
    block = r.log[i:j]
    del r.log[i:j]
    return fx_insert_before_warnings(r, block)


def fx_diag_text():
    r = gpu_fail3()
    i, j = section_bounds(r, "FAILURES")
    r.log[i + 1:i + 1] = ["----------------------------- Captured log call ------------------------------",
                          "ERROR    root:test_muse_spark_wgs.py:120 bank mismatch", f"{nid(r, 5)} FAILED (as printed by the test)",
                          "FAILED something the test printed", "3 failed, 1 passed in 0.10s (an inner run's line)"]
    return r


def fx_one_error():
    return to_outcomes(Rec("gpu"), {"test_kernel_matches_the_reference[lut-3]": "error"})


def fixtures():
    """(id, class, sole check letter or None for a control, builder -> (gpu, cpu, job), expected status, expected headline)"""
    C = lambda: Rec("cpu")  # noqa: E731
    F = []

    def add(fid, cls, letter, build, status, head=None, inv=None):
        F.append({"id": fid, "class": cls, "letter": letter, "build": build, "status": status, "head": head, "inv": inv})

    # controls
    add("C1", "control: every GPU case passed (synthetic)", None, lambda: (gpu_pass(), C(), None), "PASS", "gpu: PASS, 141 passed")
    add("C2", "control: 3 GPU cases failed, exit 1, with pytest's FAILURES and short summary (synthetic)", None,
        lambda: (gpu_fail3(), C(), None), "FAIL", "gpu: FAIL, failed 3, errors 0, passed 138, skipped 0 (of 141 planned)")
    add("C3", "control: the REAL recording, every GPU case skipped (no CUDA)", None, lambda: (Rec("gpu"), C(), None), "SKIPPED",
        "gpu: SKIPPED, skipped 141, passed 0 (of 141 planned)")
    add("C4", "control: the REAL CPU recording, 72 passed", None, lambda: (gpu_pass(), C(), None), "PASS", "cpu: PASS, 72 passed")
    add("C5", "control: the REAL probe recording (1 failed, 5 passed, 2 skipped, exit 1; FAILURES, warnings, short summary)", None,
        lambda: (Rec("probe"), C(), None), "FAIL", "gpu: FAIL, failed 1, errors 0, passed 5, skipped 2 (of 8 planned)", inv="probe")
    add("C6", "control: cleanup receipt not verified -> a finding, the runs stay PASS", None,
        lambda: (gpu_pass(), C(), {"cleanup_receipt.json": '{"verified": false}\n'}), "PASS", "gpu: PASS, 141 passed")
    add("C7", "control: a FAIL record whose FAILURES section holds result-shaped diagnostic text (captured log, a nodeid FAILED "
        "line): kept as diagnostic text", None, lambda: (fx_diag_text(), C(), None), "FAIL",
        "gpu: FAIL, failed 3, errors 0, passed 138, skipped 0 (of 141 planned)")
    add("C8", "control: one setup error (ERRORS section, short summary ERROR entry), exit 1", None, lambda: (fx_one_error(), C(), None),
        "FAIL", "gpu: FAIL, failed 0, errors 1, passed 140, skipped 0 (of 141 planned)")
    # J: envelope / well-formed
    add("J1", "XML truncated (not well-formed)", "J", lambda: (setattr_ret(gpu_pass(), "xml", gpu_pass().xml[:-200]), C(), None), "INCOMPLETE")
    add("J2", "a DTD with an internal entity (otherwise valid)", "J", lambda: (fx_dtd(), C(), None), "INCOMPLETE")
    add("J3", "root <testsuite> without the <testsuites> envelope", "J", lambda: (edit_root_unwrap(gpu_pass()), C(), None), "INCOMPLETE")
    add("J4", "the suite is not named pytest", "J", lambda: (edit_xml(gpu_pass(), lambda r: r[0].set("name", "custom")), C(), None), "INCOMPLETE")
    add("J5", "two <testsuite> elements", "J", lambda: (edit_xml(gpu_pass(), lambda r: r.append(ET.Element("testsuite", name="pytest"))), C(), None), "INCOMPLETE")
    add("J6", "a <properties> element inside the suite", "J", lambda: (edit_xml(gpu_pass(), lambda r: r[0].insert(0, ET.Element("properties"))), C(), None), "INCOMPLETE")
    add("J7", "a case without its time attribute", "J", lambda: (edit_xml(gpu_pass(), lambda r: r[0][3].attrib.pop("time")), C(), None), "INCOMPLETE")
    add("J8", "a case with a failure AND an error element", "J", lambda: (fx_two_outcomes(), C(), None), "INCOMPLETE")
    add("J9", "a case with an unexpected child element <rerun>", "J", lambda: (edit_xml(gpu_pass(), lambda r: ET.SubElement(r[0][2], "rerun")), C(), None), "INCOMPLETE")
    add("J10", "JUnit file missing", "J", lambda: (setattr_ret(gpu_pass(), "xml", None), C(), None), "INCOMPLETE")
    # D, T, I
    add("D1", "a duplicate case (an extra copy; totals and log say 142)", "D", lambda: (fx_dup_extra(), C(), None), "INCOMPLETE")
    add("T1", "declared failures=2 with no failure element", "T", lambda: (edit_xml(gpu_pass(), lambda r: r[0].set("failures", "2")), C(), None), "INCOMPLETE")
    add("T2", "declared tests='141.0' (not a decimal integer)", "T", lambda: (edit_xml(gpu_pass(), lambda r: r[0].set("tests", "141.0")), C(), None), "INCOMPLETE")
    add("I1", "one planned case replaced by an unplanned one (log line absent, totals consistent)", "I", lambda: (fx_renamed(), C(), None), "INCOMPLETE")
    add("I2", "the CPU record from a different case list (a GPU record in the CPU slot)", "I+L+C",
        lambda: (gpu_pass(), cpu_slot(gpu_pass()), None), "INCOMPLETE")
    # L
    add("L1", "log missing", "L", lambda: (setattr_ret(gpu_pass(), "log", None), C(), None), "INCOMPLETE")
    add("L2", "the log's summary says 140 passed, 1 failed; the JUnit all passed", "L",
        lambda: (fx_log_line(lambda r: r.log.__setitem__(-1, summary({"passed": 140, "failed": 1}))), C(), None), "INCOMPLETE")
    add("L3", "one case line FAILED while its JUnit case passed (summary consistent)", "L",
        lambda: (fx_log_line(lambda r: r.log.__setitem__(first_case_line(r), r.log[first_case_line(r)].replace(" PASSED ", " FAILED "))), C(), None), "INCOMPLETE")
    add("L4", "a line appended after the summary", "L", lambda: (fx_log_line(lambda r: r.log.append("Killed")), C(), None), "INCOMPLETE")
    add("L5", "the session header missing", "L", lambda: (fx_log_line(lambda r: r.log.__setitem__(0, "")), C(), None), "INCOMPLETE")
    add("L6", "a case line repeated (both PASSED)", "L", lambda: (fx_log_line(lambda r: r.log.insert(first_case_line(r), r.log[first_case_line(r)])), C(), None), "INCOMPLETE")
    add("L7", "a summary word other than passed/failed/skipped/error(s)/warning(s) ('1 xpassed')", "L",
        lambda: (fx_log_line(lambda r: r.log.__setitem__(-1, "======= 141 passed, 1 xpassed in 1.49s =======")), C(), None), "INCOMPLETE")
    add("L8", "a case line for an unplanned case", "L",
        lambda: (fx_log_line(lambda r: r.log.insert(first_case_line(r), "test/registered/kernels/ops/moe/test_muse_spark_wgs.py::test_extra[lut] PASSED [ 0%]")), C(), None), "INCOMPLETE")
    add("L9", "the log truncated (no summary line)", "L", lambda: (fx_log_line(lambda r: r.log.__delitem__(-1)), C(), None), "INCOMPLETE")
    add("L10", "format drift: case lines rootdir-relative (fail closed)", "L",
        lambda: (fx_log_line(lambda r: setattr(r, "log", [ln.removeprefix("test/") for ln in r.log])), C(), None), "INCOMPLETE")
    # X, R
    add("X1", "exit code file missing", "X", lambda: (setattr_ret(gpu_pass(), "rc", None), C(), None), "INCOMPLETE")
    add("X2", "exit code malformed ('0\\n0\\n')", "X", lambda: (setattr_ret(gpu_pass(), "rc", "0\n0\n"), C(), None), "INCOMPLETE")
    add("X3", "exit 124 (timed out) with a complete-looking record", "X", lambda: (setattr_ret(gpu_pass(), "rc", "124\n"), C(), None), "INCOMPLETE")
    add("X4", "exit 5 (no tests collected) with a complete-looking record", "X", lambda: (setattr_ret(gpu_pass(), "rc", "5\n"), C(), None), "INCOMPLETE")
    add("R1", "exit 0 with three failures", "R", lambda: (setattr_ret(gpu_fail3(), "rc", "0\n"), C(), None), "INCOMPLETE")
    add("R2", "exit 1 with every case passed", "R", lambda: (setattr_ret(gpu_pass(), "rc", "1\n"), C(), None), "INCOMPLETE")
    # E
    add("E1", "40_companion/not_run present beside complete records", "E", lambda: (gpu_pass(), C(), {"40_companion/not_run": "not run: x\n"}), "INCOMPLETE")
    add("E2", "gpu/skipped present beside complete records", "E", lambda: (extra(gpu_pass(), "skipped", "skipped: no time\n"), C(), None), "INCOMPLETE")
    add("E3", "cap file missing", "E", lambda: (setattr_ret(gpu_pass(), "cap", None), C(), None), "INCOMPLETE")
    add("E4", "cap 900 s, above the step's 780", "E", lambda: (setattr_ret(gpu_pass(), "cap", "900\n"), C(), None), "INCOMPLETE")
    # ID
    add("ID1", "patch_md5.txt is another patch", "ID", lambda: (gpu_pass(), C(), {"patch_md5.txt": "0" * 32 + "\n"}), "INCOMPLETE")
    add("ID2", "cuda_sha256.txt is another CUDA source", "ID", lambda: (gpu_pass(), C(), {"cuda_sha256.txt": "0" * 64 + "\n"}), "INCOMPLETE")
    add("ID3", "companion_tests.md5 missing", "ID", lambda: (gpu_pass(), C(), {"companion_tests.md5": None}), "INCOMPLETE")
    # v2: Sol's companion-v1 reproductions (an all-pass record otherwise unchanged)
    add("SOL1", "Sol: a short-summary FAILED line for a planned case before the final summary", "S",
        lambda: (before_summary(gpu_pass(), lambda r: f"FAILED {nid(r, 0)} - AssertionError: regression"), C(), None), "INCOMPLETE")
    add("SOL2", "Sol: the same as an ERROR line", "S",
        lambda: (before_summary(gpu_pass(), lambda r: f"ERROR {nid(r, 0)} - AssertionError: regression"), C(), None), "INCOMPLETE")
    add("SOL3", "Sol: an off-inventory verbose FAILED line before the final summary", "S",
        lambda: (before_summary(gpu_pass(), lambda r: "test/other/test_off_inventory.py::test_bad FAILED [100%]"), C(), None), "INCOMPLETE")
    add("S4", "an off-inventory verbose FAILED line among the case lines (outside test/registered/)", "L",
        lambda: (fx_log_line(lambda r: r.log.insert(first_case_line(r), "test/other/test_off_inventory.py::test_bad FAILED [  0%]")), C(), None), "INCOMPLETE")
    add("S5", "an indented verbose FAILED line among the case lines", "S",
        lambda: (fx_log_line(lambda r: r.log.insert(first_case_line(r), "  " + nid(r, 0) + " FAILED [  0%]")), C(), None), "INCOMPLETE")
    add("S6", "an unknown section (=== PASSES ===)", "S",
        lambda: (before_summary(gpu_pass(), lambda r: "==================================== PASSES ===================================="), C(), None), "INCOMPLETE")
    add("S7", "the short summary before the warnings summary (out of order) in a FAIL record", "S", lambda: (fx_short_first(), C(), None), "INCOMPLETE")
    add("S8", "an interrupt banner", "S",
        lambda: (before_summary(gpu_pass(), lambda r: "!!!!!!!!!!!!!!!!!!!! Interrupted: 1 error during collection !!!!!!!!!!!!!!!!!!!!"), C(), None), "INCOMPLETE")
    add("S10", "a short-summary line that is not 'FAILED|ERROR <nodeid> - ...' (pytest -rs form) in a FAIL record", "S",
        lambda: (fx_short_extra("SKIPPED [1] test/registered/kernels/ops/moe/test_muse_spark_wgs.py:40: the WGS kernel is sm_90a only"), C(), None), "INCOMPLETE")
    add("S9", "result-shaped text before the session header", "S",
        lambda: (fx_log_line(lambda r: r.log.insert(0, "FAILED " + nid(r, 0))), C(), None), "INCOMPLETE")
    # v2: the short summary and the diagnostic sections against the JUnit
    add("F1", "a short summary section listing a planned FAILED case while the JUnit passed every case", "F",
        lambda: (before_summary(gpu_pass(), lambda r: ["=========================== short test summary info ============================",
                                                         f"FAILED {nid(r, 0)} - AssertionError: regression"]), C(), None), "INCOMPLETE")
    add("F2", "a FAIL record without its short summary section", "F", lambda: (fx_drop_section(gpu_fail3(), "short test summary info"), C(), None), "INCOMPLETE")
    add("F3", "a FAIL record whose short summary names another planned case for one failure", "F", lambda: (fx_short_swap(), C(), None), "INCOMPLETE")
    add("F4", "a FAIL record whose short summary names an off-inventory case for one failure", "F",
        lambda: (fx_short_swap("test/other/test_off_inventory.py::test_bad"), C(), None), "INCOMPLETE")
    add("F5", "a FAILURES section in an all-pass record", "F",
        lambda: (fx_insert_before_warnings(gpu_pass(), ["=================================== FAILURES ===================================",
                                                        "E       AssertionError: regression"]), C(), None), "INCOMPLETE")
    add("F6", "a FAIL record without its FAILURES section", "F", lambda: (fx_drop_section(gpu_fail3(), "FAILURES"), C(), None), "INCOMPLETE")
    # v2: second or conflicting summaries
    add("M1", "a second decorated summary line (141 passed) before the warnings", "M",
        lambda: (fx_insert_before_warnings(gpu_pass(), ["============================= 141 passed in 1.00s ============================="]), C(), None), "INCOMPLETE")
    add("M2", "a conflicting decorated summary (1 failed, 140 passed) mid-log", "M",
        lambda: (fx_insert_before_warnings(gpu_pass(), ["======================= 1 failed, 140 passed in 1.00s ======================="]), C(), None), "INCOMPLETE")
    add("M3", "a plain summary fragment (1 failed, 140 passed in 2.00s) in the warnings section", "M",
        lambda: (before_summary(gpu_pass(), lambda r: "1 failed, 140 passed in 2.00s"), C(), None), "INCOMPLETE")
    # v2: pytest's collected count
    add("K1", "pytest collected 142 items (the record has 141)", "C",
        lambda: (fx_log_line(lambda r: setattr(r, "log", [ln.replace("collected 141 items", "collected 142 items") for ln in r.log])), C(), None), "INCOMPLETE")
    add("K2", "no collected-items line", "C",
        lambda: (fx_log_line(lambda r: setattr(r, "log", [ln for ln in r.log if "collected 141 items" not in ln])), C(), None), "INCOMPLETE")
    add("K3", "collected 141 items / 1 deselected", "C",
        lambda: (fx_log_line(lambda r: setattr(r, "log", [ln.replace("collected 141 items", "collected 142 items / 1 deselected") for ln in r.log])), C(), None), "INCOMPLETE")
    return F


def setattr_ret(o, k, v):
    setattr(o, k, v)
    return o


def extra(rec, k, v):
    rec.extra[k] = v
    return rec


def edit_root_unwrap(rec):
    root = rec.tree()
    rec.xml = b'<?xml version="1.0" encoding="utf-8"?>' + ET.tostring(root[0])
    return rec


def cpu_slot(rec):
    rec.cap = "120\n"
    return rec


# ------------------------------------------------------------------------------------------ running
def run_fixture(mod, f, td, base=TOOL):
    gpu, cpu, job = f["build"]()
    r = write(td, gpu, cpu, job)
    if f["inv"] == "probe":  # the probe record is judged against its own inventory (the test_probe.py cases)
        names = [tc for tc in ET.fromstring(gpu.xml)[0]]
        inv = Path(td) / "probe_cases.txt"
        inv.write_text("".join(f"test/registered/probe/test_probe.py::{tc.get('name')}\n" for tc in names))
        mod.RUNS = {"gpu": {"cap_max": 780, "cases": str(inv)}, "cpu": dict(mod.RUNS["cpu"])}
    rep = mod.judge(r)
    if f["inv"] == "probe":
        mod.RUNS = load(tool=base).RUNS
    return r, rep


def outcome(f, rep):
    run = "cpu" if f["id"] in ("C4", "I2") else "gpu"
    v = rep["runs"][run]
    letters = {re.match(r"^([A-Z]+):", x).group(1) for x in v["reasons"] if re.match(r"^([A-Z]+):", x)}
    return v["status"], v["headline"], letters, v


def main() -> int:
    out_json = sys.argv[sys.argv.index("--json") + 1] if "--json" in sys.argv else None
    mod = load()
    F = fixtures()
    rows = []
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tds:
        td = Path(tds)
        # ---- F: every fixture on the real parser
        for f in F:
            r, rep = run_fixture(mod, f, td)
            st, head, letters, v = outcome(f, rep)
            ok = st == f["status"] and (f["head"] is None or head == f["head"])
            if f["letter"]:
                ok = ok and letters == set(f["letter"].split("+"))
            if f["id"] == "C6":
                ok = ok and rep["findings"] and rep["exit"] == 0
            check(f"F {f['id']} {f['class']}: {f['status']}" + (f" ({f['letter']} the sole reason)" if f["letter"] else f" ({f['head']})"),
                  ok, (st, head, sorted(letters), v["reasons"][:3]))
            rows.append({"id": f["id"], "class": f["class"], "letter": f["letter"], "desk": st, "desk_headline": head})
        # ---- the CLI end to end on two fixtures: exit codes, outputs outside the results, refusal of a bad --out
        for fid, want in (("C1", 0), ("C2", 1), ("L2", 3)):
            f = next(x for x in F if x["id"] == fid)
            gpu, cpu, job = f["build"]()
            r = write(td, gpu, cpu, job)
            o = td / f"cli_{fid}"
            p = subprocess.run([sys.executable, "-I", "-B", str(TOOL), "--results", str(r), "--out", str(o)], capture_output=True, text=True, timeout=60)
            ok = p.returncode == want and (o / "desk_companion.json").is_file() and (o / "DESK_COMPANION.md").is_file()
            if fid == "L2":
                txt = p.stdout + (o / "DESK_COMPANION.md").read_text() + (o / "desk_companion.json").read_text()
                ok = ok and "gpu: INCOMPLETE" in p.stdout and not PASSED_RE.search(txt.replace("cpu: PASS, 72 passed", ""))
            check(f"CLI {fid}: exit {want}, both outputs written in --out", ok, (p.returncode, p.stdout[-300:], p.stderr[-300:]))
        p = subprocess.run([sys.executable, "-I", "-B", str(TOOL), "--results", str(r), "--out", str(r / "inside")], capture_output=True, text=True, timeout=60)
        check("CLI an --out inside the results dir is refused (exit 2), nothing written", p.returncode == 2 and not (r / "inside").exists(), p.returncode)
        # ---- P: only a PASS run says "<n> passed", anywhere in its output
        bad = []
        for f in F:
            gpu, cpu, job = f["build"]()
            r = write(td, gpu, cpu, job)
            if f["inv"]:
                continue
            rep = mod.judge(r)
            for v in rep["runs"].values():
                if v["status"] != "PASS" and PASSED_RE.search(json.dumps(v) + mod.report_md({"results": "", "runs": {"x": v}, "findings": []})):
                    bad.append(f["id"])
        check("P no FAIL, SKIPPED or INCOMPLETE run's record or report says '<n> passed' (every fixture)", not bad, bad)
        # ---- M: mutants
        src = TOOL.read_text()
        mutants = mutant_edits()
        mres = []
        for mid, cls, a, b in mutants:
            n = src.count(a)
            if n != 1:
                check(f"M {mid} applies exactly once", False, n)
                continue
            mm = load(src.replace(a, b, 1))
            flipped = []
            for f in F:
                try:
                    _, rep = run_fixture(mm, f, td)
                    st, head, letters, v = outcome(f, rep)
                    prop = v["status"] != "PASS" and PASSED_RE.search(json.dumps(v))
                    if st != f["status"] or (f["head"] and head != f["head"]) or prop:
                        flipped.append(f["id"])
                except Exception as exc:  # noqa: BLE001 - a crashing mutant counts as caught, recorded as such
                    flipped.append(f"{f['id']}(crash {type(exc).__name__})")
            check(f"M {mid} {cls}: caught by {flipped[:6]}", bool(flipped), flipped)
            mres.append({"id": mid, "class": cls, "caught_by": flipped})
        # ---- V1: companion v1's parser on the same fixtures (read-only; its own packet's manifests have the same bytes)
        m1 = load(tool=V1TOOL)
        for row, f in zip(rows, F):
            _, rep1 = run_fixture(m1, f, td, base=V1TOOL)
            st1, head1, _, _ = outcome(f, rep1)
            only_pass = re.fullmatch(r"[a-z]+: COMPLETE, [0-9]+ passed", head1) is not None
            row["v1"] = "pass claim" if st1 == "COMPLETE" and only_pass else ("accepted with counts" if st1 == "COMPLETE" else st1)
            row["v1_headline"] = head1
        new = [f["id"] for f in F if f["id"].startswith(("SOL", "S", "F", "M", "K")) and f["status"] == "INCOMPLETE"]
        broken_v1 = [r_["id"] for r_ in rows if r_["id"] in new and r_["v1"] != "INCOMPLETE"]
        held_v1 = [x for x in new if x not in broken_v1]
        per_class = {c: [x for x in broken_v1 if next(f for f in F if f["id"] == x)["letter"] == c] for c in ("S", "F", "M", "C")}
        check(f"V1 fail-first: Sol's 3 reproductions get a pass claim from companion v1's parser and INCOMPLETE here; every v2 "
              f"class (S, F, M, C) has fixtures v1 accepts ({len(broken_v1)}/{len(new)} new fixtures; v1 already rejects {held_v1})",
              all(next(r_ for r_ in rows if r_["id"] == x)["v1"] == "pass claim" for x in ("SOL1", "SOL2", "SOL3"))
              and all(per_class.values()), per_class)
        print("V1 companion v1 accepts, v2 INCOMPLETE: " + ", ".join(f"{x} ({next(r_ for r_ in rows if r_['id'] == x)['v1']})" for x in broken_v1))
        print("V1 both reject: " + ", ".join(held_v1))
        # ---- V: v15's companion.py junit() + findings() on the same fixtures
        spec = importlib.util.spec_from_file_location("v15_companion", V15)
        v15 = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(v15)
        cpu_ok = {"present": True, "cases": 72, "failed": 0, "errors": 0, "skipped": 0, "passed": 72, "non_passing": {}}
        for row, f in zip(rows, F):
            if f["inv"] or f["id"] in ("C4", "I2"):
                row["v15"] = "n/a"
                continue
            gpu, cpu, job = f["build"]()
            r = write(td, gpu, cpu, job)
            d = r / "40_companion/gpu"
            rc = (d / "exitcode").read_text().strip() if (d / "exitcode").exists() else None
            nr = (r / "40_companion/not_run").read_text() if (r / "40_companion/not_run").exists() else None
            sk = (d / "skipped").read_text() if (d / "skipped").exists() else None
            rec = {"not_run": nr, "expected": True, "files_md5_ok": True, "files_md5": {}, "container": None, "container_final": None,
                   "tree_removed": None,
                   "runs": {"gpu_companion": {"not_started": None, "skipped": sk, "rc": rc, "seconds": "1", "cap_s": "780", "log": True,
                                              "junit": v15.junit(d / "gpu_companion.xml"), "timed_out": rc in ("124", "137")},
                            "cpu_companion": {"not_started": None, "skipped": None, "rc": "0", "seconds": "1", "cap_s": "120",
                                              "log": True, "junit": cpu_ok, "timed_out": False}}}
            fnd = v15.findings(rec)
            row["v15"] = "clean" if not fnd else "finding"
        broken = [r_["id"] for r_ in rows if r_["v15"] == "clean" and r_["desk"] == "INCOMPLETE"]
        caught_both = [r_["id"] for r_ in rows if r_["v15"] == "finding" and r_["desk"] == "INCOMPLETE"]
        check("V fail-first: v15's JUnit reader calls at least one defect fixture clean that the desk parser rejects",
              len(broken) > 0, broken)
        check("V controls: v15 calls C1 (all passed) clean, as the desk parser does", next(r_ for r_ in rows if r_["id"] == "C1")["v15"] == "clean")
        print("V v15 clean, desk INCOMPLETE (the old code let these through): " + ", ".join(broken))
        print("V both reject: " + ", ".join(caught_both))
    n = sum(RESULTS)
    print(f"M0E_DESK_COMPANION_TESTS {n}/{len(RESULTS)} OK ({len(F)} fixtures, {len(mres)} mutants)")
    if out_json:
        Path(out_json).write_text(json.dumps({"fixtures": rows, "mutants": mres, "v15_clean_desk_incomplete": broken, "v1_pass_claim": broken_v1,
                                              "both_reject": caught_both, "ok": n == len(RESULTS)}, indent=1) + "\n")
    return 0 if n == len(RESULTS) else 1


def mutant_edits():
    """(id, class, exact text, replacement): each removes one check of tools/desk_companion.py."""
    return [
        ("M1", "J envelope: suite name / count not checked",
         'if root.tag != "testsuites" or len(suites) != 1 or suites[0].tag != "testsuite" or suites[0].get("name") != "pytest":',
         'if root.tag != "testsuites" or not suites:'),
        ("M2", "J DTD / entity refusal removed", 'if b"<!DOCTYPE" in data or b"<!ENTITY" in data:', "if False:"),
        ("M3", "D duplicate cases not checked", "if len(set(keys)) != len(keys):", "if False:"),
        ("M4", "T declared totals not compared", "if declared != count:", "if False:"),
        ("M5", "I inventory not compared", "if missing or extra:", "if False:"),
        ("M6", "L per-case outcomes not compared", "            if wrong:\n", "            if False:\n"),
        ("M7", "L summary counts not compared", "if sums != j:", "if False:"),
        ("M8", "L summary need not be the last line", "    last = nonempty[-1]\n",
         "    last = max((i for i in nonempty if SUMMARY_LINE.match(lines[i])), default=nonempty[-1])\n"),
        ("M9", "X a missing exit code read as 0", '        reasons.append(f"X: exit code not recorded ({err})")\n', "        rc = 0\n"),
        ("M10", "X exit codes other than 0/1 accepted", "elif rc not in (0, 1):", "elif False:"),
        ("M11", "R exit code vs failures not compared", "(rc == 1) != (count[\"failures\"] + count[\"errors\"] > 0)", "False"),
        ("M12", "ID identity not checked", "    ident = identity(results)\n", "    ident = []\n"),
        ("M13", "E not_run / skipped ignored", 'if (results / "40_companion" / "not_run").exists():', "if False:"),
        ("M14", "E cap not range-checked", 'elif not CAP_MIN <= cap <= RUNS[run]["cap_max"]:', "elif False:"),
        ("M15", "J more than one outcome per case accepted", "if bad or len(outs) > 1:", "if bad:"),
        ("M16", "INCOMPLETE headline prints counts",
         '"headline": f"{run}: INCOMPLETE"}', '"headline": f"{run}: INCOMPLETE, {len(junit[1]) if junit else 0} passed"}'),
        ("M17", "L session header not required",
         "    if len(heads) != 1:\n        reasons.append(\"L: not exactly one 'test session starts' header\")\n        return None\n",
         "    heads = heads[:1] or [0]\n"),
        ("M18", "L repeated case lines accepted", "    if dup:\n", "    if False:\n"),
        ("M19", "L unplanned case lines accepted", "            if unplanned:\n", "            if False:\n"),
        ("M20", "L unknown summary words read as warnings",
         'norm = (SUMMARY_WORDS[m.group(2)] or "warning") if m and m.group(2) in SUMMARY_WORDS else None',
         'norm = (SUMMARY_WORDS.get(m.group(2)) or "warning") if m else None'),
        ("M21", "J a case's time not required", "if not cn or not nm or not ok_time:", "if not cn or not nm:"),
        ("M22", "J unexpected case children accepted", "if bad or len(outs) > 1:", "if len(outs) > 1:"),
        ("M23", "E skipped marker ignored", 'if (d / "skipped").exists():', "if False:"),
        ("M24", "S result-shaped lines outside their section accepted (Sol's class)",
         '            reasons.append(f"S: a result-shaped line outside its section ({region}): {re.sub(r\'[0-9]\', \'#\', ln[:80])!r}")\n            return None\n',
         "            pass\n"),
        ("M25", "F the short summary not compared with the JUnit",
         '            if (sorted(s_f) != sorted(fails) or sorted(s_e) != sorted(errs)\n                    or ("short test summary info" in sections) != bool(fails or errs)):\n',
         "            if False:\n"),
        ("M26", "F the FAILURES / ERRORS sections not compared with the JUnit",
         'if ("FAILURES" in sections) != (count["failures"] > 0) or ("ERRORS" in sections) != (count["errors"] > 0):', "if False:"),
        ("M27", "M second / conflicting summaries accepted",
         "        if SUMMARY_LINE.match(ln) or (region not in DIAG and SUMMARYISH.search(ln)):\n", "        if False:\n"),
        ("M28", "C the collected count not compared",
         "if len(collected) != 1 or collected[0][0] != len(plan) or collected[0][1]:", "if False:"),
        ("M29", "S unknown, repeated or out-of-order sections accepted",
         "            if t not in SECTIONS or t in sections or order != sorted(order):\n", "            if False:\n"),
        ("M30", "S interrupt banners accepted",
         '        if BANNER_LINE.match(ln):\n            reasons.append("S: an interrupt banner in the log")',
         '        if False:\n            reasons.append("S: an interrupt banner in the log")'),
        ("M31", "S result-shaped text before the header accepted",
         "        if RESULTY.search(ln) or SUMMARYISH.search(ln) or SECTION_LINE.match(ln) or BANNER_LINE.match(ln):\n", "        if False:\n"),
        ("M32", "a FAIL headline that says '<n> passed'",
         "errors {count['errors']}, passed {p}, skipped", "errors {count['errors']}, {p} passed, skipped"),
        ("M33", "SKIPPED reported as PASS", '    elif count["skipped"]:\n        status = "SKIPPED"', '    elif False:\n        status = "SKIPPED"'),
        ("M34", "S a short-summary line of any shape accepted (skipped as text)",
         '            if not e:\n                reasons.append(f"S: a short-summary line', '            if not e:\n                continue\n                reasons.append(f"S: a short-summary line'),
    ]


if __name__ == "__main__":
    sys.exit(main())
