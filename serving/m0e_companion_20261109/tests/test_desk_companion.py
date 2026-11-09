#!/usr/bin/env python3
"""Fixtures, mutants and the fail-first table for tools/desk_companion.py (PC only, stdlib only; no VM, no GPU).

  python3 -I -B serving/m0e_companion_20261109/tests/test_desk_companion.py [--json OUT.json]

Bases (tests/fixtures/real_pytest/, MEASURED: real pytest 9.2.0 runs of the companion's files, CUDA hidden, written in
box/run_m0e.sh comp_stage's layout by tests/record_real_pytest.sh): the GPU file (141 cases, all skipped without CUDA),
GPU_RUN.md's CPU check (72 passed) and a probe file (1 failed, 5 passed, 2 skipped). Derived records are SYNTHETIC:
"gpu_pass" (every GPU case passed: the record a passing H200 run would write, CLAIMED shape) and "gpu_fail3".
  F  fixtures: every defect class of the brief (envelope, duplicates, totals vs cases vs log, inventory, exit code) and
     the parser's other checks, each built so that ONE check is its sole reason; the controls are COMPLETE.
  P  property: no INCOMPLETE run's output (json, md, stdout) says "<n> passed".
  M  mutants: each of 22 source edits removes one check; each must flip at least one fixture's status or headline.
  V  fail-first against REAL earlier code: serving/m0e_20261109_v15/box/companion.py's junit() + findings() (the v15
     report-only JUnit reader, imported read-only) on the same fixtures: every fixture it calls clean while the desk
     parser says INCOMPLETE is a defect the old code let through.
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
RESULTS = []
PASSED_RE = re.compile(r"\b[0-9]+ passed\b")


def check(name, cond, detail=""):
    RESULTS.append(bool(cond))
    print(f"{'OK  ' if cond else 'FAIL'} {name}" + (f"  [{str(detail)[:300]}]" if detail and not cond else ""), flush=True)


def load(src=None):
    mod = types.ModuleType("desk_companion")
    mod.__file__ = str(TOOL)
    exec(compile(src if src is not None else TOOL.read_text(), str(TOOL), "exec"), mod.__dict__)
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


def fixtures():
    """(id, class, sole check letter or None for a control, builder -> (gpu, cpu, job), expected status, expected headline)"""
    C = lambda: Rec("cpu")  # noqa: E731
    F = []

    def add(fid, cls, letter, build, status, head=None, inv=None):
        F.append({"id": fid, "class": cls, "letter": letter, "build": build, "status": status, "head": head, "inv": inv})

    # controls
    add("C1", "control: every GPU case passed (synthetic)", None, lambda: (gpu_pass(), C(), None), "COMPLETE", "gpu: COMPLETE, 141 passed")
    add("C2", "control: 3 GPU cases failed, exit 1 (synthetic)", None, lambda: (gpu_fail3(), C(), None), "COMPLETE",
        "gpu: COMPLETE, 138 passed, 3 failed, 0 errors, 0 skipped")
    add("C3", "control: the REAL recording, every GPU case skipped (no CUDA)", None, lambda: (Rec("gpu"), C(), None), "COMPLETE",
        "gpu: COMPLETE, 0 passed, 0 failed, 0 errors, 141 skipped")
    add("C4", "control: the REAL CPU recording, 72 passed", None, lambda: (gpu_pass(), C(), None), "COMPLETE", "cpu: COMPLETE, 72 passed")
    add("C5", "control: the REAL probe recording (1 failed, 5 passed, 2 skipped, exit 1)", None,
        lambda: (Rec("probe"), C(), None), "COMPLETE", "gpu: COMPLETE, 5 passed, 1 failed, 0 errors, 2 skipped", inv="probe")
    add("C6", "control: cleanup receipt not verified -> a finding, the runs stay COMPLETE", None,
        lambda: (gpu_pass(), C(), {"cleanup_receipt.json": '{"verified": false}\n'}), "COMPLETE", "gpu: COMPLETE, 141 passed")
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
    add("I2", "the CPU record from a different case list (a GPU record in the CPU slot)", "I+L",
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
def run_fixture(mod, f, td):
    gpu, cpu, job = f["build"]()
    r = write(td, gpu, cpu, job)
    if f["inv"] == "probe":  # the probe record is judged against its own inventory (the test_probe.py cases)
        names = [tc for tc in ET.fromstring(gpu.xml)[0]]
        inv = Path(td) / "probe_cases.txt"
        inv.write_text("".join(f"test/registered/probe/test_probe.py::{tc.get('name')}\n" for tc in names))
        mod.RUNS = {"gpu": {"cap_max": 780, "cases": str(inv)}, "cpu": dict(mod.RUNS["cpu"])}
    rep = mod.judge(r)
    if f["inv"] == "probe":
        mod.RUNS = load().RUNS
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
                ok = ok and "gpu: INCOMPLETE" in p.stdout and not PASSED_RE.search(txt.replace("cpu: COMPLETE, 72 passed", ""))
            check(f"CLI {fid}: exit {want}, both outputs written in --out", ok, (p.returncode, p.stdout[-300:], p.stderr[-300:]))
        p = subprocess.run([sys.executable, "-I", "-B", str(TOOL), "--results", str(r), "--out", str(r / "inside")], capture_output=True, text=True, timeout=60)
        check("CLI an --out inside the results dir is refused (exit 2), nothing written", p.returncode == 2 and not (r / "inside").exists(), p.returncode)
        # ---- P: no INCOMPLETE run says "<n> passed", anywhere in its output
        bad = []
        for f in F:
            gpu, cpu, job = f["build"]()
            r = write(td, gpu, cpu, job)
            if f["inv"]:
                continue
            rep = mod.judge(r)
            for v in rep["runs"].values():
                if v["status"] == "INCOMPLETE" and PASSED_RE.search(json.dumps(v) + mod.report_md({"results": "", "runs": {"x": v}, "findings": []})):
                    bad.append(f["id"])
        check("P no INCOMPLETE run's record or report says '<n> passed' (every fixture)", not bad, bad)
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
                    prop = v["status"] == "INCOMPLETE" and PASSED_RE.search(json.dumps(v))
                    if st != f["status"] or (f["head"] and head != f["head"]) or prop:
                        flipped.append(f["id"])
                except Exception as exc:  # noqa: BLE001 - a crashing mutant counts as caught, recorded as such
                    flipped.append(f"{f['id']}(crash {type(exc).__name__})")
            check(f"M {mid} {cls}: caught by {flipped[:6]}", bool(flipped), flipped)
            mres.append({"id": mid, "class": cls, "caught_by": flipped})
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
        Path(out_json).write_text(json.dumps({"fixtures": rows, "mutants": mres, "v15_clean_desk_incomplete": broken,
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
        ("M8", "L summary need not be the last line", "if len(sums) != 1 or sums[0] != len(nonempty) - 1:", "if not sums:"),
        ("M9", "X a missing exit code read as 0", '        reasons.append(f"X: exit code not recorded ({err})")\n', "        rc = 0\n"),
        ("M10", "X exit codes other than 0/1 accepted", "elif rc not in (0, 1):", "elif False:"),
        ("M11", "R exit code vs failures not compared", "(rc == 1) != (count[\"failures\"] + count[\"errors\"] > 0)", "False"),
        ("M12", "ID identity not checked", "    ident = identity(results)\n", "    ident = []\n"),
        ("M13", "E not_run / skipped ignored", 'if (results / "40_companion" / "not_run").exists():', "if False:"),
        ("M14", "E cap not range-checked", 'elif not CAP_MIN <= cap <= RUNS[run]["cap_max"]:', "elif False:"),
        ("M15", "J more than one outcome per case accepted", "if bad or len(outs) > 1:", "if bad:"),
        ("M16", "INCOMPLETE headline prints counts",
         '"headline": f"{run}: INCOMPLETE"}', '"headline": f"{run}: INCOMPLETE, {len(junit[1]) if junit else 0} passed"}'),
        ("M17", "L session header not required", "if sum(1 for ln in lines if HEADER_LINE.match(ln)) != 1:", "if False:"),
        ("M18", "L repeated case lines accepted", "    if dup:\n", "    if False:\n"),
        ("M19", "L unplanned case lines accepted", "            if unplanned:\n", "            if False:\n"),
        ("M20", "L unknown summary words read as warnings",
         'norm = (SUMMARY_WORDS[m.group(2)] or "warning") if m and m.group(2) in SUMMARY_WORDS else None',
         'norm = (SUMMARY_WORDS.get(m.group(2)) or "warning") if m else None'),
        ("M21", "J a case's time not required", "if not cn or not nm or not ok_time:", "if not cn or not nm:"),
        ("M22", "J unexpected case children accepted", "if bad or len(outs) > 1:", "if len(outs) > 1:"),
        ("M23", "E skipped marker ignored", 'if (d / "skipped").exists():', "if False:"),
    ]


if __name__ == "__main__":
    sys.exit(main())
