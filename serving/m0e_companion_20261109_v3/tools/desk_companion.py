#!/usr/bin/env python3
"""Desk parser for the M0e companion job's FETCHED records (PC only, stdlib only; never part of the box flow).

  python3 -I -B serving/m0e_companion_20261109_v3/tools/desk_companion.py --results <fetched results dir> --out <new dir>

It reads the job's records read-only and writes desk_companion.json and DESK_COMPANION.md into --out (a new or empty
directory, never inside the results). Two runs, judged apart: "gpu" (the companion GPU file, 141 planned cases) and
"cpu" (GPU_RUN.md's CPU check, 72 planned cases).

v3 (T3 decision A, after Sol's re-checks of companion v1 and v2): the verdict comes ONLY from the JUnit XML, parsed
strictly, with the recorded exit code and the identity records. The text log must exist and be non-empty; it is attached
for a human (bytes, md5) and NOT parsed, so no log line can make or block a verdict. Each run gets one status:
  PASS        a consistent JUnit, exit 0, and every planned case passed: the ONLY status that says "<n> passed";
  FAIL        a consistent JUnit with at least one failed or errored case, and exit 1;
  INCOMPLETE  anything else (also: cases skipped and none failed), with its reasons.

Per run (box/run_m0e.sh comp_stage writes 40_companion/<run>/{cap, exitcode, <run>.log, <run>_companion.xml, skipped}):
  E  the step ran: no 40_companion/not_run, no <run>/skipped, and a cap file of one integer within the step's limits.
  X  the exit code is recorded: one line, a decimal integer; 0 or 1 only (124/137 timed out, 2 interrupted, 3 internal
     error, 4 usage, 5 no tests collected, anything else: INCOMPLETE).
  J  the JUnit file is well-formed XML (no DTD or entity declaration, at most 16 MB) with pytest's root envelope:
     <testsuites> holding exactly one <testsuite name="pytest">, whose children are <testcase> elements only, each with a
     classname, a name, a numeric time and at most one outcome element (failure, error or skipped) besides
     system-out / system-err.
  D  no duplicate case (classname, name).
  T  the declared totals (tests, failures, errors, skipped; decimal integers) equal the counted cases.
  I  the cases are exactly the planned inventory (manifest/companion_<run>_cases.txt): none missing, none extra.
  R  the exit code agrees with the record: 0 iff no failure and no error; 1 iff at least one.
  K  skipped cases with no failure: INCOMPLETE (on an H200 a skip means the kernel did not run).
  L  the log exists and is non-empty (attached, not checked).
Job identity (every run INCOMPLETE otherwise): patch_md5.txt is 8c74d628..., cuda_sha256.txt is b3a158ce..., and
companion_tests.md5 equals this packet's manifest (the bytes that ran). The cleanup receipt is reported apart as a finding;
it never changes a run's status.
Exit: 0 both runs PASS; 1 both runs PASS or FAIL, not both PASS; 3 any run INCOMPLETE; 2 usage.
"""
import argparse
import hashlib
import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

PKT = Path(__file__).resolve().parents[1]
PATCH_MD5 = "8c74d628c594bf6cc44854312005b360"
CUDA_SHA256 = "b3a158cece92cfef99bc788c259fa288966034465a9573259c8c95c32bff1ab9"
RUNS = {"gpu": {"cap_max": 780, "cases": "manifest/companion_gpu_cases.txt"},
        "cpu": {"cap_max": 120, "cases": "manifest/companion_cpu_cases.txt"}}
CAP_MIN = 60                      # rp_lib.sh cap_for: no step starts with less than 60 s
MAX_BYTES = 16_000_000
OUTCOME_TAGS = {"failure": "failed", "error": "error", "skipped": "skipped"}
INT = re.compile(r"^(0|[1-9][0-9]*)$")


def read_text(p: Path):
    try:
        if p.stat().st_size > MAX_BYTES:
            return None, f"{p.name} larger than {MAX_BYTES} bytes"
        return p.read_bytes().decode("utf-8"), None
    except FileNotFoundError:
        return None, f"{p.name} missing"
    except (OSError, UnicodeDecodeError) as exc:
        return None, f"{p.name} unreadable ({type(exc).__name__})"


def one_int_line(p: Path):
    txt, err = read_text(p)
    if err:
        return None, err
    if not txt.endswith("\n") or txt.count("\n") != 1 or not INT.match(txt[:-1]):
        return None, f"{p.name} is not one line holding one decimal integer"
    return int(txt[:-1]), None


def planned(run: str) -> list:
    """The planned node ids (log form), and the JUnit identity of each: (classname, name)."""
    out = []
    for line in (PKT / RUNS[run]["cases"]).read_text().splitlines():
        path, name = line.split("::", 1)
        classname = path.removeprefix("test/").removesuffix(".py").replace("/", ".")   # rootdir = test/ (test/pytest.ini)
        out.append((line, (classname, name)))
    return out


def parse_junit(p: Path, reasons: list):
    data = None
    try:
        if p.stat().st_size > MAX_BYTES:
            reasons.append(f"J: {p.name} larger than {MAX_BYTES} bytes")
            return None
        data = p.read_bytes()
    except FileNotFoundError:
        reasons.append(f"J: {p.name} missing")
        return None
    except OSError as exc:
        reasons.append(f"J: {p.name} unreadable ({type(exc).__name__})")
        return None
    if b"<!DOCTYPE" in data or b"<!ENTITY" in data:
        reasons.append("J: the JUnit file carries a DTD or entity declaration")
        return None
    try:
        root = ET.fromstring(data)
    except ET.ParseError as exc:
        reasons.append(f"J: not well-formed XML ({exc})"[:200])
        return None
    suites = list(root)
    if root.tag != "testsuites" or len(suites) != 1 or suites[0].tag != "testsuite" or suites[0].get("name") != "pytest":
        reasons.append(f"J: not pytest's envelope (root <{root.tag}> with {len(suites)} children; want <testsuites> holding "
                       "one <testsuite name=\"pytest\">)")
        return None
    suite = suites[0]
    declared = {}
    for k in ("tests", "failures", "errors", "skipped"):
        v = suite.get(k)
        if v is None or not INT.match(v):
            reasons.append(f"T: declared total {k}={v!r} is not a decimal integer")
            return None
        declared[k] = int(v)
    cases = []
    for tc in suite:
        if tc.tag != "testcase":
            reasons.append(f"J: <testsuite> holds a <{tc.tag}> element (only <testcase> expected)")
            return None
        cn, nm, tm = tc.get("classname"), tc.get("name"), tc.get("time")
        try:
            ok_time = tm is not None and float(tm) >= 0
        except ValueError:
            ok_time = False
        if not cn or not nm or not ok_time:
            reasons.append(f"J: a <testcase> lacks a classname, a name or a numeric time ({cn!r}, {nm!r}, {tm!r})")
            return None
        tags = [c.tag for c in tc]
        bad = [t for t in tags if t not in OUTCOME_TAGS and t not in ("system-out", "system-err")]
        outs = [t for t in tags if t in OUTCOME_TAGS]
        if bad or len(outs) > 1:
            reasons.append(f"J: case {cn}::{nm} has {'unexpected elements ' + str(bad) if bad else 'more than one outcome ' + str(outs)}")
            return None
        cases.append(((cn, nm), OUTCOME_TAGS[outs[0]] if outs else "passed"))
    return declared, cases


def attached_log(p: Path, reasons: list):
    """v3 (T3 decision A): the log must exist and be non-empty; it is attached as human evidence and NOT parsed."""
    try:
        data = p.read_bytes()
    except FileNotFoundError:
        reasons.append(f"L: {p.name} missing")
        return None
    except OSError as exc:
        reasons.append(f"L: {p.name} unreadable ({type(exc).__name__})")
        return None
    if not data:
        reasons.append(f"L: {p.name} is empty")
        return None
    return {"file": p.name, "bytes": len(data), "md5": hashlib.md5(data).hexdigest(), "checked": False}


def judge_run(results: Path, run: str, identity: list) -> dict:
    d = results / "40_companion" / run
    reasons = list(identity)
    if (results / "40_companion" / "not_run").exists():
        txt, _ = read_text(results / "40_companion" / "not_run")
        reasons.append(f"E: the step did not run ({re.sub(r'[0-9]', '#', (txt or '').strip()[:160])})")
    if not (results / "40_companion").is_dir():
        reasons.append("E: no 40_companion directory")
    if (d / "skipped").exists():
        reasons.append("E: the run was skipped (no time left before the stage end)")
    cap, err = one_int_line(d / "cap")
    if err:
        reasons.append(f"E: {err}")
    elif not CAP_MIN <= cap <= RUNS[run]["cap_max"]:
        reasons.append(f"E: cap {cap} s outside [{CAP_MIN}, {RUNS[run]['cap_max']}]")
    rc, err = one_int_line(d / "exitcode")
    if err:
        reasons.append(f"X: exit code not recorded ({err})")
    elif rc not in (0, 1):
        why = {124: "timed out (TERM)", 137: "timed out (KILL)", 2: "interrupted", 3: "internal error", 4: "usage error",
               5: "no tests collected", 143: "terminated"}.get(rc, "not a pytest result")
        reasons.append(f"X: pytest exit {rc}: {why}")
    junit = parse_junit(d / f"{run}_companion.xml", reasons)
    log = attached_log(d / f"{run}.log", reasons)
    count = None
    if junit:
        declared, cases = junit
        keys = [k for k, _ in cases]
        if len(set(keys)) != len(keys):
            reasons.append(f"D: duplicate cases in the JUnit file ({len(keys) - len(set(keys))})")
        count = {"tests": len(cases), "failures": sum(o == "failed" for _, o in cases),
                 "errors": sum(o == "error" for _, o in cases), "skipped": sum(o == "skipped" for _, o in cases)}
        if declared != count:
            reasons.append(f"T: declared totals {declared} differ from the counted cases {count}")
        plan = planned(run)
        want = {ident for _, ident in plan}
        missing, extra = sorted(want - set(keys)), sorted(set(keys) - want)
        if missing or extra:
            reasons.append(f"I: not the planned {len(want)}-case inventory: {len(missing)} missing {missing[:3]}, "
                           f"{len(extra)} extra {extra[:3]}")
        bad = count["failures"] + count["errors"]
        if rc is not None and rc in (0, 1) and (rc == 1) != (bad > 0):
            reasons.append(f"R: exit {rc} contradicts {count['failures']} failures and {count['errors']} errors")
        if not bad and count["skipped"]:
            reasons.append(f"K: {count['skipped']} planned cases skipped and none failed: neither a pass nor a failure")
    if reasons:
        return {"run": run, "status": "INCOMPLETE", "reasons": reasons, "headline": f"{run}: INCOMPLETE", "log": log}
    p = count["tests"] - count["failures"] - count["errors"] - count["skipped"]
    if count["failures"] + count["errors"]:
        status = "FAIL"
        head = (f"{run}: FAIL, failed {count['failures']}, errors {count['errors']}, passed {p}, skipped {count['skipped']} "
                f"(of {count['tests']} planned)")
    else:
        status = "PASS"
        head = f"{run}: PASS, {p} passed"   # the only headline that says "<n> passed": exit 0 and every planned case passed
    return {"run": run, "status": status, "reasons": [], "headline": head, "exit": rc, "cap_s": cap, "log": log,
            "counts": {"passed": p, "failed": count["failures"], "errors": count["errors"], "skipped": count["skipped"]}}


def identity(results: Path) -> list:
    out = []
    for name, want in (("patch_md5.txt", PATCH_MD5), ("cuda_sha256.txt", CUDA_SHA256)):
        txt, err = read_text(results / name)
        if err or txt != want + "\n":
            out.append(f"ID: {name} is not {want[:8]}... ({err or 'other content'})")
    txt, err = read_text(results / "companion_tests.md5")
    if err or txt != (PKT / "manifest/companion_tests.md5").read_text():
        out.append(f"ID: companion_tests.md5 differs from this packet's manifest ({err or 'other content'})")
    return out


def judge(results: Path) -> dict:
    ident = identity(results)
    runs = {r: judge_run(results, r, ident) for r in RUNS}
    findings = []
    txt, err = read_text(results / "cleanup_receipt.json")
    try:
        verified = json.loads(txt).get("verified") is True if txt else False
    except (ValueError, AttributeError):
        verified = False
    if not verified:
        findings.append(f"cleanup receipt not verified ({err or 'verified is not true'}): check the VM")
    if any(v["status"] == "INCOMPLETE" for v in runs.values()):
        code = 3
    else:
        code = 0 if all(v["status"] == "PASS" for v in runs.values()) else 1
    return {"results": str(results), "runs": runs, "findings": findings, "exit": code}


def report_md(rep: dict) -> str:
    out = ["# M0e companion job: desk parse (tools/desk_companion.py)", "", f"Results: `{rep['results']}`", ""]
    for v in rep["runs"].values():
        out.append(f"- **{v['headline']}**")
        out += [f"  - {r}" for r in v["reasons"]]
        lg = v.get("log")
        out.append(f"  - log attached for a human, NOT checked: {lg['file']}, {lg['bytes']} bytes, md5 {lg['md5']}" if lg
                   else "  - no usable log attached")
    out += ["", "Findings (not part of a run's status):"] + ([f"- {f}" for f in rep["findings"]] or ["- none"])
    return "\n".join(out) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    res, out = a.results.resolve(), a.out.resolve()
    if not res.is_dir() or out == res or res in out.parents or (out.exists() and any(out.iterdir())):
        print("usage: --results must be a directory; --out a new or empty directory outside it", file=sys.stderr)
        return 2
    rep = judge(res)
    out.mkdir(parents=True, exist_ok=True)
    (out / "desk_companion.json").write_text(json.dumps(rep, indent=1) + "\n")
    (out / "DESK_COMPANION.md").write_text(report_md(rep))
    for v in rep["runs"].values():
        print(v["headline"] + ("" if not v["reasons"] else ": " + "; ".join(v["reasons"])[:600]))
    for f in rep["findings"]:
        print("FINDING " + f)
    return rep["exit"]


if __name__ == "__main__":
    sys.exit(main())
