#!/usr/bin/env python3
"""Desk parser for the M0e companion job's FETCHED records (PC only, stdlib only; never part of the box flow).

  python3 -I -B serving/m0e_companion_20261109_v2/tools/desk_companion.py --results <fetched results dir> --out <new dir>

It reads the job's records read-only and writes desk_companion.json and DESK_COMPANION.md into --out (a new or empty
directory, never inside the results). Two runs, judged apart: "gpu" (the companion GPU file, 141 planned cases) and
"cpu" (GPU_RUN.md's CPU check, 72 planned cases). Each run gets one status:
  PASS        a fully consistent record and every planned case passed: the ONLY status that says "<n> passed";
  FAIL        a fully consistent record with at least one failure or error (counts as "failed F, errors E, passed P");
  SKIPPED     a fully consistent record, no failure or error, at least one case skipped;
  INCOMPLETE  anything else, with its reasons.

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
  L  the log: one "test session starts" header; one verbose line per planned case ("<nodeid> OUTCOME", any nodeid
     form), with the JUnit's outcome for that case, and no verbose line for any other case; one final summary line, the
     last non-empty line, with only passed / failed / skipped / error(s) / warning(s), whose counts equal the JUnit's.
  v2 (Sol's re-check of companion v1, finding 1): every line is read in the section pytest prints it in, nothing is
  silently dropped:
  S  result-shaped text (an outcome word at a line's start, or a nodeid followed by an outcome word) appears only where
     it belongs: verbose lines in the run region, "FAILED <nodeid> - ..." / "ERROR <nodeid> - ..." lines in the short
     test summary section, anything inside the FAILURES / ERRORS diagnostic sections (tracebacks, captured output).
     Sections are only ERRORS, FAILURES, warnings summary and short test summary info, each at most once, in that order;
     no "Interrupted" banner.
  F  the diagnostic and summary sections agree with the JUnit: FAILURES present iff failures, ERRORS present iff
     errors, the short summary present iff failures or errors, its FAILED entries exactly the failed cases and its
     ERROR entries exactly the error cases (so an entry naming a case outside the planned inventory is rejected too).
  M  one summary: no other decorated summary line anywhere, no "<n> <outcome> ... in <t>s" fragment outside FAILURES /
     ERRORS.
  C  pytest's "collected N items" line appears once, N equals the planned inventory, nothing deselected.
  R  the exit code agrees with the record: 0 iff no failure and no error; 1 iff at least one.
Job identity (every run INCOMPLETE otherwise): patch_md5.txt is 8c74d628..., cuda_sha256.txt is b3a158ce..., and
companion_tests.md5 equals this packet's manifest (the bytes that ran). The cleanup receipt is reported apart as a finding;
it never changes a run's status.
Exit: 0 both runs PASS; 1 both runs consistent (PASS / FAIL / SKIPPED), not both PASS; 3 any run INCOMPLETE; 2 usage.
"""
import argparse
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
LOG_WORD = {"PASSED": "passed", "FAILED": "failed", "ERROR": "error", "SKIPPED": "skipped"}
OUTCOMES = "PASSED|FAILED|SKIPPED|ERROR|XFAIL|XPASS"
CASE_LINE = re.compile(r"^(\S+::\S+) (" + OUTCOMES + r")(?: |$)")   # verbose: any nodeid form (v2)
RESULTY = re.compile(r"(::\S*\s+(" + OUTCOMES + r")\b)|(^\s*(" + OUTCOMES + r")\b)")   # result-shaped text (v2)
SHORT_LINE = re.compile(r"^(FAILED|ERROR) (\S+::\S+)(?: - .*)?$")                   # short test summary entry (v2)
SECTION_LINE = re.compile(r"^=+ (.+?) =+$")
BANNER_LINE = re.compile(r"^!+ .* !+$")
SUMMARYISH = re.compile(r"\b[0-9]+ (passed|failed|errors?|skipped|xfailed|xpassed|deselected)\b.*\bin [0-9]+(\.[0-9]+)?s\b")
COLLECTED = re.compile(r"\bcollected ([0-9]+) items?\b")
SECTIONS = ("ERRORS", "FAILURES", "warnings summary", "short test summary info")   # pytest's order (v2)
DIAG = ("ERRORS", "FAILURES")
SUMMARY_LINE = re.compile(r"^=+ (.+) in [0-9]+(?:\.[0-9]+)?s(?: \([0-9:]+\))? =+$")
HEADER_LINE = re.compile(r"^=+ test session starts =+$")
SUMMARY_WORDS = {"passed": "passed", "failed": "failed", "skipped": "skipped", "error": "error", "errors": "error",
                 "warning": None, "warnings": None}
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


def parse_log(p: Path, reasons: list):
    """v2: every line is read in its section; returns (verbose per case, summary counts, short-summary entries, sections,
    collected N) or None with the reasons appended."""
    txt, err = read_text(p)
    if err:
        reasons.append(f"L: {err}")
        return None
    lines = txt.splitlines()
    heads = [i for i, ln in enumerate(lines) if HEADER_LINE.match(ln)]
    if len(heads) != 1:
        reasons.append("L: not exactly one 'test session starts' header")
        return None
    nonempty = [i for i, ln in enumerate(lines) if ln.strip()]
    last = nonempty[-1]
    if not SUMMARY_LINE.match(lines[last]):
        reasons.append("L: not exactly one final summary line as the last line of the log")
        return None
    for ln in lines[:heads[0]]:  # anything printed before pytest's header (e.g. an interpreter warning): never results
        if RESULTY.search(ln) or SUMMARYISH.search(ln) or SECTION_LINE.match(ln) or BANNER_LINE.match(ln):
            reasons.append("S: a result-shaped line before the session header")
            return None
    per_case, dup, short, sections, collected = {}, [], [], [], []
    region = "run"
    for ln in lines[heads[0] + 1:last]:
        if SUMMARY_LINE.match(ln) or (region not in DIAG and SUMMARYISH.search(ln)):
            reasons.append("M: a second summary line in the log")
            return None
        if BANNER_LINE.match(ln):
            reasons.append("S: an interrupt banner in the log")
            return None
        m = SECTION_LINE.match(ln)
        if m:
            t = m.group(1)
            order = [SECTIONS.index(x) for x in sections + [t] if x in SECTIONS]
            if t not in SECTIONS or t in sections or order != sorted(order):
                reasons.append(f"S: section {re.sub(r'[0-9]', '#', t[:40])!r} unknown, repeated or out of order")
                return None
            sections.append(t)
            region = t
            continue
        if region in DIAG:
            continue                         # tracebacks and captured output: diagnostic text, kept as it is
        if region == "run":
            v = CASE_LINE.match(ln)
            if v:
                if v.group(1) in per_case:
                    dup.append(v.group(1))
                per_case[v.group(1)] = v.group(2)
                continue
            c = COLLECTED.search(ln)
            if c:
                collected.append((int(c.group(1)), "/" in ln[c.end():] or "deselected" in ln))
        elif region == "short test summary info":
            if not ln.strip():
                continue
            e = SHORT_LINE.match(ln)
            if not e:
                reasons.append(f"S: a short-summary line that is not 'FAILED|ERROR <nodeid> - ...' ({re.sub(r'[0-9]', '#', ln[:60])!r})")
                return None
            short.append((e.group(1), e.group(2)))
            continue
        if RESULTY.search(ln):
            reasons.append(f"S: a result-shaped line outside its section ({region}): {re.sub(r'[0-9]', '#', ln[:80])!r}")
            return None
    if dup:
        reasons.append(f"L: case lines repeated in the log ({len(dup)}: {dup[:3]})")
        return None
    counts = {"passed": 0, "failed": 0, "skipped": 0, "error": 0}
    seen = set()
    for item in SUMMARY_LINE.match(lines[last]).group(1).split(", "):
        m = re.fullmatch(r"(0|[1-9][0-9]*) ([a-z]+)", item)
        norm = (SUMMARY_WORDS[m.group(2)] or "warning") if m and m.group(2) in SUMMARY_WORDS else None
        if norm is None or norm in seen:
            reasons.append(f"L: summary item {re.sub(r'[0-9]', '#', item[:40])!r} is not one of passed / failed / skipped / "
                           "error(s) / warning(s), once each")
            return None
        seen.add(norm)
        if SUMMARY_WORDS.get(m.group(2)):
            counts[norm] = int(m.group(1))
    return per_case, counts, short, sections, collected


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
    log = parse_log(d / f"{run}.log", reasons)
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
        outcome = dict(cases)
        if log:
            per_case, sums, short, sections, collected = log
            node = {ident: nid for nid, ident in plan}
            unplanned = sorted(set(per_case) - set(node.values()))
            if unplanned:
                reasons.append(f"L: case lines for unplanned cases ({len(unplanned)}: {unplanned[:3]})")
            wrong = [nid for ident, nid in node.items()
                     if LOG_WORD.get(per_case.get(nid, ""), "absent") != outcome.get(ident, "absent")]
            if wrong:
                reasons.append(f"L: {len(wrong)} planned cases without a log line matching their JUnit outcome ({wrong[:3]})")
            j = {"passed": count["tests"] - count["failures"] - count["errors"] - count["skipped"],
                 "failed": count["failures"], "skipped": count["skipped"], "error": count["errors"]}
            if sums != j:
                reasons.append(f"L: the log's summary counts {sums} differ from the JUnit counts {j}")
            if len(collected) != 1 or collected[0][0] != len(plan) or collected[0][1]:
                reasons.append(f"C: pytest's collected-items line {[(n, bool(x)) for n, x in collected]} is not once, "
                               f"{len(plan)} items, nothing deselected")
            fails = {node[k] for k, o in cases if o == "failed" and k in node}
            errs = {node[k] for k, o in cases if o == "error" and k in node}
            s_f = [nid for o, nid in short if o == "FAILED"]
            s_e = [nid for o, nid in short if o == "ERROR"]
            if (sorted(s_f) != sorted(fails) or sorted(s_e) != sorted(errs)
                    or ("short test summary info" in sections) != bool(fails or errs)):
                reasons.append(f"F: the short test summary (FAILED {len(s_f)}, ERROR {len(s_e)}) is not exactly the JUnit's "
                               f"failed {len(fails)} and error {len(errs)} cases")
            if ("FAILURES" in sections) != (count["failures"] > 0) or ("ERRORS" in sections) != (count["errors"] > 0):
                reasons.append(f"F: sections {sections} disagree with {count['failures']} failures and {count['errors']} errors")
        if rc is not None and rc in (0, 1) and (rc == 1) != (count["failures"] + count["errors"] > 0):
            reasons.append(f"R: exit {rc} contradicts {count['failures']} failures and {count['errors']} errors")
    if reasons:
        return {"run": run, "status": "INCOMPLETE", "reasons": reasons, "headline": f"{run}: INCOMPLETE"}
    p = count["tests"] - count["failures"] - count["errors"] - count["skipped"]
    if count["failures"] + count["errors"]:
        status = "FAIL"
        head = (f"{run}: FAIL, failed {count['failures']}, errors {count['errors']}, passed {p}, skipped {count['skipped']} "
                f"(of {count['tests']} planned)")
    elif count["skipped"]:
        status = "SKIPPED"
        head = f"{run}: SKIPPED, skipped {count['skipped']}, passed {p} (of {count['tests']} planned)"
    else:
        status = "PASS"
        head = f"{run}: PASS, {p} passed"   # the only headline that says "<n> passed"
    return {"run": run, "status": status, "reasons": [], "headline": head, "exit": rc, "cap_s": cap,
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
