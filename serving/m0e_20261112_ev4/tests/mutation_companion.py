#!/usr/bin/env python3
"""Mutation test of box/ev1_companion.py (stdlib only): contradictory or malformed JUnit or records must never read as PASS
(cpu, gpu) or CAUGHT (nc). Every mutant is one change to the F1 fixture (tests/fixtures_companion.py: real pytest
documents, the H200 shape), applied to one run's JUnit or records, or to the job's records. A mutant may read PASS / CAUGHT
only if it is in the NEUTRAL whitelist (a change pytest itself makes between runs: times, timestamp, hostname, case
order, a failure's message text), and every NEUTRAL mutant must still read PASS / CAUGHT. Counted: mutants, those that
changed the run's status, unwhitelisted PASS / CAUGHT (must be 0), crashes of the parser (must be 0).
  python3 -I -B serving/m0e_20261112_ev4/tests/mutation_companion.py [--parser PATH]
--parser runs the same mutants against another copy of the parser (the fail-first: companion v3's lets some through
only in its own layout, so this flag is for ev1-layout parsers)."""
import argparse
import importlib.util
import re
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
EV1 = HERE.parent
spec = importlib.util.spec_from_file_location("fixtures_companion", HERE / "fixtures_companion.py")
F = importlib.util.module_from_spec(spec)
spec.loader.exec_module(F)
GOOD = {"cpu": "PASS", "gpu": "PASS", "nc": "CAUGHT"}


def xml_mutants(x: str, run: str):
    """(label, neutral, new_xml) for one run's document."""
    tc = re.findall(r"<testcase [^>]*?(?:/>|>.*?</testcase>)", x, flags=re.S)
    first, mid, last = tc[0], tc[len(tc) // 2], tc[-1]
    suite_open = re.search(r"<testsuite [^>]*>", x).group(0)
    yield "root +tests", False, x.replace('<testsuites name="pytest tests">', '<testsuites name="pytest tests" tests="1">', 1)
    for k, v in (("failures", "0"), ("errors", "0"), ("skipped", "0"), ("time", "1.0"), ("foo", "x")):
        yield f"root +{k}={v}", False, x.replace('<testsuites name="pytest tests">', f'<testsuites name="pytest tests" {k}="{v}">', 1)
    yield "root name changed", False, x.replace('<testsuites name="pytest tests">', '<testsuites name="other">', 1)
    yield "root name dropped", False, x.replace('<testsuites name="pytest tests">', "<testsuites>", 1)
    yield "root is the testsuite", False, re.sub(r"</?testsuites[^>]*>", "", x)
    yield "two testsuites", False, x.replace("</testsuites>", suite_open + "</testsuite></testsuites>")
    yield "suite name changed", False, x.replace('<testsuite name="pytest"', '<testsuite name="other"', 1)
    for k in ("tests", "failures", "errors", "skipped"):
        m = re.search(rf'{k}="(\d+)"', suite_open)
        v = int(m.group(1))
        for nv in (str(v + 1), str(max(v - 1, 0)) if v else "1", f"{v}.0", f"0{v}", f" {v}", "-1", ""):
            if nv != str(v):
                yield f"suite {k}={nv!r}", False, x.replace(suite_open, suite_open.replace(f'{k}="{v}"', f'{k}="{nv}"'), 1)
        yield f"suite {k} dropped", False, x.replace(suite_open, suite_open.replace(f' {k}="{v}"', ""), 1)
    yield "suite +foo", False, x.replace(suite_open, suite_open[:-1] + ' foo="1">', 1)
    yield "suite text", False, x.replace(suite_open, suite_open + "junk", 1)
    yield "case dropped (first)", False, x.replace(first, "", 1)
    yield "case dropped (middle)", False, x.replace(mid, "", 1)
    yield "case dropped (last)", False, x.replace(last, "", 1)
    yield "case duplicated", False, x.replace(first, first + first, 1)
    yield "case renamed", False, x.replace(first, first.replace('name="', 'name="x', 1), 1)
    yield "classname changed", False, x.replace(first, first.replace('classname="', 'classname="x.', 1), 1)
    for tv in ("abc", "-1", "1e-3", "", "inf", "nan"):
        yield f"case time {tv!r}", False, x.replace(first, re.sub(r'time="[^"]*"', f'time="{tv}"', first, count=1), 1)
    yield "case +file", False, x.replace(first, first.replace("<testcase ", '<testcase file="a.py" ', 1), 1)
    yield "case +line", False, x.replace(first, first.replace("<testcase ", '<testcase line="1" ', 1), 1)
    yield "case time dropped", False, x.replace(first, re.sub(r' time="[^"]*"', "", first, count=1), 1)
    passing = next((t for t in tc if t.endswith("/>")), None)
    failing = next((t for t in tc if "<failure" in t), None)
    if passing:
        body = passing[:-2].rstrip()
        for label, inner in (("+failure", "<failure>x</failure>"), ("+error", "<error>x</error>"), ("+skipped", "<skipped>x</skipped>"),
                             ("+failure+error", "<failure>x</failure><error>y</error>"),
                             ("system-out holds a failure (Sol)", "<system-out><failure>failed</failure></system-out>"),
                             ("system-err holds an error", "<system-err><error>e</error></system-err>"),
                             ("failure holds an element", "<failure><x/></failure>"), ("unknown child", "<rerun>r</rerun>"),
                             ("system-out twice", "<system-out>a</system-out><system-out>b</system-out>"),
                             ("system-out attribute", '<system-out k="v">a</system-out>'), ("case text", "text"),
                             ("properties child", "<properties><property name=\"a\" value=\"b\"/></properties>")):
            yield f"passing case {label} (totals unchanged)", False, x.replace(passing, body + ">" + inner + "</testcase>", 1)
    if failing:
        yield "failure outcome +attr", False, x.replace(failing, failing.replace("<failure ", '<failure foo="1" ', 1), 1)
        yield "failure removed (totals unchanged)", False, x.replace(failing, re.sub(r"<failure.*?</failure>", "", failing, flags=re.S), 1)
        yield "failure turned error (totals unchanged)", False, x.replace(
            failing, failing.replace("<failure", "<error").replace("</failure>", "</error>"), 1)
        yield "failure message text changed", True, x.replace(failing, re.sub(r'message="[^"]*"', 'message="other text"', failing, count=1), 1)
    yield "utf-16 with BOM", False, x.replace('encoding="utf-8"', 'encoding="utf-16"', 1).encode("utf-16")
    yield "latin-1 declared", False, x.replace('encoding="utf-8"', 'encoding="iso-8859-1"', 1)
    yield "declaration dropped", False, x.replace('<?xml version="1.0" encoding="utf-8"?>', "", 1)
    yield "utf-8 BOM prepended", False, b"\xef\xbb\xbf" + x.encode()
    yield "DTD with entity", False, x.replace('?>', '?><!DOCTYPE testsuites [<!ENTITY e "x">]>', 1)
    yield "entity used without DTD", False, x.replace(first, first.replace('name="', 'name="&e;', 1), 1)
    yield "comment", False, x.replace(suite_open, suite_open + "<!-- c -->", 1)
    yield "processing instruction", False, x.replace(suite_open, suite_open + "<?pi x?>", 1)
    yield "truncated", False, x[: len(x) // 2]
    yield "empty", False, ""
    yield "not XML", False, "not xml at all"
    yield "trailing text", False, x + "junk"
    yield "second root", False, x + "<testsuites/>"
    yield "invalid UTF-8 byte", False, x.encode().replace(b'name="pytest"', b'name="pyt\xffest"', 1)
    # NEUTRAL: what pytest varies between identical runs
    yield "case times changed", True, re.sub(r'(<testcase [^>]*?)time="[^"]*"', r'\1time="0.123"', x)
    yield "suite time/timestamp/hostname changed", True, x.replace(suite_open, re.sub(
        r'time="[^"]*" timestamp="[^"]*" hostname="[^"]*"', 'time="9.999" timestamp="2026-11-13T00:00:00.000000+00:00" hostname="other"', suite_open), 1)
    yield "cases reordered", True, x.replace(first, "", 1).replace("</testsuite>", first + "</testsuite>", 1)


def record_mutants(run: str, rc: int):
    """(label, neutral, fn(results_dir)) for one run's records (a value equal to the base is no mutant and is skipped)."""
    d = f"40_companion/{run}"
    for v in ("0\n", "1\n", "2\n", "5\n", "124\n", "137\n", "\n", "0 \n", "0\n0\n", "0", "x\n"):
        if v != f"{rc}\n":
            yield f"exitcode {v!r}", False, (lambda r, v=v: (r / d / "exitcode").write_text(v))
    yield "exitcode missing", False, (lambda r: (r / d / "exitcode").unlink())
    for v in ("59\n", "9999\n", "x\n", "60", ""):
        yield f"cap {v!r}", False, (lambda r, v=v: (r / d / "cap").write_text(v))
    yield "cap missing", False, (lambda r: (r / d / "cap").unlink())
    yield "skipped marker", False, (lambda r: (r / d / "skipped").write_text("x\n"))
    yield "log missing", False, (lambda r: (r / d / f"{run}.log").unlink())
    yield "log empty", False, (lambda r: (r / d / f"{run}.log").write_text(""))
    yield "xml missing", False, (lambda r: (r / d / f"{run}_companion.xml").unlink())
    yield "xml oversize", False, (lambda r: (r / d / f"{run}_companion.xml").write_bytes(
        (r / d / f"{run}_companion.xml").read_bytes() + b" " * 16_000_001))
    yield "log changed", True, (lambda r: (r / d / f"{run}.log").write_text("another human-readable log\n"))


def job_mutants():
    n = F.NAME
    yield "patch md5 other", False, (lambda r: (r / "patch_md5.txt").write_text("0" * 32 + "\n"))
    yield "patch md5 no newline", False, (lambda r: (r / "patch_md5.txt").write_text(F.C.PATCH_MD5))
    yield "cuda sha other", False, (lambda r: (r / "cuda_sha256.txt").write_text("0" * 64 + "\n"))
    yield "nc cuda sha = clean", False, (lambda r: (r / "nc_cuda_sha256.txt").write_text(F.C.CUDA_SHA256 + "\n"))
    yield "companion_tests.md5 edited", False, (lambda r: (r / "companion_tests.md5").write_text((r / "companion_tests.md5").read_text() + "x\n"))
    yield "container name other", False, (lambda r: (r / "40_companion/container_name.txt").write_text("m0e2b_1_1\n"))
    yield "container name bad scheme", False, (lambda r: (r / "40_companion/container_name.txt").write_text("other\n"))
    yield "batch_env container_2b other", False, (lambda r: (r / "batch_env.txt").write_text((r / "batch_env.txt").read_text().replace(n, "m0e2b_1_1")))
    yield "batch_env container_2b twice", False, (lambda r: (r / "batch_env.txt").write_text((r / "batch_env.txt").read_text() + "container_2b=m0e2b_1_1\n"))
    yield "batch_env missing", False, (lambda r: (r / "batch_env.txt").unlink())
    yield "create_state: companion unresolved", False, (lambda r: (r / "create_state.txt").write_text(
        (r / "create_state.txt").read_text().replace(f"resolved 2026-11-12T12:00:06Z companion {n}", f"unresolved 2026-11-12T12:00:06Z companion {n}")))
    yield "create_state: companion resolved dropped", False, (lambda r: (r / "create_state.txt").write_text(
        (r / "create_state.txt").read_text().replace(f"resolved 2026-11-12T12:00:06Z companion {n}\n", "")))
    yield "create_state: second companion start", False, (lambda r: (r / "create_state.txt").write_text(
        (r / "create_state.txt").read_text() + f"pending 2026-11-12T12:00:09Z companion {n}\nresolved 2026-11-12T12:00:10Z companion {n}\n"))
    yield "create_state missing", False, (lambda r: (r / "create_state.txt").unlink())
    yield "container_run.rc 1", False, (lambda r: (r / "40_companion/container_run.rc").write_text("1\n"))
    yield "container_id bad", False, (lambda r: (r / "40_companion/container_id.txt").write_text("xyz\n"))
    yield "not_run marker", False, (lambda r: (r / "40_companion/not_run").write_text("x\n"))
    yield "cleanup receipt false (a finding only)", True, (lambda r: (r / "cleanup_receipt.json").write_text('{"verified": false}\n'))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parser", default=str(EV1 / "box/ev1_companion.py"))
    a = ap.parse_args()
    sp = importlib.util.spec_from_file_location("parser_under_test", a.parser)
    P = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(P)
    base = F.base_runs()
    n = changed = bad = crashes = neutral_broken = 0
    bad_list, neutral_list, crash_list = [], [], []

    def one(label, neutral, run, runs, extra=None):
        nonlocal n, changed, bad, crashes, neutral_broken
        n += 1
        try:
            with tempfile.TemporaryDirectory() as td:
                rep = P.judge(F.layout(Path(td), runs, extra=extra))
        except Exception as exc:  # noqa: BLE001
            crashes += 1
            crash_list.append(f"{run}: {label}: {type(exc).__name__}: {exc}"[:200])
            return
        # a run-level mutant must take its run off PASS / CAUGHT (and so Part 1 off PASS); a job-level mutant (the job's
        # identity or container records) must take Part 1 off PASS: it may touch only the runs it concerns
        targets = [run] if run != "job" else list(GOOD)
        sts = {r: rep["runs"][r]["status"] for r in targets}
        good = all(sts[r] == GOOD[r] for r in targets)
        if neutral:
            if not good or rep["verdict"] != "PASS":
                neutral_broken += 1
                neutral_list.append(f"{run}: {label}: {sts}")
        else:
            changed += not good
            leaked = rep["verdict"] == "PASS" if run == "job" else (sts[run] == GOOD[run] or rep["verdict"] == "PASS")
            if leaked:
                bad += 1
                bad_list.append(f"{run}: {label}: {sts} verdict {rep['verdict']}")

    for run in ("cpu", "gpu", "nc"):
        x, rc = base[run]
        for label, neutral, nx in xml_mutants(x, run):
            one(label, neutral, run, {**base, run: (nx, rc)})
        for label, neutral, fn in record_mutants(run, rc):
            one(label, neutral, run, base, fn)
    for label, neutral, fn in job_mutants():
        one(label, neutral, "job", base, fn)
    print(f"mutants {n}; status changed {changed}; unwhitelisted PASS/CAUGHT {bad}; neutral broken {neutral_broken}; crashes {crashes}")
    for s in bad_list[:20] + neutral_list[:20] + crash_list[:20]:
        print("  " + s)
    ok = bad == 0 and crashes == 0 and neutral_broken == 0 and n > 300
    print(f"EV1_COMPANION_MUTATION {'OK' if ok else 'FAIL'}: {n} mutants, {bad} unwhitelisted PASS/CAUGHT, {crashes} crashes")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
