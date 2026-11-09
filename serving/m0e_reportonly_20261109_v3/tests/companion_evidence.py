#!/usr/bin/env python3
"""Fixture helper (tests only): the evidence one COMPLETED pytest run leaves, in the shapes the box writes: the `-v` log
(header, "collected N items", one result line per case, the junitxml note, pytest's final summary line LAST) and the JUnit
file (pytest's xunit2 envelope: <testsuites><testsuite name="pytest" errors failures skipped tests time ...>, one
<testcase classname name time> per case, a <failure> / <error> / <skipped> child for those outcomes). Node ids are the
inventory's (rootdir test/), printed with the `test/` prefix pytest uses relative to the invocation dir.
Used by tests/test_summary.py and by tests/test_ro_lib.py's pytest stub.
"""
from __future__ import annotations

from xml.sax.saxutils import quoteattr

WORD = {"passed": "PASSED", "failed": "FAILED", "error": "ERROR", "skipped": "SKIPPED"}


def classname_of(nodeid: str) -> str:
    return nodeid.split("::")[0].removesuffix(".py").replace("/", ".")


def evidence(planned: list, outcomes: dict | None = None, secs: float = 12.34, xml_name: str = "run.xml") -> tuple:
    """-> (log text, JUnit text, the exit code pytest gives such a run)."""
    outcomes = outcomes or {}
    n = len(planned)
    lines = ["============================= test session starts ==============================",
             "platform linux -- Python 3.12.3, pytest-8.3.4, pluggy-1.5.0 -- /usr/bin/python3",
             "cachedir: (disabled)", "rootdir: /tmp/m0e_ro_tree_Fx7Q/test", "configfile: pytest.ini",
             f"collecting ... collected {n} items", ""]
    for i, nid in enumerate(planned):
        lines.append(f"test/{nid} {WORD[outcomes.get(nid, 'passed')]} [{int(100 * (i + 1) / n):3d}%]")
    c = {k: sum(1 for x in planned if outcomes.get(x, "passed") == k) for k in WORD}
    parts = [f"{c['failed']} failed"] if c["failed"] else []
    parts += [f"{c['passed']} passed"] if c["passed"] else []
    parts += [f"{c['skipped']} skipped"] if c["skipped"] else []
    parts += ["1 warning"]
    parts += [f"{c['error']} error" + ("s" if c["error"] > 1 else "")] if c["error"] else []
    lines += ["", "=============================== warnings summary ===============================",
              "PytestConfigWarning: Unknown config option: asyncio_mode", "",
              f"- generated xml file: /var/tmp/x/20_companion/{xml_name} -",
              f"======================== {', '.join(parts)} in {secs:.2f}s ========================"]
    cases = []
    for nid in planned:
        o = outcomes.get(nid, "passed")
        child = {"failed": "<failure message=\"assert False\">AssertionError</failure>", "error": "<error message=\"setup\">E</error>",
                 "skipped": "<skipped type=\"pytest.skip\" message=\"skipped\">s</skipped>", "passed": ""}[o]
        cases.append(f"<testcase classname={quoteattr(classname_of(nid))} name={quoteattr(nid.split('::', 1)[1])} time=\"0.010\">{child}</testcase>"
                     if child else f"<testcase classname={quoteattr(classname_of(nid))} name={quoteattr(nid.split('::', 1)[1])} time=\"0.010\" />")
    xml = ('<?xml version="1.0" encoding="utf-8"?><testsuites name="pytest tests"><testsuite name="pytest" '
           f'errors="{c["error"]}" failures="{c["failed"]}" skipped="{c["skipped"]}" tests="{n}" time="{secs:.3f}" '
           'timestamp="2026-11-10T09:00:00.000000+00:00" hostname="h200">' + "".join(cases) + "</testsuite></testsuites>")
    rc = 1 if c["failed"] or c["error"] else 0
    return "\n".join(lines) + "\n", xml, rc
