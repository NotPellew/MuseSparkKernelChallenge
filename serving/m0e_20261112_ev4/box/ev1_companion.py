#!/usr/bin/env python3
"""ev1 Part 1 verdict: the companion runs' records, parsed strictly (stdlib only; on the box after the cleanup, and on the PC).

  python3 -I ev1_companion.py --results DIR (--write | --out NEW_DIR)

Three runs (box/run_ev1.sh comp_run writes 40_companion/<run>/{cap, exitcode, <run>.log, <run>_companion.xml, skipped}):
  cpu  the seven CPU companion files, 72 planned cases       -> PASS | FAIL | INCOMPLETE
  gpu  the GPU companion file on the H200, 141 planned cases  -> PASS | FAIL | INCOMPLETE
  nc   the negative control: the 47 SC6 cases on the NC tree  -> CAUGHT | NOT_CAUGHT | INCOMPLETE
Part 1: PASS iff cpu PASS, gpu PASS and nc CAUGHT; FAIL iff no run is INCOMPLETE and not PASS; else INCOMPLETE.
Exit: 0 PASS, 1 FAIL, 3 INCOMPLETE, 2 usage. Report only: no stage gates on it (PREREG_ev1.md section 4).

The authority is the JUnit XML with the recorded exit code, the run's records and the job's identity (companion v3's
decision A); the text log must exist and be non-empty and is attached (bytes, md5), NOT parsed. Per run, every rule must
hold, else the run is INCOMPLETE with its reasons:
  E  the step ran: no 40_companion/not_run, no <run>/skipped; <run>/cap one decimal line in [60, the run's nominal cap]
  X  <run>/exitcode one decimal line: 0 or 1 (124/137 timed out, 2 interrupted, 3 internal error, 4 usage, 5 nothing
     collected, anything else: INCOMPLETE)
  J  the JUnit file is pytest's document and nothing else (Sol's companion v3 review, issue 4):
     - at most 16 MB; its bytes start with pytest's declaration <?xml version="1.0" encoding="utf-8"?> and decode as
       strict UTF-8 (so no UTF-16 or other encoding can carry what a byte search misses); parsed by expat with every
       DOCTYPE, entity declaration, processing instruction and comment refused, whatever the encoding;
     - the root is <testsuites name="pytest tests"> with NO other attribute (no aggregate totals that could disagree)
       holding exactly one <testsuite>, whose attributes are among name, tests, errors, failures, skipped, time,
       timestamp, hostname, with name="pytest" and decimal totals;
     - the suite holds <testcase> elements only, each with exactly classname, name and a non-negative numeric time; a
       case's children are among failure, error, skipped, system-out, system-err, each at most once and at most one
       outcome (failure / error / skipped); every child is TEXT ONLY (no element inside system-out, failure, ...);
       outcome attributes among message and type; no text outside the leaves but whitespace
  D  no duplicate case (classname, name)
  T  the suite's declared totals equal the counted cases
  I  the cases are exactly the run's planned inventory (manifest/companion_<run>_cases.txt): none missing, none extra
  R  the exit code agrees with the cases: 0 iff no failure and no error, 1 iff at least one
  K  a skipped case: INCOMPLETE (on the H200 a skip means the kernel did not run)
  L  the log exists and is non-empty (attached, not checked)
Job identity and container evidence (every run INCOMPLETE otherwise; Sol's report-only v3 review, issue 2):
  patch_md5.txt is the v2c patch's; cuda_sha256.txt is b3a158ce... (cpu, gpu) and nc_cuda_sha256.txt the NC tree's
  (nc); companion_tests.md5 is this packet's manifest; 40_companion/container_name.txt names one container in the
  launcher's scheme, equal to batch_env.txt's container_2b; create_state.txt records exactly one start of it as
  "companion", pending then resolved; container_run.rc is 0 and container_id.txt one 64-hex id.
  The cleanup (container_final.txt, container_rm.txt, cleanup_receipt.json) is reported as findings, never a status.
The negative control: CAUGHT iff its records would make it a FAIL under the rules above AND at least one case carries a
<failure> (an assertion: the broken kernel ran and was caught); a FAIL from errors alone is INCOMPLETE (the control's
kernel may never have run); a PASS is NOT_CAUGHT. A run's headline says "<n> passed" only when it is a PASS.
"""
import argparse
import hashlib
import json
import re
import sys
import xml.parsers.expat
from pathlib import Path

PKT = Path(__file__).resolve().parents[1]
PATCH_MD5 = "75f5bab8c5508f7b3e2645d2ce5fa42a"
CUDA_SHA256 = "b3a158cece92cfef99bc788c259fa288966034465a9573259c8c95c32bff1ab9"
NC_CUDA_SHA256 = "c7966bbe128003820804f4166c4566d2fb73c2383f9ee386bc38f1889266c82f"
RUNS = {"cpu": {"cap_max": 120, "cases": "manifest/companion_cpu_cases.txt", "kind": "suite", "cuda": "cuda_sha256.txt"},
        "gpu": {"cap_max": 600, "cases": "manifest/companion_gpu_cases.txt", "kind": "suite", "cuda": "cuda_sha256.txt"},
        "nc": {"cap_max": 240, "cases": "manifest/companion_nc_cases.txt", "kind": "control", "cuda": "nc_cuda_sha256.txt"}}
CUDA_WANT = {"cuda_sha256.txt": CUDA_SHA256, "nc_cuda_sha256.txt": NC_CUDA_SHA256}
CAP_MIN = 60                      # run_ev1.sh cap_until: no run starts with less than 60 s
MAX_BYTES = 16_000_000
DECL = b'<?xml version="1.0" encoding="utf-8"?>'
OUTCOMES = {"failure": "failed", "error": "error", "skipped": "skipped"}
LEAVES = set(OUTCOMES) | {"system-out", "system-err"}
SUITE_ATTRS = {"name", "tests", "errors", "failures", "skipped", "time", "timestamp", "hostname"}
INT = re.compile(r"^(0|[1-9][0-9]*)$")
CNAME = re.compile(r"^m0e2b_[0-9]+_[0-9]+$")
TS = r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z"


class Bad(Exception):
    pass


def read_text(p: Path):
    try:
        if p.stat().st_size > MAX_BYTES:
            return None, f"{p.name} larger than {MAX_BYTES} bytes"
        return p.read_bytes().decode("utf-8"), None
    except FileNotFoundError:
        return None, f"{p.name} missing"
    except (OSError, UnicodeDecodeError) as exc:
        return None, f"{p.name} unreadable ({type(exc).__name__})"


def one_line(p: Path, pattern=INT):
    txt, err = read_text(p)
    if err:
        return None, err
    if not txt.endswith("\n") or txt.count("\n") != 1 or not pattern.match(txt[:-1]):
        return None, f"{p.name} is not one line of the expected form"
    return txt[:-1], None


def planned(run: str) -> list:
    """The planned node ids (rootdir-relative) and each one's JUnit identity (classname, name)."""
    out = []
    for line in (PKT / RUNS[run]["cases"]).read_text().splitlines():
        path, name = line.split("::", 1)
        out.append((line, (path.removesuffix(".py").replace("/", "."), name)))   # rootdir = test/ (test/pytest.ini)
    return out


class Node:
    __slots__ = ("tag", "attrs", "kids", "text")

    def __init__(self, tag, attrs):
        self.tag, self.attrs, self.kids, self.text = tag, attrs, [], ""


def parse_xml(data: bytes) -> Node:
    """pytest's JUnit document, strictly: the exact declaration, strict UTF-8, no DTD / entity / PI / comment."""
    if not data.startswith(DECL):
        raise Bad("does not start with pytest's declaration <?xml version=\"1.0\" encoding=\"utf-8\"?>")
    try:
        data.decode("utf-8", errors="strict")
    except UnicodeDecodeError:
        raise Bad("not strict UTF-8") from None
    p = xml.parsers.expat.ParserCreate(encoding="utf-8")
    p.SetParamEntityParsing(xml.parsers.expat.XML_PARAM_ENTITY_PARSING_NEVER)
    stack, root = [], []

    def refuse(what):
        def h(*_a):
            raise Bad(f"the document carries {what}")
        return h

    p.StartDoctypeDeclHandler = refuse("a DOCTYPE")
    p.EntityDeclHandler = refuse("an entity declaration")
    p.UnparsedEntityDeclHandler = refuse("an entity declaration")
    p.NotationDeclHandler = refuse("a notation declaration")
    p.ElementDeclHandler = refuse("an element declaration")
    p.AttlistDeclHandler = refuse("an attribute-list declaration")
    p.ProcessingInstructionHandler = refuse("a processing instruction")
    p.CommentHandler = refuse("a comment")
    p.ExternalEntityRefHandler = refuse("an external entity reference")
    p.SkippedEntityHandler = refuse("an undefined entity")

    def start(tag, attrs):
        n = Node(tag, dict(attrs))
        if stack:
            stack[-1].kids.append(n)
        elif root:
            raise Bad("more than one root element")
        else:
            root.append(n)
        stack.append(n)

    def end(_tag):
        stack.pop()

    def chars(s):
        if not stack:
            if s.strip():
                raise Bad("text outside the root element")
            return
        stack[-1].text += s

    p.StartElementHandler, p.EndElementHandler, p.CharacterDataHandler = start, end, chars
    try:
        p.Parse(data, True)
    except xml.parsers.expat.ExpatError as exc:
        raise Bad(f"not well-formed XML ({exc})"[:200]) from None
    if not root:
        raise Bad("no root element")
    return root[0]


def parse_junit(p: Path, reasons: list):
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
    try:
        root = parse_xml(data)
        if root.tag != "testsuites" or root.attrs != {"name": "pytest tests"} or root.text.strip():
            raise Bad(f"root <{root.tag}> {sorted(root.attrs)}: want <testsuites name=\"pytest tests\"> with no other attribute")
        if len(root.kids) != 1 or root.kids[0].tag != "testsuite":
            raise Bad(f"<testsuites> holds {[k.tag for k in root.kids][:4]}: want exactly one <testsuite>")
        suite = root.kids[0]
        extra = set(suite.attrs) - SUITE_ATTRS
        if extra or suite.attrs.get("name") != "pytest" or suite.text.strip():
            raise Bad(f"<testsuite> attributes {sorted(suite.attrs)} / name {suite.attrs.get('name')!r} / text")
        declared = {}
        for k in ("tests", "failures", "errors", "skipped"):
            v = suite.attrs.get(k)
            if v is None or not INT.match(v):
                raise Bad(f"T: declared total {k}={v!r} is not a decimal integer")
            declared[k] = int(v)
        cases = []
        for tc in suite.kids:
            if tc.tag != "testcase":
                raise Bad(f"<testsuite> holds a <{tc.tag}> element (only <testcase> expected)")
            if set(tc.attrs) != {"classname", "name", "time"} or tc.text.strip():
                raise Bad(f"a <testcase> with attributes {sorted(tc.attrs)} (want classname, name, time) or text")
            cn, nm, tm = tc.attrs["classname"], tc.attrs["name"], tc.attrs["time"]
            try:
                ok_time = float(tm) >= 0 and re.fullmatch(r"[0-9]+(\.[0-9]+)?", tm) is not None
            except ValueError:
                ok_time = False
            if not cn or not nm or not ok_time:
                raise Bad(f"a <testcase> lacks a classname, a name or a numeric time ({cn!r}, {nm!r}, {tm!r})")
            tags = [c.tag for c in tc.kids]
            if set(tags) - LEAVES or len(tags) != len(set(tags)):
                raise Bad(f"case {cn}::{nm} has children {tags}")
            outs = [t for t in tags if t in OUTCOMES]
            if len(outs) > 1:
                raise Bad(f"case {cn}::{nm} has more than one outcome {outs}")
            for c in tc.kids:
                if c.kids:
                    raise Bad(f"case {cn}::{nm}: <{c.tag}> holds element children ({[k.tag for k in c.kids][:3]})")
                allowed = {"message", "type"} if c.tag in OUTCOMES else set()
                if set(c.attrs) - allowed:
                    raise Bad(f"case {cn}::{nm}: <{c.tag}> attributes {sorted(c.attrs)}")
            cases.append(((cn, nm), OUTCOMES[outs[0]] if outs else "passed"))
        return declared, cases
    except Bad as exc:
        reasons.append(f"J: {exc}" if not str(exc).startswith("T:") else str(exc))
        return None


def attached_log(p: Path, reasons: list):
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


def judge_run(results: Path, run: str, ident: list) -> dict:
    d = results / "40_companion" / run
    reasons = list(ident) + identity_cuda(results, run)
    if (results / "40_companion" / "not_run").exists():
        reasons.append("E: the companion step did not run (40_companion/not_run)")
    if (d / "skipped").exists():
        reasons.append("E: the run was skipped (no time left before the companion end)")
    cap, err = one_line(d / "cap")
    if err:
        reasons.append(f"E: {err}")
    elif not CAP_MIN <= int(cap) <= RUNS[run]["cap_max"]:
        reasons.append(f"E: cap {cap} s outside [{CAP_MIN}, {RUNS[run]['cap_max']}]")
    rc, err = one_line(d / "exitcode")
    rc = None if rc is None else int(rc)
    if err:
        reasons.append(f"X: exit code not recorded ({err})")
    elif rc not in (0, 1):
        why = {124: "timed out (TERM)", 137: "timed out (KILL)", 2: "interrupted", 3: "internal error", 4: "usage error",
               5: "no tests collected", 143: "terminated"}.get(rc, "not a pytest result")
        reasons.append(f"X: pytest exit {rc}: {why}")
    junit = parse_junit(d / f"{run}_companion.xml", reasons)
    log = attached_log(d / f"{run}.log", reasons)
    count, by_test = None, {}
    if junit:
        declared, cases = junit
        keys = [k for k, _ in cases]
        if len(set(keys)) != len(keys):
            reasons.append(f"D: duplicate cases in the JUnit file ({len(keys) - len(set(keys))})")
        count = {"tests": len(cases), "failures": sum(o == "failed" for _, o in cases),
                 "errors": sum(o == "error" for _, o in cases), "skipped": sum(o == "skipped" for _, o in cases)}
        if declared != count:
            reasons.append(f"T: declared totals {declared} differ from the counted cases {count}")
        want = {ident for _, ident in planned(run)}
        missing, extra = sorted(want - set(keys)), sorted(set(keys) - want)
        if missing or extra:
            reasons.append(f"I: not the planned {len(want)}-case inventory: {len(missing)} missing {missing[:3]}, "
                           f"{len(extra)} extra {extra[:3]}")
        bad = count["failures"] + count["errors"]
        if rc in (0, 1) and (rc == 1) != (bad > 0):
            reasons.append(f"R: exit {rc} contradicts {count['failures']} failures and {count['errors']} errors")
        if count["skipped"]:
            reasons.append(f"K: {count['skipped']} planned cases skipped: on the H200 a skip means the kernel did not run")
        for (cn, nm), o in cases:
            fn = nm.split("[", 1)[0]
            by_test.setdefault(fn, {"passed": 0, "failed": 0, "error": 0, "skipped": 0})[o] += 1
    kind = RUNS[run]["kind"]
    if reasons:
        return {"run": run, "status": "INCOMPLETE", "reasons": reasons, "headline": f"{run}: INCOMPLETE", "log": log}
    p = count["tests"] - count["failures"] - count["errors"] - count["skipped"]
    counts = {"passed": p, "failed": count["failures"], "errors": count["errors"], "skipped": count["skipped"]}
    base = {"run": run, "reasons": [], "exit": rc, "cap_s": int(cap), "log": log, "counts": counts, "by_test": by_test}
    if kind == "control":
        if count["failures"] + count["errors"] == 0:
            return {**base, "status": "NOT_CAUGHT", "headline": f"{run}: NOT_CAUGHT, the broken decode passed all "
                                                                 f"{count['tests']} planned cases"}
        if count["failures"] == 0:
            return {**base, "status": "INCOMPLETE", "counts": None, "by_test": None,
                    "reasons": [f"C: {count['errors']} errors and no failure: the control's kernel may never have run"],
                    "headline": f"{run}: INCOMPLETE"}
        return {**base, "status": "CAUGHT", "headline": f"{run}: CAUGHT, failed {count['failures']}, errors {count['errors']}, "
                                                          f"passed {p} (of {count['tests']} planned)"}
    if count["failures"] + count["errors"]:
        return {**base, "status": "FAIL", "headline": f"{run}: FAIL, failed {count['failures']}, errors {count['errors']}, "
                                                        f"passed {p}, skipped {count['skipped']} (of {count['tests']} planned)"}
    return {**base, "status": "PASS", "headline": f"{run}: PASS, {p} passed"}


def identity_cuda(results: Path, run: str) -> list:
    f = RUNS[run]["cuda"]
    txt, err = read_text(results / f)
    if err or txt != CUDA_WANT[f] + "\n":
        return [f"ID: {f} is not {CUDA_WANT[f][:8]}... ({err or 'other content'})"]
    return []


def identity(results: Path) -> list:
    """Job identity and the companion container's evidence: every run is INCOMPLETE unless all of it holds."""
    out = []
    txt, err = read_text(results / "patch_md5.txt")
    if err or txt != PATCH_MD5 + "\n":
        out.append(f"ID: patch_md5.txt is not {PATCH_MD5[:8]}... ({err or 'other content'})")
    txt, err = read_text(results / "companion_tests.md5")
    if err or txt != (PKT / "manifest/companion_tests.md5").read_text():
        out.append(f"ID: companion_tests.md5 differs from this packet's manifest ({err or 'other content'})")
    name, err = one_line(results / "40_companion/container_name.txt", CNAME)
    if err:
        out.append(f"C: container_name.txt: {err}")
        return out
    env_txt, err = read_text(results / "batch_env.txt")
    env = {}
    if not err:
        for ln in env_txt.splitlines():
            k, sep, v = ln.partition("=")
            if sep:
                if k in env:
                    out.append(f"C: batch_env.txt names {k} twice")
                env[k] = v
    if err or env.get("container_2b") != name:
        out.append(f"C: batch_env.txt's container_2b {env.get('container_2b')!r} is not the companion container {name!r}")
    cs, err = read_text(results / "create_state.txt")
    rows = [] if err else cs.splitlines()
    mine = [r for r in rows if re.fullmatch(rf"(pending|resolved|unresolved) {TS} companion {re.escape(name)}", r)]
    if err or [r.split(" ", 1)[0] for r in mine] != ["pending", "resolved"] or \
            any(re.fullmatch(rf"\S+ {TS} companion \S+", r) and r not in mine for r in rows):
        out.append(f"C: create_state.txt does not record exactly one companion start of {name}, pending then resolved")
    rc, err = one_line(results / "40_companion/container_run.rc")
    if err or rc != "0":
        out.append(f"C: container_run.rc is not 0 ({err or rc})")
    cid, err = one_line(results / "40_companion/container_id.txt", re.compile(r"^[0-9a-f]{64}$"))
    if err:
        out.append(f"C: container_id.txt: {err}")
    return out


def findings(results: Path) -> list:
    out = []
    for f, want in (("40_companion/container_final.txt", "absent\n"), ("40_companion/container_rm.txt", "gone\n")):
        txt, err = read_text(results / f)
        if err or txt != want:
            out.append(f"{f} is not {want.strip()!r} ({err or (txt or '').strip()[:40]})")
    txt, err = read_text(results / "cleanup_receipt.json")
    try:
        ok = json.loads(txt).get("verified") is True if txt else False
    except (ValueError, AttributeError):
        ok = False
    if not ok:
        out.append(f"cleanup receipt not verified ({err or 'verified is not true'}): check the VM")
    return out


def judge(results: Path) -> dict:
    ident = identity(results)
    runs = {r: judge_run(results, r, ident) for r in RUNS}
    st = [v["status"] for v in runs.values()]
    if "INCOMPLETE" in st:
        verdict, code = "INCOMPLETE", 3
    elif runs["cpu"]["status"] == "PASS" and runs["gpu"]["status"] == "PASS" and runs["nc"]["status"] == "CAUGHT":
        verdict, code = "PASS", 0
    else:
        verdict, code = "FAIL", 1
    return {"part": "companion", "results": str(results), "verdict": verdict, "runs": runs, "findings": findings(results),
            "expected_nc_CLAIMED": "33 failed, 14 passed (the 17 reference widths with a local route, 15 decode widths and "
                                   "the corrupted-bank control fail; T=1 and the 13 graph-vs-eager cases pass)", "exit": code}


def report_md(rep: dict) -> str:
    out = ["# ev1 Part 1: companion tests (box/ev1_companion.py)", "", f"Results: `{rep['results']}`", "",
           f"**Part 1: {rep['verdict']}**", ""]
    for v in rep["runs"].values():
        out.append(f"- **{v['headline']}**")
        out += [f"  - {r}" for r in v["reasons"]]
        if v.get("by_test"):
            out.append("  - by test: " + "; ".join(f"{k} {d}" for k, d in sorted(v["by_test"].items())))
        lg = v.get("log")
        out.append(f"  - log attached, NOT checked: {lg['file']}, {lg['bytes']} bytes, md5 {lg['md5']}" if lg else "  - no usable log")
    out += ["", f"Negative control, expected (CLAIMED): {rep['expected_nc_CLAIMED']}", "",
            "Findings (not part of a status):"] + ([f"- {f}" for f in rep["findings"]] or ["- none"])
    return "\n".join(out) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True, type=Path)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--write", action="store_true", help="write companion_verdict.json and COMPANION.md into the results")
    g.add_argument("--out", type=Path, help="a new or empty directory outside the results")
    a = ap.parse_args()
    res = a.results.resolve()
    if not res.is_dir():
        print("usage: --results must be a directory", file=sys.stderr)
        return 2
    if a.out is not None:
        out = a.out.resolve()
        if out == res or res in out.parents or (out.exists() and any(out.iterdir())):
            print("usage: --out must be a new or empty directory outside the results", file=sys.stderr)
            return 2
    else:
        out = res
    rep = judge(res)
    out.mkdir(parents=True, exist_ok=True)
    (out / "companion_verdict.json").write_text(json.dumps(rep, indent=1) + "\n")
    (out / "COMPANION.md").write_text(report_md(rep))
    print(f"EV1 PART 1 (companion): {rep['verdict']}")
    for v in rep["runs"].values():
        print(v["headline"] + ("" if not v["reasons"] else ": " + "; ".join(v["reasons"])[:600]))
    for f in rep["findings"]:
        print("FINDING " + f)
    return rep["exit"]


if __name__ == "__main__":
    sys.exit(main())
