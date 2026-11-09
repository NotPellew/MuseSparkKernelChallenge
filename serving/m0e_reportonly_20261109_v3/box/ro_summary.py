#!/usr/bin/env python3
"""The report-only job's summary (serving/m0e_reportonly_20261109_v3/PREREG.md section 6). Standard library only. On the box it
runs in its own container (box/ro_lib.sh ro_cleanup, after the cleanup and the final host sweep) with --provisional and
writes only report.provisional.json / REPORT_ONLY.provisional.md, which the launcher publishes only after its last checks
(rule P). On the PC it reads the fetched copy back and then also requires the publication record:

  python3 -I box/ro_summary.py --results DIR [--out-dir DIR2] [--provisional]

There is NO stage verdict. The status is recomputed here from the strict records the steps wrote, never from a producer's
own string:
  COMPLETE    every planned observation ran to its end and left valid records: the decode rows of all 20 items (no
              error, finite), the companion's CPU and GPU runs (an exit code and a readable JUnit file each), and a
              verified cleanup;
  INCOMPLETE  anything else (a step not run, cut, crashed or timed out; a record missing or not of the strict schema).
FINDINGS are listed in both cases, for Yannic and the reviewers as written: failing or erroring tests, case counts other
than GPU_RUN.md's, a missing pytest, non-finite decode output, a pooled decode statistic above its MAIN bound, an error,
a container not confirmed removed, an image other than the main job's, and so on. A per-expert fraction above 1 at T = 1
or 8 is expected (1- and 8-row blocks; DESIGN_m0e_selftest.md section 5) and is reported as a value, not a finding. A
decode row with an error leaves its item unobserved (INCOMPLETE); a non-finite row is an observation (a finding only).
Exit 0 = COMPLETE, 3 = INCOMPLETE (a summary is written in both cases; also after an internal error, then INCOMPLETE).
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import traceback
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
PK = HERE.parent
MAIN_BOUNDS = (0.130, 2.70e-3)          # selftest.MAIN_BLOCK_BOUNDS of patch 8c74d628 (bias, excess)
PATCH_MD5 = "8c74d628c594bf6cc44854312005b360"
CUDA_SHA = "b3a158cece92cfef99bc788c259fa288966034465a9573259c8c95c32bff1ab9"
EXT_TAG = "738f2613"
MAIN_IMAGE_ID = "sha256:11244d805109814bad974f763a0b5255ce41a42c89da36acf2bb2a9f3ec5db61"   # the main job's (batch_env.txt)
GPU_EXPECTED = 141                      # GPU_RUN.md: 47 cases per scale format, 3 formats
CPU_EXPECTED = 72                       # GPU_RUN.md: 72 passed
WIDTHS = ("t1", "t8")
JUNIT_MAX = 20_000_000
LOG_MAX = 50_000_000
# v2 (Sol's blocker 4): the official configs the probe must have verified before use (= PINNED_MANIFEST small_official_files)
CONFIG_MD5 = {"config.json": "961e27a14f54d7b350f56d8f9fec5512", "hf_quant_config.json": "dd082323bf378986a402243f3e3e96a0"}
# v2 (Sol's blocker 3): the PLANNED inventory, from the companion's sealed collection log (tools/make_inventory.py)
INVENTORY = json.loads((PK / "manifest/companion_inventory.json").read_text())
STAGE_KEYS = {"stage", "started_utc", "schema", "configs_md5", "cuda_sha256", "main_bounds", "items_planned", "items_done", "items_failed",
              "started_epoch", "build", "status", "ended_utc"}
STAGE_CRASH_KEYS = {"error", "traceback"}
ITEM_KEYS = {"item", "layer", "rank", "build", "ext", "decode_rows", "seconds", "utc"}
ROW_KEYS = {"T", "calls", "finite", "per_expert", "pooled", "error"}
NAME_RE = {"dec": re.compile(r"m0e_ro_dec_[0-9]+_[0-9]+"), "comp": re.compile(r"m0e_ro_comp_[0-9]+_[0-9]+")}


def read(p: Path):
    try:
        return p.read_text().strip()
    except (OSError, UnicodeDecodeError):
        return None


def read_json(p: Path):
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError, UnicodeDecodeError):
        return None


def is_num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def is_finite_num(v) -> bool:
    return is_num(v) and math.isfinite(v)


def plan() -> list:
    return [it for it in json.loads((PK / "manifest/items.json").read_text())["items"] if it["part"] == "B"]


# ------------------------------------------------------------------------------------------ strict schemas
def stage_problems(s) -> list:
    if not isinstance(s, dict):
        return ["stage_decode.json missing or not a JSON object"]
    p = []
    keys = set(s)
    want = STAGE_KEYS | (STAGE_CRASH_KEYS if s.get("status") == "CRASH" else set())
    if s.get("status") == "CRASH":
        missing = {"stage", "started_utc", "status", "error", "ended_utc"} - keys
    else:
        missing = want - keys
    if missing:
        p.append(f"stage record lacks {sorted(missing)}")
    if keys - want:
        p.append(f"stage record has unknown keys {sorted(keys - want)}")
    if s.get("stage") != "decode":
        p.append(f"stage record stage {s.get('stage')!r}")
    for k in ("started_utc", "ended_utc"):
        if k in s and not isinstance(s[k], str):
            p.append(f"stage record {k} is not text")
    if s.get("status") not in ("DONE", "CRASH"):
        p.append(f"stage record status {s.get('status')!r}")
    if s.get("status") == "DONE":
        if s.get("schema") != "m0e_ro_decode_v2":
            p.append(f"stage record schema {s.get('schema')!r}")
        if s.get("configs_md5") != CONFIG_MD5:
            p.append(f"stage record configs_md5 {s.get('configs_md5')!r} is not the sealed {CONFIG_MD5}")
        if s.get("cuda_sha256") != CUDA_SHA:
            p.append(f"assembled CUDA sha256 {str(s.get('cuda_sha256'))[:12]} is not the patch's ({CUDA_SHA[:12]})")
        if s.get("main_bounds") != list(MAIN_BOUNDS):
            p.append(f"the tree's MAIN_BLOCK_BOUNDS {s.get('main_bounds')!r} are not {list(MAIN_BOUNDS)}")
        if s.get("items_planned") != [it["tag"] for it in plan()]:
            p.append("stage record items_planned is not the 20-item plan")
        for k in ("items_done", "items_failed"):
            if not isinstance(s.get(k), list):
                p.append(f"stage record {k} is not a list")
        b = s.get("build")
        if not (isinstance(b, dict) and set(b) == {"family", "defines", "name", "seconds"} and b.get("family") == "SC6"
                and isinstance(b.get("name"), str) and EXT_TAG in b["name"] and is_finite_num(b.get("seconds")) and b["seconds"] >= 0):
            p.append(f"stage record build {b!r} is not the SC6 library of tag {EXT_TAG}")
        if not (is_finite_num(s.get("started_epoch")) and s["started_epoch"] > 0):
            p.append("stage record started_epoch is not a positive number")
    return p


def row_problems(name: str, r) -> list:
    if not isinstance(r, dict):
        return [f"{name}: not an object"]
    p = []
    if set(r) != ROW_KEYS:
        p.append(f"{name}: keys {sorted(r)} are not {sorted(ROW_KEYS)}")
        return p
    if r["T"] != int(name[1:]) or isinstance(r["T"], bool):
        p.append(f"{name}: T {r['T']!r}")
    if r["calls"] != 32 or isinstance(r["calls"], bool):
        p.append(f"{name}: calls {r['calls']!r}")
    if r["error"] is not None:
        if not isinstance(r["error"], str):
            p.append(f"{name}: error is not text")
        return p
    if not isinstance(r["finite"], bool):
        p.append(f"{name}: finite {r['finite']!r} is not a boolean")
    pe, po = r["per_expert"], r["pooled"]
    if not (isinstance(pe, dict) and set(pe) == {"bias", "excess"}
            and all(isinstance(pe[k], list) and len(pe[k]) == 32 and all(is_num(v) for v in pe[k]) for k in ("bias", "excess"))):
        p.append(f"{name}: per_expert is not 32 bias and 32 excess values")
    elif any(v < 0 for v in pe["excess"]):
        p.append(f"{name}: a negative per-expert excess (block_stats' excess is an L2 ratio, never negative)")
    if not (isinstance(po, dict) and set(po) == {"bias", "excess"} and all(is_num(po[k]) for k in ("bias", "excess"))):
        p.append(f"{name}: pooled is not one bias and one excess value")
    elif po["excess"] < 0:
        p.append(f"{name}: a negative pooled excess")
    return p


def item_problems(tag: str, it: dict, rec) -> list:
    if not isinstance(rec, dict):
        return ["record missing or not a JSON object"]
    p = []
    if set(rec) != ITEM_KEYS:
        p.append(f"keys {sorted(rec)} are not {sorted(ITEM_KEYS)}")
        return p
    if rec["item"] != tag or rec["layer"] != it["layer"] or rec["rank"] != it["rank"]:
        p.append(f"names item {rec['item']!r} layer {rec['layer']!r} rank {rec['rank']!r}, the plan says {tag} {it['layer']} {it['rank']}")
    if rec["build"] not in ("SC6", "PRMT", "LUT"):
        p.append(f"build {rec['build']!r}")
    if not (isinstance(rec["ext"], str) and EXT_TAG in rec["ext"]):
        p.append(f"extension {rec['ext']!r} is not of tag {EXT_TAG}")
    if not (is_finite_num(rec["seconds"]) and rec["seconds"] >= 0) or not isinstance(rec["utc"], str):
        p.append("seconds / utc malformed")
    rows = rec["decode_rows"]
    if not (isinstance(rows, dict) and set(rows) == set(WIDTHS)):
        p.append(f"decode_rows keys {sorted(rows) if isinstance(rows, dict) else rows!r}")
        return p
    for w in WIDTHS:
        p += row_problems(w, rows[w])
    return p


# ------------------------------------------------------------------------------------------ JUnit and pytest logs (v2, strict)
# Sol's blockers 2 and 3: "passed" may only come from a fully consistent record. A run's evidence is complete only if ALL hold:
#   the JUnit file is pytest's envelope (<testsuites> holding exactly one <testsuite>, or a bare <testsuite>), well formed,
#   no DTD; every <testcase> a direct child of that suite, with a non-empty classname and name, unique, at most one outcome
#   child, no unknown child; the suite's declared tests / failures / errors / skipped equal the cases' own counts; the cases
#   are EXACTLY the planned inventory (manifest/companion_inventory.json);
#   the pytest log is present, UTF-8, nonempty, says "collected N items" once with N = the planned count, and ENDS with
#   pytest's final summary line ("=== 141 passed in 300.1s ==="), whose counts equal the JUnit's; its verbose result lines
#   name exactly the planned cases with the JUnit's outcome for each;
#   the exit code is recorded and agrees: 0 = no failure and no error, 1 = some failure or error; anything else is not a
#   completed run.
# Anything else is INCOMPLETE with a finding. A completed run with real failures stays COMPLETE, with the failures as findings.
CASE_CHILDREN = {"failure", "error", "skipped", "system-out", "system-err", "properties"}
OUTCOME_OF = {"failure": "failed", "error": "error", "skipped": "skipped"}
SUMMARY_RE = re.compile(r"=+ (?P<body>.+?) in (?P<secs>[0-9]+(?:\.[0-9]+)?)s(?: \([0-9:.]+\))? =+")
SUMMARY_ITEM_RE = re.compile(r"(\d+) (passed|failed|errors?|skipped|warnings?)")
COLLECTED_RE = re.compile(r"collected (\d+) items?")
VERBOSE_RE = re.compile(r"(\S+\.py::\S+) (PASSED|FAILED|SKIPPED|ERROR|XFAIL|XPASS)(?:\s|$)")
LOG_OUTCOME = {"PASSED": "passed", "FAILED": "failed", "SKIPPED": "skipped", "ERROR": "error"}


def nodeid_of(classname: str, name: str) -> str:
    """pytest junitxml: classname = the node id's file path dotted, without .py (relative to the rootdir: test/ on the box)."""
    return re.sub(r"^test\.", "", classname).replace(".", "/") + ".py::" + name


def norm_id(nodeid: str) -> str:
    return nodeid.removeprefix("test/")


def junit(p: Path, planned: list) -> dict:
    out = {"present": p.exists(), "problems": [], "cases": {}, "counts": None, "non_passing": {}}
    P = out["problems"]
    if not p.exists():
        P.append("no JUnit file")
        return out
    data = p.read_bytes()
    if not data.strip():
        P.append("the JUnit file is empty")
        return out
    if len(data) > JUNIT_MAX or b"<!DOCTYPE" in data or b"<!ENTITY" in data:
        P.append("the JUnit file is refused: too large or carries a DTD")
        return out
    try:
        root = ET.fromstring(data)
    except ET.ParseError as exc:
        P.append(f"the JUnit file is not well-formed XML ({exc})"[:200])
        return out
    if root.tag == "testsuites":
        kids = list(root)
        if len(kids) != 1 or kids[0].tag != "testsuite":
            P.append(f"<testsuites> holds {[k.tag for k in kids][:5]}, not exactly one <testsuite>")
            return out
        suite = kids[0]
    elif root.tag == "testsuite":
        suite = root
    else:
        P.append(f"the root <{root.tag}> is not pytest's <testsuites> / <testsuite>")
        return out
    decl = {}
    for k in ("tests", "failures", "errors", "skipped"):
        v = suite.get(k)
        if v is None or not v.isdigit():
            P.append(f"<testsuite {k}={v!r}> is not a declared count")
        else:
            decl[k] = int(v)
    direct = [c for c in suite if c.tag == "testcase"]
    if sum(1 for _ in root.iter("testcase")) != len(direct):
        P.append("a <testcase> outside the one suite's direct children")
    for c in suite:
        if c.tag not in ("testcase", "properties", "system-out", "system-err"):
            P.append(f"an unexpected <{c.tag}> in <testsuite>")
    for tc in direct:
        cn, nm = tc.get("classname"), tc.get("name")
        if not cn or not nm:
            P.append("a <testcase> without a classname or name")
            continue
        nid = nodeid_of(cn, nm)
        kinds = [c.tag for c in tc if c.tag in OUTCOME_OF]
        bad = [c.tag for c in tc if c.tag not in CASE_CHILDREN]
        if bad:
            P.append(f"{nid}: unexpected children {bad[:3]}")
        if len(kinds) > 1:
            P.append(f"{nid}: more than one outcome {kinds}")
        if nid in out["cases"]:
            P.append(f"{nid}: a duplicate test case")
            continue
        out["cases"][nid] = OUTCOME_OF[kinds[0]] if kinds else "passed"
    counts = {k: sum(1 for v in out["cases"].values() if v == k) for k in ("passed", "failed", "error", "skipped")}
    counts["cases"] = len(out["cases"])
    out["counts"] = counts
    if decl and len(decl) == 4 and (decl["tests"], decl["failures"], decl["errors"], decl["skipped"]) != (
            len(direct), counts["failed"], counts["error"], counts["skipped"]):
        P.append(f"declared tests={decl['tests']} failures={decl['failures']} errors={decl['errors']} skipped={decl['skipped']} "
                 f"disagree with the {len(direct)} cases ({counts['failed']} failed, {counts['error']} errors, {counts['skipped']} skipped)")
    want = set(planned)
    got = set(out["cases"])
    if got != want or len(direct) != len(planned):
        P.append(f"the cases are not the planned inventory: {len(got)} distinct of {len(direct)} recorded, {len(want - got)} planned "
                 f"missing, {len(got - want)} unplanned (want {len(planned)})")
    out["non_passing"] = {k: sorted(n for n, v in out["cases"].items() if v == k)[:40] for k in ("failed", "error", "skipped")
                          if any(v == k for v in out["cases"].values())}
    return out


def pytest_log(p: Path, planned: list) -> dict:
    out = {"present": p.exists(), "problems": [], "counts": None, "cases": {}}
    P = out["problems"]
    if not p.exists():
        P.append("no pytest log")
        return out
    data = p.read_bytes()
    if len(data) > LOG_MAX:
        P.append("the pytest log is too large to judge")
        return out
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        P.append("the pytest log is not UTF-8")
        return out
    lines = [ln.rstrip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        P.append("the pytest log is empty")
        return out
    coll = [int(m.group(1)) for ln in lines for m in [COLLECTED_RE.search(ln)] if m]
    if coll != [len(planned)]:
        P.append(f"the log's 'collected N items' says {coll}, want once {len(planned)}")
    m = SUMMARY_RE.fullmatch(lines[-1])
    if not m:
        P.append("the log does not END with pytest's final summary line (truncated, interrupted, or not a pytest run)")
    else:
        body = m.group("body")
        items = [x.strip() for x in body.split(",")]
        counts = {"passed": 0, "failed": 0, "error": 0, "skipped": 0}
        for it in items:
            im = SUMMARY_ITEM_RE.fullmatch(it)
            if not im:
                P.append(f"the summary line has an unexpected item {it!r}")
                continue
            kind = {"errors": "error", "warnings": "warning"}.get(im.group(2), im.group(2))
            if kind != "warning":
                counts[kind] += int(im.group(1))
        out["counts"] = counts
    for ln in lines:
        vm = VERBOSE_RE.search(ln)
        if not vm or vm.start() != 0:
            continue
        nid = norm_id(vm.group(1))
        o = vm.group(2)
        if o not in LOG_OUTCOME:
            P.append(f"{nid}: outcome {o} (no xfail / xpass is planned)")
            continue
        if nid in out["cases"]:
            P.append(f"{nid}: two result lines in the log")
            continue
        out["cases"][nid] = LOG_OUTCOME[o]
    if set(out["cases"]) != set(planned):
        P.append(f"the log's result lines name {len(out['cases'])} cases, {len(set(planned) - set(out['cases']))} planned missing, "
                 f"{len(set(out['cases']) - set(planned))} unplanned")
    return out


def run_evidence(d: Path, run: str, planned: list) -> dict:
    """One pytest run's evidence, cross-checked. problems == [] means a fully consistent, complete record."""
    r = {"skipped": read(d / f"{run}.skipped"), "rc": rc_of(d, run), "seconds": read(d / f"{run}.seconds"),
         "cap_s": read(d / f"{run}.cap"), "junit": junit(d / f"{run}.xml", planned), "log": pytest_log(d / f"{run}.log", planned)}
    P = r["problems"] = []
    if r["rc"] is None or r["rc"] == "malformed":
        P.append("no exit code recorded")
    P += [f"JUnit: {x}" for x in r["junit"]["problems"]]
    P += [f"log: {x}" for x in r["log"]["problems"]]
    jc, lc = r["junit"]["counts"], r["log"]["counts"]
    if jc and lc and any(jc[k] != lc[k] for k in ("passed", "failed", "error", "skipped")):
        P.append(f"the log's summary {lc} disagrees with the JUnit's {jc}")
    if r["junit"]["cases"] and r["log"]["cases"]:
        diff = sorted(n for n in set(r["junit"]["cases"]) & set(r["log"]["cases"]) if r["junit"]["cases"][n] != r["log"]["cases"][n])
        if diff:
            P.append(f"{len(diff)} cases have another outcome in the log than in the JUnit, e.g. {diff[:3]}")
    if isinstance(r["rc"], int) and jc:
        bad = jc["failed"] + jc["error"]
        if r["rc"] not in (0, 1):
            P.append(f"pytest exit {r['rc']}: not a completed run (2 interrupted, 3 internal error, 4 usage, 5 no tests)")
        elif (r["rc"] == 0) != (bad == 0):
            P.append(f"pytest exit {r['rc']} disagrees with {jc['failed']} failed and {jc['error']} errors")
    return r


# ------------------------------------------------------------------------------------------ the three parts
def rc_of(d: Path, name: str):
    v = read(d / f"{name}.rc")
    return int(v) if v is not None and v.lstrip("-").isdigit() else (None if v is None else "malformed")


def decode_part(res: Path, F: list) -> dict:
    d = res / "10_decode"
    out = {"outcome": read(d / "outcome.txt"), "probe_rc": rc_of(d, "probe"), "probe_cap_s": read(d / "probe.cap"),
           "probe_seconds": read(d / "probe.seconds"), "container": read(d / "container_name.txt"),
           "container_final": read(d / "container_final.txt"), "items": {}, "complete": False}
    fetch = read_json(res / "fetch/fetch_state.json")
    out["fetch"] = {k: fetch.get(k) for k in ("status", "items_done", "items_total", "bytes_used", "elapsed_s")} if isinstance(fetch, dict) else None
    if out["outcome"] is None:
        F.append("decode rows: the step left no outcome record (10_decode/outcome.txt)")
        return out
    if not out["outcome"].startswith("ran:"):
        F.append(f"decode rows NOT RUN: {out['outcome']}")
    if out["container"] and out["container_final"] != "absent":
        F.append(f"decode container {out['container']} not confirmed removed ({out['container_final']})")
    if read(d / "container_killed.txt"):
        F.append(f"the decode container outlived its work end and was killed ({read(d / 'container_killed.txt')})")
    if not out["outcome"].startswith("ran:"):
        return out
    if not (out["container"] and NAME_RE["dec"].fullmatch(out["container"])):
        F.append(f"decode step ran without a valid container name record ({out['container']!r})")
    log_ok = True
    om = re.fullmatch(r"ran: the decode process exited (-?\d+) after \d+ s \(cap \d+ s\)", out["outcome"])
    if not om or int(om.group(1)) != out["probe_rc"]:
        F.append(f"decode outcome record {out['outcome']!r} is not the launcher's form or disagrees with probe.rc {out['probe_rc']!r}")
        log_ok = False
    if read(d / "container_run.rc") != "0":
        F.append(f"decode step ran but its container start record is not 0 ({read(d / 'container_run.rc')!r})")
        log_ok = False
    plog = None
    try:
        plog = (d / "probe.log").read_bytes().decode("utf-8")
    except (OSError, UnicodeDecodeError):
        pass
    if not plog or not plog.strip():
        F.append("decode process log missing, empty or not UTF-8 (10_decode/probe.log)")
        log_ok = False
    if out["probe_rc"] in (124, 137):
        F.append(f"decode process TIMED OUT (exit {out['probe_rc']}, cap {out['probe_cap_s']} s, {out['probe_seconds']} s)")
    elif out["probe_rc"] != 0:
        F.append(f"decode process exit {out['probe_rc']}")
    s = read_json(d / "run/stage_decode.json")
    sp = stage_problems(s)
    for x in sp:
        F.append(f"decode stage record: {x}")
    if isinstance(s, dict) and s.get("status") == "CRASH":
        F.append(f"decode process CRASHED: {str(s.get('error'))[:300]}")
    if isinstance(s, dict) and isinstance(s.get("items_failed"), list):
        for f in s["items_failed"][:20]:
            F.append(f"decode item failed: {f.get('item') if isinstance(f, dict) else f}: {str(f.get('why') if isinstance(f, dict) else '')[:200]}")
    if not isinstance(fetch, dict):
        F.append("weight fetch: no readable fetch/fetch_state.json (the fetcher's own record)")
    elif fetch.get("status") != "complete":
        F.append(f"weight fetch status {fetch.get('status')!r} ({fetch.get('items_done')}/{fetch.get('items_total')} items)")
    good = 0
    for it in plan():
        tag = it["tag"]
        f = d / "run/items" / f"{tag}.json"
        rec = read_json(f) if f.exists() else None
        ip = item_problems(tag, it, rec) if f.exists() else ["no record"]
        row = {"problems": ip}
        if not ip:
            row["build"] = rec["build"]
            row["seconds"] = rec["seconds"]
            ok = True
            for w in WIDTHS:
                r = rec["decode_rows"][w]
                if r["error"] is not None:
                    F.append(f"decode {tag} {w}: ERROR {r['error'][:200]}")
                    row[w] = {"error": r["error"][:200]}
                    ok = False
                    continue
                pe, po = r["per_expert"], r["pooled"]
                fin = r["finite"] and all(is_finite_num(v) for k in ("bias", "excess") for v in pe[k] + [po[k]])
                row[w] = {"finite": bool(fin), "per_expert_max_bias": max(abs(v) for v in pe["bias"]),
                          "per_expert_max_excess": max(abs(v) for v in pe["excess"]),
                          "pooled_bias": po["bias"], "pooled_excess": po["excess"]}
                row[w]["per_expert_max_bias_frac"] = row[w]["per_expert_max_bias"] / MAIN_BOUNDS[0]
                row[w]["per_expert_max_excess_frac"] = row[w]["per_expert_max_excess"] / MAIN_BOUNDS[1]
                row[w]["pooled_bias_frac"] = abs(po["bias"]) / MAIN_BOUNDS[0] if is_finite_num(po["bias"]) else None
                row[w]["pooled_excess_frac"] = abs(po["excess"]) / MAIN_BOUNDS[1] if is_finite_num(po["excess"]) else None
                if not fin:   # an observation (a finding), not a missing one: the item still counts as observed
                    F.append(f"decode {tag} {w}: NON-FINITE output or statistic")
                    continue
                for k in ("bias", "excess"):
                    fr = row[w][f"pooled_{k}_frac"]
                    if fr is not None and fr > 1:
                        F.append(f"decode {tag} {w}: pooled {k} {po[k]:.4g} is {fr:.2f}x the MAIN bound")
            if rec["build"] != "SC6":
                F.append(f"decode {tag}: build family {rec['build']} (the main job's items were all SC6)")
            good += ok
        else:
            F.append(f"decode {tag}: record {'; '.join(ip)[:300]}")
        out["items"][tag] = row
    # v3 (Sol's re-check of v2, issue 3): the required decode evidence comes from the sealed PLAN, never from the producer's
    # own lists. Every planned item must be done (and named in no failure), exactly once, and the process log must hold
    # exactly one "<tag>: done <s>s" line for EACH planned item and no ERROR line for one.
    tags = [it["tag"] for it in plan()]
    if isinstance(s, dict) and s.get("status") == "DONE":
        done, failed = s.get("items_done"), s.get("items_failed")
        ftags = [f.get("item") for f in failed] if isinstance(failed, list) and all(isinstance(f, dict) for f in failed) else None
        if not (isinstance(done, list) and all(isinstance(t, str) for t in done)) or ftags is None:
            F.append("decode stage record: items_done / items_failed are not lists of item tags")
            log_ok = False
        elif len(done) != len(set(done)) or sorted(done) != sorted(tags) or ftags:
            F.append(f"decode stage record: done {len(done)} ({len(set(done) & set(tags))} planned), failed {len(ftags)}: not all 20 planned "
                     f"items done exactly once")
            log_ok = False
    lines = (plog or "").splitlines()
    missing = [t for t in tags if sum(1 for ln in lines if re.fullmatch(rf"{re.escape(t)}: done [0-9]+(\.[0-9]+)?s", ln.strip())) != 1]
    errs = [t for t in tags if any(ln.startswith(f"{t}: ERROR") for ln in lines)]
    if missing or errs:
        F.append(f"decode process log: {len(missing)} planned item(s) without exactly one 'done' line, {len(errs)} with an ERROR line, "
                 f"e.g. {(missing + errs)[:3]}")
        log_ok = False
    if read(d / "step_outcome.txt") != out["outcome"]:
        F.append(f"the decode container's own outcome {read(d / 'step_outcome.txt')!r} is not the step's outcome record")
        log_ok = False
    out["items_valid"] = good
    out["complete"] = (out["outcome"].startswith("ran:") and out["probe_rc"] == 0 and not sp and isinstance(s, dict)
                       and s.get("status") == "DONE" and good == len(plan()) and log_ok)
    return out


def companion_part(res: Path, F: list) -> dict:
    d = res / "20_companion"
    out = {"outcome": read(d / "outcome.txt"), "container": read(d / "container_name.txt"),
           "container_final": read(d / "container_final.txt"), "pytest_version": read(d / "pytest_version.log"),
           "pytest_version_rc": rc_of(d, "pytest_version"), "runs": {}, "complete": False}
    if out["outcome"] is None:
        F.append("companion: the step left no outcome record (20_companion/outcome.txt)")
        return out
    if out["container"] and out["container_final"] != "absent":
        F.append(f"companion container {out['container']} not confirmed removed ({out['container_final']})")
    if read(d / "container_killed.txt"):
        F.append(f"the companion container outlived its work end and was killed ({read(d / 'container_killed.txt')})")
    if not out["outcome"].startswith("ran:"):
        F.append(f"companion NOT RUN: {out['outcome']}")
        return out
    complete = True
    if not (out["container"] and NAME_RE["comp"].fullmatch(out["container"])):
        F.append(f"companion step ran without a valid container name record ({out['container']!r})")
        complete = False
    if out["pytest_version_rc"] != 0 or not out["pytest_version"]:
        F.append(f"companion step ran but its pytest probe record is not a pass (rc {out['pytest_version_rc']!r}, {out['pytest_version']!r})")
        complete = False
    if read(d / "container_run.rc") != "0":
        F.append(f"companion step ran but its container start record is not 0 ({read(d / 'container_run.rc')!r})")
        complete = False
    if read(d / "step_outcome.txt") != out["outcome"]:
        F.append(f"the companion container's own outcome {read(d / 'step_outcome.txt')!r} is not the step's outcome record")
        complete = False
    om = re.fullmatch(r"ran: CPU exit (\S+), GPU exit (\S+)", out["outcome"])
    want_o = tuple(read(d / f"{r_}.rc") or "none" for r_ in ("cpu_companion", "gpu_companion"))
    if not om or om.groups() != want_o:
        F.append(f"companion outcome record {out['outcome']!r} is not the launcher's form or disagrees with the exit records {want_o}")
        complete = False
    for run, label, want, planned in (("cpu_companion", "CPU", CPU_EXPECTED, INVENTORY["cpu"]), ("gpu_companion", "GPU", GPU_EXPECTED, INVENTORY["gpu"])):
        if (d / f"{run}.skipped").exists():
            r = {"skipped": read(d / f"{run}.skipped"), "rc": None, "problems": []}
            out["runs"][run] = r
            F.append(f"companion {label} test not run: {r['skipped']}")
            complete = False
            continue
        r = run_evidence(d, run, planned)
        out["runs"][run] = r
        if r["rc"] in (124, 137):
            F.append(f"companion {label} test TIMED OUT (exit {r['rc']}, cap {r['cap_s']} s, {r['seconds']} s)")
        elif r["rc"] == 143:
            F.append(f"companion {label} test interrupted by a signal")
        if r["problems"]:
            F.append(f"companion {label} test: evidence not complete and consistent: {'; '.join(r['problems'])[:600]}")
            complete = False
            continue
        jc = r["junit"]["counts"]
        if r["rc"] != 0:
            F.append(f"companion {label} test FAILED: pytest exit {r['rc']}")
        if jc["failed"] or jc["error"]:
            F.append(f"companion {label} test: {jc['failed']} failed, {jc['error']} errors: {r['junit']['non_passing']}")
        if label == "GPU" and jc["skipped"]:
            F.append(f"companion GPU test: {jc['skipped']} of {want} skipped (none expected on SM90): {r['junit']['non_passing'].get('skipped')}")
        if label == "CPU" and jc["passed"] != want:
            F.append(f"companion CPU test: {jc['passed']} passed of {jc['cases']} (GPU_RUN.md expects {want} passed)")
    out["complete"] = complete
    return out


def setup_part(res: Path, F: list) -> dict:
    env = env_of(res)
    s = res / "00_setup"
    out = {"image_id": env.get("image_id"), "gpu": env.get("gpu"), "patch_md5": read(res / "patch_md5.txt"),
           "tree_rc": read(s / "tree.rc"), "tree_seconds": read(s / "tree.seconds")}
    if out["patch_md5"] != PATCH_MD5:
        F.append(f"patch md5 {out['patch_md5']!r} is not {PATCH_MD5}")
    if out["image_id"] != MAIN_IMAGE_ID:
        F.append(f"judge image id {out['image_id']!r} is not the main job's ({MAIN_IMAGE_ID[:19]})")
    if out["tree_rc"] != "0":
        F.append(f"the tree was not built and verified (00_setup/tree.rc {out['tree_rc']!r})")
    return out


RECEIPT_KEYS = {"verified", "by", "container", "container_absent", "scratch", "scratch_absent", "checked_utc"}   # rp_lib's


def env_of(res: Path) -> dict:
    env = {}
    for line in (read(res / "batch_env.txt") or "").splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            env[k] = v
    return env


LEDGER_RE = re.compile(r"(\d+) (\d+|-) (\S+)")
SWEEP_HEAD_RE = re.compile(r"sessions=(\d+) live=(\d+) killed=(\d+) still_running=(\d+) not_swept=(\d+) ok=([01])")
SWEEP_ROW_RE = re.compile(r"(\d+) (\S+) killed=(\d+) result=(gone|still_running)(?: pids=[\d ]+)?|(\d+) (\S+) reused=skipped"
                          r"|(\d+) (\S+) result=not_swept|(\d+) early_kill killed=(\d+)")


def host_evidence(res: Path, F: list) -> bool:
    """v3 (Sol's re-check of v2, issue 1): the host-session LEDGER (host_sessions.txt) and the ONE final host SWEEP
    (host_sessions_final.txt), each validated strictly on its own, then reconciled: the sweep covered every ledger session
    exactly once, its totals equal its rows, and its ok flag is what its rows imply. Missing, empty, malformed or
    contradictory evidence is INCOMPLETE; a survivor or an unswept session is too."""
    ok = True
    lines = (read(res / "host_sessions.txt") or "").splitlines()
    sids = []
    if not lines:
        F.append("the host-session ledger (host_sessions.txt) is missing or empty")
        ok = False
    for ln in lines:
        m = LEDGER_RE.fullmatch(ln)
        if not m:
            F.append(f"the host-session ledger has a malformed line {ln[:60]!r}")
            ok = False
            continue
        sids.append(m.group(1))
    if len(sids) != len(set(sids)):
        F.append("the host-session ledger names a session twice")
        ok = False
    sw = read(res / "host_sessions_final.txt")
    sl = (sw or "").splitlines()
    hm = SWEEP_HEAD_RE.fullmatch(sl[0]) if sl else None
    if not hm:
        F.append(f"no valid final host sweep record (host_sessions_final.txt: {(sw or '')[:100]!r})")
        return False
    total, live, killed, still, notsw, okf = map(int, hm.groups())
    rows = []
    for x in sl[1:]:
        m = SWEEP_ROW_RE.fullmatch(x)
        if not m:
            F.append(f"the final host sweep record has a malformed row {x[:80]!r}")
            ok = False
        elif m.group(1):
            rows.append((m.group(1), m.group(4), int(m.group(3)), m.group(2)))
        elif m.group(5):
            rows.append((m.group(5), "reused", 0, m.group(6)))
        elif m.group(7):
            rows.append((m.group(7), "not_swept", 0, m.group(8)))
        else:
            rows.append((m.group(9), "early", int(m.group(10)), "early_kill"))
    swept = [r for r in rows if r[1] in ("gone", "still_running")]
    per = [r[0] for r in rows if r[1] != "early"]
    want = (len(sids), len(swept), sum(r[2] for r in swept), sum(1 for r in swept if r[1] == "still_running"),
            sum(1 for r in rows if r[1] == "not_swept"))
    implied_ok = int(want[3] == 0 and want[4] == 0)
    if (total, live, killed, still, notsw) != want or okf != implied_ok or len(per) != len(set(per)) \
            or not set(r[0] for r in rows) <= set(sids):
        F.append(f"the final host sweep record does not reconcile with its rows and the ledger: header sessions={total} live={live} "
                 f"killed={killed} still_running={still} not_swept={notsw} ok={okf}, rows and ledger imply {want} ok={implied_ok}")
        ok = False
    for sid, kind, n, lb in rows:
        if kind == "gone":
            F.append(f"the cleanup killed leftover host process(es): session {sid} ({lb}), killed={n}")
        elif kind == "early" and n:
            F.append(f"the cleanup killed the interrupted step's session at once: session {sid}, killed={n}")
        elif kind == "still_running":
            F.append(f"a HOST PROCESS of this job is still running after the cleanup: session {sid} ({lb})")
        elif kind == "not_swept":
            F.append(f"a host session was not swept before the sweep's end: session {sid} ({lb})")
    return ok and okf == 1 and still == 0 and notsw == 0


def publication_part(res: Path, F: list, provisional: bool) -> dict:
    """v3 (issue 1, rule P): the launcher publishes the summary only after the summary container is gone and the watchdog
    was disarmed and ended. On the box the summary runs before that (provisional: these are pending); everywhere else they
    are required."""
    out = {"publication": read(res / "publication.txt"), "watchdog": read(res / "watchdog_final.txt"),
           "summary_container": read(res / "summary_container_final.txt"), "provisional": provisional}
    out["ok"] = provisional or (out["publication"] == "published" and out["watchdog"] == "stopped" and out["summary_container"] == "absent")
    if not out["ok"]:
        F.append(f"the summary was not published as verified: publication {out['publication']!r}, watchdog {out['watchdog']!r}, "
                 f"summary container {out['summary_container']!r}")
    return out


def cleanup_part(res: Path, F: list) -> dict:
    """Verified only if: the launcher says so (cleanup_verified.txt 1); rp_lib's receipt has exactly its keys, says verified,
    names the last container this job created and its own scratch, both absent; and containers_final.txt (the daemon asked
    again at the end) lists EVERY container this job created (batch_env.txt) as absent and nothing else."""
    rec = read_json(res / "cleanup_receipt.json")
    env = env_of(res)
    made = [env[k] for k in ("container_decode", "container_companion") if env.get(k)]
    final = {}
    for line in (read(res / "containers_final.txt") or "").splitlines():
        parts = line.split()
        if len(parts) == 2:
            final[parts[0]] = parts[1]
    receipt_ok = (isinstance(rec, dict) and set(rec) == RECEIPT_KEYS and rec["by"] in ("launcher", "watchdog")
                  and isinstance(rec["checked_utc"], str) and rec["verified"] is True and rec["container_absent"] is True
                  and rec["scratch_absent"] is True and rec["container"] == (made[-1] if made else "")
                  and isinstance(rec["scratch"], str) and Path(rec["scratch"]).name.startswith("m0e_ro_weights_")
                  and rec["scratch"] == env.get("scratch"))
    finals_ok = set(final) == set(made) and all(v == "absent" for v in final.values())
    hosts_ok = host_evidence(res, F)
    wd = read(res / "watchdog_final.txt")
    out = {"verified": read(res / "cleanup_verified.txt") == "1" and receipt_ok and finals_ok and hosts_ok,
           "receipt": rec, "containers_final": read(res / "containers_final.txt"), "scratch": read(res / "scratch_removed.txt"),
           "tree": read(res / "tree_removed.txt"), "late_signal": read(res / "late_signal.txt"), "containers_made": made,
           "host_sweep": (read(res / "host_sessions_final.txt") or "").splitlines()[:1], "watchdog": wd}
    if not out["verified"]:
        F.append(f"cleanup NOT verified (cleanup_verified.txt {read(res / 'cleanup_verified.txt')!r}; receipt ok {receipt_ok}; "
                 f"containers made {made}, asked again {final}; host evidence ok {hosts_ok})")
    if env.get("tree") and out["tree"] != "removed":
        F.append(f"the tree {env.get('tree')} was not confirmed removed: {out['tree']!r}")
    if out["late_signal"] == "1":
        F.append("a signal arrived during the cleanup (recorded, the cleanup went on)")
    return out


def fmt(v, nd=3):
    return "-" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


def summarize(res: Path, provisional: bool = False) -> dict:
    """Every part is validated on its own, whatever the others say (v3, strict order); COMPLETE needs ALL of them."""
    F: list = []
    setup = setup_part(res, F)
    dec = decode_part(res, F)
    comp = companion_part(res, F)
    clean = cleanup_part(res, F)
    pub = publication_part(res, F, provisional)
    status = ("COMPLETE" if dec["complete"] and comp["complete"] and clean["verified"] and setup["tree_rc"] == "0" and pub["ok"]
              else "INCOMPLETE")
    return {"report_only": True, "verdict": None, "status": status, "findings": F, "setup": setup, "decode": dec,
            "companion": comp, "cleanup": clean, "publication": pub, "main_bounds": list(MAIN_BOUNDS),
            "mode": ("box: provisional; the launcher publishes it only after the summary container is gone and the watchdog was "
                     "disarmed and ended (publication.txt)") if provisional else "read back: the publication record is required"}


def report_md(rep: dict) -> str:
    L = [f"# M0e REPORT-ONLY job: {rep['status']}, {len(rep['findings'])} finding(s) (no stage verdict)", "",
         "For Yannic and the reviewers as written (serving/m0e_reportonly_20261109_v3/PREREG.md section 5).", "", "## Findings", ""]
    L += [f"- {x}" for x in rep["findings"]] or ["- none"]
    d = rep["decode"]
    L += ["", "## Decode-width rows (T = 1 and T = 8; fractions of the MAIN bounds 0.130 / 2.70e-3)", "",
          f"Step: {d['outcome']}; valid items {d.get('items_valid', 0)}/20; fetch {d.get('fetch')}.", "",
          "| item | build | T | finite | per-expert max bias (frac) | per-expert max excess (frac) | pooled bias (frac) | pooled excess (frac) |",
          "|---|---|---|---|---|---|---|---|"]
    for tag, row in d["items"].items():
        if row["problems"]:
            L.append(f"| {tag} | - | - | - | record: {'; '.join(row['problems'])[:120]} | | | |")
            continue
        for w in WIDTHS:
            r = row[w]
            if "error" in r:
                L.append(f"| {tag} | {row['build']} | {w[1:]} | ERROR | {r['error'][:80]} | | | |")
                continue
            L.append(f"| {tag} | {row['build']} | {w[1:]} | {r['finite']} | {fmt(r['per_expert_max_bias'], 4)} ({fmt(r['per_expert_max_bias_frac'], 2)}) | "
                     f"{fmt(r['per_expert_max_excess'], 6)} ({fmt(r['per_expert_max_excess_frac'], 2)}) | {fmt(r['pooled_bias'], 4)} "
                     f"({fmt(r['pooled_bias_frac'], 2)}) | {fmt(r['pooled_excess'], 6)} ({fmt(r['pooled_excess_frac'], 2)}) |")
    for w in WIDTHS:
        vals = [row[w] for row in d["items"].values() if not row["problems"] and w in row and "error" not in row[w] and row[w]["finite"]]
        if vals:
            rng = lambda k: (min(v[k] for v in vals if v[k] is not None), max(v[k] for v in vals if v[k] is not None))  # noqa: E731
            L.append("")
            L.append(f"- T = {w[1:]}, over {len(vals)} items: per-expert max bias fraction [{rng('per_expert_max_bias_frac')[0]:.2f}, "
                     f"{rng('per_expert_max_bias_frac')[1]:.2f}], per-expert max excess fraction [{rng('per_expert_max_excess_frac')[0]:.2f}, "
                     f"{rng('per_expert_max_excess_frac')[1]:.2f}], pooled bias fraction [{rng('pooled_bias_frac')[0]:.2f}, "
                     f"{rng('pooled_bias_frac')[1]:.2f}], pooled excess fraction [{rng('pooled_excess_frac')[0]:.2f}, {rng('pooled_excess_frac')[1]:.2f}]")
    c = rep["companion"]
    L += ["", "## Companion SM90 GPU regression test (serving/m0e_reshape_20261109_v4_companion, GPU_RUN.md)", "", f"Step: {c['outcome']}.", ""]
    for run, r in c["runs"].items():
        j = (r.get("junit") or {}).get("counts")
        L.append(f"- {run}: exit {r.get('rc')}, {r.get('seconds')} s of a {r.get('cap_s')} s cap; "
                 + (f"not run: {r['skipped']}" if r.get("skipped") else
                    (f"JUnit {j['cases']} cases, {j['passed']} passed, {j['failed']} failed, {j['error']} errors, {j['skipped']} skipped"
                     if j else "no usable JUnit"))
                 + (f"; evidence problems: {'; '.join(r['problems'])[:300]}" if r.get("problems") else "; evidence complete and consistent"))
    L.append(f"- pytest in the image: {c.get('pytest_version')} (rc {c.get('pytest_version_rc')}); container {c.get('container')}: {c.get('container_final')}")
    cl = rep["cleanup"]
    L += ["", "## Setup and cleanup", "", f"- image {rep['setup']['image_id']}; GPU {rep['setup']['gpu']}; patch {rep['setup']['patch_md5']}; "
          f"tree rc {rep['setup']['tree_rc']} in {rep['setup']['tree_seconds']} s",
          f"- cleanup verified {cl['verified']}; containers {cl['containers_final']!r}; {cl['scratch']}; tree {cl['tree']}", ""]
    return "\n".join(L) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--out-dir", help="where REPORT_ONLY.md and report.json go (default: the results directory)")
    ap.add_argument("--provisional", action="store_true",
                    help="the box's run (box/ro_lib.sh): writes report.provisional.json / REPORT_ONLY.provisional.md, which the "
                         "launcher publishes only after its last checks; the publication record is then still pending")
    a = ap.parse_args()
    res = Path(a.results)
    out = Path(a.out_dir) if a.out_dir else res
    try:
        rep = summarize(res, a.provisional)
        md = report_md(rep)
    except Exception as exc:  # noqa: BLE001  (a summary is always written; an internal error is INCOMPLETE)
        rep = {"report_only": True, "verdict": None, "status": "INCOMPLETE", "findings": [f"SUMMARY ERROR {type(exc).__name__}: {exc}"[:400]],
               "traceback": traceback.format_exc()[-3000:]}
        md = f"# M0e REPORT-ONLY job: INCOMPLETE (summary error)\n\n- {rep['findings'][0]}\n"
    sfx = ".provisional" if a.provisional else ""
    (out / f"report{sfx}.json").write_text(json.dumps(rep, indent=1, default=str) + "\n")
    (out / f"REPORT_ONLY{sfx}.md").write_text(md)
    print(md.splitlines()[0])
    for x in rep["findings"]:
        print(f"REPORT-ONLY FINDING: {x}")
    return 0 if rep["status"] == "COMPLETE" else 3


if __name__ == "__main__":
    sys.exit(main())
