#!/usr/bin/env python3
"""Fixtures and a mutation test for box/ro_summary.py (the report-only job's summary; no verdict).

  python3 -I -B serving/m0e_reportonly_20261109_v3/tests/test_summary.py

Fixtures (Y*): a COMPLETE results directory as the launcher leaves it, then one change each: the expected status and the
expected finding text. The mutation test (Z): every structural mutation of every record the summary reads (a file deleted,
emptied, truncated or made invalid JSON; a key deleted or added; a value replaced by None, a string, a negative number, a
list, NaN or a wrong-length list) must leave the summary written without a crash and must change what it says: INCOMPLETE,
or a finding the baseline does not have. The only mutations allowed to change nothing are value-only changes of the
observations themselves (a statistic, a duration, a timestamp, a case name), listed as WHITELISTED with their reason.
"""
from __future__ import annotations

import copy
import json
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PK = HERE.parent
# tests/run_suites.sh's fail-first runs point RO_SUMMARY at a deliberately broken copy (with its manifest beside it)
SUMMARY = Path(os.environ.get("RO_SUMMARY", str(PK / "box/ro_summary.py")))
sys.path.insert(0, str(SUMMARY.parent))
import ro_summary as RS  # noqa: E402

RESULTS = []
CUDA_SHA = RS.CUDA_SHA


def check(name, cond, detail=""):
    RESULTS.append(bool(cond))
    print(f"{'OK  ' if cond else 'FAIL'} {name}" + (f"  [{str(detail)[:500]}]" if detail and not cond else ""), flush=True)


sys.path.insert(0, str(HERE))
import companion_evidence as CE  # noqa: E402

INV = json.loads((PK / "manifest/companion_inventory.json").read_text())


def write_run(res: Path, run: str, outcomes=None, rc=None):
    """A completed pytest run's evidence (tests/companion_evidence.py): log, JUnit, exit code, cap, seconds."""
    planned = INV["gpu"] if run == "gpu_companion" else INV["cpu"]
    log, xml, rc0 = CE.evidence(planned, outcomes or {}, xml_name=f"{run}.xml")
    d = res / "20_companion"
    (d / f"{run}.log").write_text(log)
    (d / f"{run}.xml").write_text(xml)
    (d / f"{run}.rc").write_text(f"{rc0 if rc is None else rc}\n")
    (d / f"{run}.cap").write_text("600\n")
    (d / f"{run}.seconds").write_text("390\n")
    # the launcher writes the step's outcome from the two exit records (box/ro_lib.sh ro_companion); so does the fixture
    rcs = [((d / f"{x}.rc").read_text().strip() if (d / f"{x}.rc").exists() else "none") for x in ("cpu_companion", "gpu_companion")]
    (d / "outcome.txt").write_text(f"ran: CPU exit {rcs[0]}, GPU exit {rcs[1]}\n")
    (d / "step_outcome.txt").write_text(f"ran: CPU exit {rcs[0]}, GPU exit {rcs[1]}\n")   # v3: the container's own line


def write_run_partial(res: Path, n: int):
    """A self-consistent GPU run over only the first n planned cases (log, JUnit and exit code all agree)."""
    log, xml, rc = CE.evidence(INV["gpu"][:n], {}, xml_name="gpu_companion.xml")
    d = res / "20_companion"
    (d / "gpu_companion.log").write_text(log)
    (d / "gpu_companion.xml").write_text(xml)
    (d / "gpu_companion.rc").write_text(f"{rc}\n")


def make_complete(res: Path):
    rnd = random.Random(7)
    plan = RS.plan()
    w = lambda rel, txt: (res / rel).parent.mkdir(parents=True, exist_ok=True) or (res / rel).write_text(txt)  # noqa: E731
    w("batch_env.txt", f"utc=x\nimage_id={RS.MAIN_IMAGE_ID}\ngpu=NVIDIA H200, 143771 MiB\nscratch=/var/tmp/m0e_ro_weights_x\ntree=/tmp/m0e_ro_tree_x\n"
      "container_decode=m0e_ro_dec_1_2\ncontainer_companion=m0e_ro_comp_1_3\n")
    w("patch_md5.txt", RS.PATCH_MD5 + "\n")
    w("00_setup/tree.rc", "0\n")
    w("00_setup/tree.seconds", "12\n")
    w("fetch/fetch_state.json", json.dumps({"status": "complete", "items_done": 110, "items_total": 110, "bytes_used": 18119479296, "elapsed_s": 62.1}))
    w("10_decode/outcome.txt", "ran: the decode process exited 0 after 95 s (cap 240 s)\n")
    w("10_decode/step_outcome.txt", "ran: the decode process exited 0 after 95 s (cap 240 s)\n")
    w("10_decode/container_run.rc", "0\n")
    w("10_decode/probe.rc", "0\n")
    w("10_decode/probe.cap", "240\n")
    w("10_decode/probe.seconds", "95\n")
    w("10_decode/probe.log", "".join(f"{it['tag']}: done 1.2s\n" for it in plan))
    w("10_decode/container_name.txt", "m0e_ro_dec_1_2\n")
    w("10_decode/container_final.txt", "absent\n")
    st = {"stage": "decode", "started_utc": "x", "schema": "m0e_ro_decode_v2", "configs_md5": dict(RS.CONFIG_MD5), "cuda_sha256": CUDA_SHA,
          "main_bounds": list(RS.MAIN_BOUNDS), "items_planned": [it["tag"] for it in plan], "items_done": [it["tag"] for it in plan],
          "items_failed": [], "started_epoch": 1.5,
          "build": {"family": "SC6", "defines": ["-DWGS_PRMT_SCALES=1", "-DWGS_SC6_SCALES=1"], "name": "sgl_muse_wgs_moe_738f2613_sc6_sm90a",
                    "seconds": 53.5}, "status": "DONE", "ended_utc": "y"}
    w("10_decode/run/stage_decode.json", json.dumps(st))
    for it in plan:
        rows = {f"t{T}": {"T": T, "calls": 32, "finite": True,
                          "per_expert": {"bias": [rnd.uniform(0, .2) for _ in range(32)], "excess": [rnd.uniform(0, 4e-3) for _ in range(32)]},
                          "pooled": {"bias": 0.02, "excess": 3e-4}, "error": None} for T in (1, 8)}
        w(f"10_decode/run/items/{it['tag']}.json", json.dumps({"item": it["tag"], "layer": it["layer"], "rank": it["rank"], "build": "SC6",
                                                              "ext": "sgl_muse_wgs_moe_738f2613_sc6_sm90a", "decode_rows": rows,
                                                              "seconds": 1.2, "utc": "z"}))
    w("20_companion/container_run.rc", "0\n")
    w("20_companion/container_name.txt", "m0e_ro_comp_1_3\n")
    w("20_companion/container_final.txt", "absent\n")
    w("20_companion/pytest_version.log", "8.3.4\n")
    w("20_companion/pytest_version.rc", "0\n")
    (res / "20_companion").mkdir(parents=True, exist_ok=True)
    for run in ("cpu_companion", "gpu_companion"):
        write_run(res, run)
    w("cleanup_verified.txt", "1\n")
    w("cleanup_receipt.json", json.dumps({"verified": True, "by": "launcher", "container": "m0e_ro_comp_1_3", "container_absent": True,
                                          "scratch": "/var/tmp/m0e_ro_weights_x", "scratch_absent": True, "checked_utc": "u"}))
    w("containers_final.txt", "m0e_ro_dec_1_2 absent\nm0e_ro_comp_1_3 absent\n")
    w("host_sessions.txt", "4101 5000 md5sum\n4102 5001 bash\n4103 5002 fetcher\n")
    w("host_sessions_final.txt", "sessions=3 live=0 killed=0 still_running=0 not_swept=0 ok=1\n")
    w("watchdog_final.txt", "stopped\n")
    w("summary_container_final.txt", "absent\n")
    w("publication.txt", "published\n")
    w("scratch_removed.txt", "scratch_removed=yes\n")
    w("tree_removed.txt", "removed\n")
    w("late_signal.txt", "0\n")


def summarize(res: Path):
    p = subprocess.run([sys.executable, "-I", "-B", str(SUMMARY), "--results", str(res)], capture_output=True, text=True, timeout=60)
    rep = json.loads((res / "report.json").read_text()) if (res / "report.json").exists() else None
    md = (res / "REPORT_ONLY.md").read_text() if (res / "REPORT_ONLY.md").exists() else None
    return p.returncode, rep, md, p.stderr


def edit_json(res, rel, fn):
    p = res / rel
    d = json.loads(p.read_text())
    fn(d)
    p.write_text(json.dumps(d))


def edit_xml(res, run, fn):
    """Apply fn(root, suite) to a run's JUnit, keeping pytest's envelope otherwise."""
    import xml.etree.ElementTree as ET
    p = res / "20_companion" / f"{run}.xml"
    root = ET.fromstring(p.read_bytes())
    fn(root, root[0])
    p.write_bytes(ET.tostring(root))


GPU0 = INV["gpu"][0]
SOL_CASES = {   # Sol's re-check of the first packet (REVIEW_sol.md blockers 2 and 3), as literal fixtures
    "gpu_log_missing": lambda r: (r / "20_companion/gpu_companion.log").unlink(),
    "both_logs_missing": lambda r: ((r / "20_companion/gpu_companion.log").unlink(), (r / "20_companion/cpu_companion.log").unlink()),
    "gpu_log_empty": lambda r: (r / "20_companion/gpu_companion.log").write_text(""),
    "gpu_log_garbage": lambda r: (r / "20_companion/gpu_companion.log").write_text("not a pytest run\n"),
    "junit_wrong_root": lambda r: (r / "20_companion/gpu_companion.xml").write_text("<not-junit>" + "<testcase/>" * 141 + "</not-junit>"),
    "junit_duplicate_cases": lambda r: edit_xml(r, "gpu_companion", lambda root, s: [tc.set("name", INV["gpu"][0].split("::")[1]) for tc in s]),
    "junit_declares_failure": lambda r: edit_xml(r, "gpu_companion", lambda root, s: (s.set("tests", "142"), s.set("failures", "1"))),
    "junit_partial": lambda r: edit_xml(r, "gpu_companion", lambda root, s: s.remove(s[-1])),
}


def fixtures(base: Path):
    def case(name, mut, status, finding=None, n=None):
        with tempfile.TemporaryDirectory() as td:
            res = Path(td) / "r"
            shutil.copytree(base, res)
            if mut:
                mut(res)
            rc, rep, md, err = summarize(res)
            ok = rep is not None and md is not None and rep["status"] == status and rep["verdict"] is None and rc == (0 if status == "COMPLETE" else 3)
            if finding:
                ok = ok and any(finding in x for x in rep["findings"])
            if n is not None:
                ok = ok and len(rep["findings"]) == n
            check(f"{name}: {status}" + (f", finding '{finding}'" if finding else "") + (f", {n} findings" if n is not None else ""), ok,
                  (rc, rep and rep["status"], rep and rep["findings"][:4], err[-300:]))
            return rep

    rep = case("Y0 the complete fixture (read back: published, watchdog stopped)", None, "COMPLETE", n=0)
    with tempfile.TemporaryDirectory() as td:
        res = Path(td) / "r"
        shutil.copytree(base, res)
        for f in ("publication.txt", "watchdog_final.txt", "summary_container_final.txt", "report.json", "REPORT_ONLY.md"):
            (res / f).unlink(missing_ok=True)
        pr = subprocess.run([sys.executable, "-I", "-B", str(SUMMARY), "--results", str(res), "--provisional"], capture_output=True, text=True, timeout=60)
        prov = json.loads((res / "report.provisional.json").read_text()) if (res / "report.provisional.json").exists() else {}
        check("Y0p the box's provisional run (before publication): COMPLETE, written ONLY as report.provisional.*",
              pr.returncode == 0 and prov.get("status") == "COMPLETE" and not (res / "report.json").exists()
              and (res / "REPORT_ONLY.provisional.md").exists(), (pr.returncode, prov.get("findings")))
    t1 = rep["decode"]["items"]["L17.r0"]["t1"]
    check("Y0b fractions are of the MAIN bounds (bias / 0.130, excess / 2.70e-3)",
          math.isclose(t1["per_expert_max_bias_frac"], t1["per_expert_max_bias"] / 0.130) and math.isclose(t1["pooled_excess_frac"], 3e-4 / 2.7e-3))
    case("Y1 a per-expert fraction above 1 at T = 1 is a value, not a finding (1-row blocks)",
         lambda r: edit_json(r, "10_decode/run/items/L17.r0.json", lambda d: d["decode_rows"]["t1"]["per_expert"]["bias"].__setitem__(3, 0.5)), "COMPLETE", n=0)
    case("Y2 a pooled statistic above its bound is a finding", lambda r: edit_json(r, "10_decode/run/items/L17.r1.json",
         lambda d: d["decode_rows"]["t8"]["pooled"].__setitem__("excess", 0.01)), "COMPLETE", "pooled excess 0.01 is 3.70x the MAIN bound")
    case("Y3 non-finite decode output is a finding (the item still observed)", lambda r: edit_json(r, "10_decode/run/items/L17.r2.json",
         lambda d: d["decode_rows"]["t1"].__setitem__("finite", False)), "COMPLETE", "L17.r2 t1: NON-FINITE")
    case("Y4 an error at T = 8 leaves the item unobserved", lambda r: edit_json(r, "10_decode/run/items/L44.r0.json",
         lambda d: d["decode_rows"].__setitem__("t8", {"T": 8, "calls": 32, "finite": None, "per_expert": None, "pooled": None, "error": "CUDA error"})),
         "INCOMPLETE", "L44.r0 t8: ERROR CUDA error")
    case("Y5 a missing item record", lambda r: (r / "10_decode/run/items/L6.r3.json").unlink(), "INCOMPLETE", "decode L6.r3: record no record")
    case("Y6 the decode process timed out", lambda r: (r / "10_decode/probe.rc").write_text("124\n"), "INCOMPLETE", "decode process TIMED OUT")
    case("Y7 the decode step not run", lambda r: (r / "10_decode/outcome.txt").write_text("not run: 50 s left in the decode window\n"),
         "INCOMPLETE", "decode rows NOT RUN")
    case("Y8 the stage crashed", lambda r: edit_json(r, "10_decode/run/stage_decode.json", lambda d: d.update(status="CRASH", error="RuntimeError: x", traceback="t")),
         "INCOMPLETE", "decode process CRASHED")
    case("Y9 the wrong CUDA source", lambda r: edit_json(r, "10_decode/run/stage_decode.json", lambda d: d.update(cuda_sha256="0" * 64)),
         "INCOMPLETE", "assembled CUDA sha256")
    case("Y10 a library of another tag", lambda r: edit_json(r, "10_decode/run/items/L17.r3.json", lambda d: d.update(ext="sgl_muse_wgs_moe_deadbeef_sc6_sm90a")),
         "INCOMPLETE", "is not of tag 738f2613")
    case("Y11 a fully recorded GPU test failure (3 failed, rc 1, log and JUnit agree): COMPLETE with findings",
         lambda r: write_run(r, "gpu_companion", {x: "failed" for x in INV["gpu"][:3]}), "COMPLETE", "3 failed, 0 errors")
    case("Y11b the same failure is also reported as the exit code", lambda r: write_run(r, "gpu_companion", {x: "failed" for x in INV["gpu"][:3]}),
         "COMPLETE", "GPU test FAILED: pytest exit 1")
    case("Y12 a GPU test timeout", lambda r: (r / "20_companion/gpu_companion.rc").write_text("137\n"), "INCOMPLETE", "GPU test TIMED OUT")
    case("Y13 no GPU JUnit", lambda r: (r / "20_companion/gpu_companion.xml").unlink(), "INCOMPLETE", "JUnit: no JUnit file")
    case("Y14 an unparsable JUnit", lambda r: (r / "20_companion/cpu_companion.xml").write_text("<testsuite"), "INCOMPLETE", "JUnit: the JUnit file is not well-formed XML")
    case("Y15 pytest missing in the image", lambda r: (r / "20_companion/outcome.txt").write_text(
         "not run: pytest is not importable in the judge image (pytest_version.log); nothing was installed\n"), "INCOMPLETE", "pytest is not importable")
    case("Y16 a GPU record of 135 cases (6 planned missing) is PARTIAL evidence: INCOMPLETE (v2 rule; the first packet said COMPLETE)",
         lambda r: edit_xml(r, "gpu_companion", lambda root, s: ([s.remove(s[-1]) for _ in range(6)], s.set("tests", "135"))), "INCOMPLETE",
         "the cases are not the planned inventory")
    case("Y16b the full GPU inventory with 6 skipped, consistent everywhere: COMPLETE with a finding",
         lambda r: write_run(r, "gpu_companion", {x: "skipped" for x in INV["gpu"][-6:]}), "COMPLETE", "6 of 141 skipped")
    case("Y17 the CPU files with 2 errors (rc 1, consistent): COMPLETE, '70 passed of 72'",
         lambda r: write_run(r, "cpu_companion", {x: "error" for x in INV["cpu"][:2]}), "COMPLETE", "70 passed of 72")
    case("Y18 a GPU run skipped for time", lambda r: ((r / "20_companion/gpu_companion.rc").unlink(), (r / "20_companion/gpu_companion.skipped").write_text("not started: 200 s left\n")),
         "INCOMPLETE", "GPU test not run: not started")
    case("Y19 the cleanup not verified", lambda r: (r / "cleanup_verified.txt").write_text("0\n"), "INCOMPLETE", "cleanup NOT verified")
    case("Y20 a container not confirmed removed", lambda r: (r / "20_companion/container_final.txt").write_text("PRESENT_OR_UNKNOWN\n"),
         "COMPLETE", "companion container m0e_ro_comp_1_3 not confirmed removed")
    case("Y21 another judge image", lambda r: (r / "batch_env.txt").write_text((r / "batch_env.txt").read_text().replace(RS.MAIN_IMAGE_ID, "sha256:0000")),
         "COMPLETE", "is not the main job's")
    case("Y22 the weight fetch incomplete", lambda r: edit_json(r, "fetch/fetch_state.json", lambda d: d.update(status="aborted")), "COMPLETE", "weight fetch status 'aborted'")
    case("Y23 an item record naming another layer", lambda r: edit_json(r, "10_decode/run/items/L24.r5.json", lambda d: d.update(layer=25)), "INCOMPLETE", "the plan says L24.r5 24 5")
    case("Y24 an empty results directory (nothing ran): a summary, INCOMPLETE", lambda r: [shutil.rmtree(x) if x.is_dir() else x.unlink() for x in list(r.iterdir())],
         "INCOMPLETE", "the step left no outcome record")
    case("Y25 a container this job made but the final inventory does not list", lambda r: (r / "containers_final.txt").write_text("m0e_ro_comp_1_3 absent\n"),
         "INCOMPLETE", "cleanup NOT verified")
    case("Y26 a receipt naming another scratch", lambda r: edit_json(r, "cleanup_receipt.json", lambda d: d.update(scratch="/var/tmp/m0e_weights_RKuGb4")),
         "INCOMPLETE", "cleanup NOT verified")
    case("Y27 a negative excess is malformed (block_stats' excess is an L2 ratio)", lambda r: edit_json(r, "10_decode/run/items/L17.r0.json",
         lambda d: d["decode_rows"]["t8"]["per_expert"]["excess"].__setitem__(0, -1e-4)), "INCOMPLETE", "a negative per-expert excess")
    case("Y28 a negative bias is an observation (block_stats' bias is signed)", lambda r: edit_json(r, "10_decode/run/items/L17.r0.json",
         lambda d: d["decode_rows"]["t8"]["per_expert"]["bias"].__setitem__(0, -0.05)), "COMPLETE", n=0)
    # ---- v2, blocker 2 (logs) and 3 (JUnit): Sol's eight cases, literally, then the further rules
    for k, mut in SOL_CASES.items():
        case(f"SOL-{k}: INCOMPLETE", mut, "INCOMPLETE", "evidence not complete and consistent")
    case("L1 a truncated GPU log (its final summary line cut off)", lambda r: (r / "20_companion/gpu_companion.log").write_text(
         "".join((r / "20_companion/gpu_companion.log").read_text().splitlines(True)[:-3])), "INCOMPLETE", "does not END with pytest's final summary line")
    case("L2 a GPU log that is not UTF-8", lambda r: (r / "20_companion/gpu_companion.log").write_bytes(b"\xff\xfe" + b"x" * 10), "INCOMPLETE", "not UTF-8")
    case("L3 the CPU exit-code record missing", lambda r: (r / "20_companion/cpu_companion.rc").unlink(), "INCOMPLETE", "no exit code recorded")
    case("L4 the log's summary disagrees with the JUnit (log: 1 failed, JUnit: all passed)", lambda r: (r / "20_companion/gpu_companion.log").write_text(
         (r / "20_companion/gpu_companion.log").read_text().replace("141 passed", "1 failed, 140 passed")), "INCOMPLETE", "disagrees with the JUnit's")
    case("L5 one case's outcome differs between the log and the JUnit", lambda r: (r / "20_companion/gpu_companion.log").write_text(
         (r / "20_companion/gpu_companion.log").read_text().replace(f"test/{GPU0} PASSED", f"test/{GPU0} FAILED")), "INCOMPLETE", "another outcome in the log")
    case("L6 exit 0 with a recorded failure", lambda r: write_run(r, "gpu_companion", {GPU0: "failed"}, rc=0), "INCOMPLETE", "pytest exit 0 disagrees")
    case("L7 exit 2 (interrupted) with a complete-looking record", lambda r: write_run(r, "gpu_companion", None, rc=2), "INCOMPLETE", "pytest exit 2: not a completed run")
    case("L8 the log collected fewer items than planned", lambda r: (r / "20_companion/gpu_companion.log").write_text(
         (r / "20_companion/gpu_companion.log").read_text().replace("collected 141 items", "collected 140 items")), "INCOMPLETE", "'collected N items' says [140]")
    case("L9 a log with one planned case's result line missing", lambda r: (r / "20_companion/gpu_companion.log").write_text(
         (r / "20_companion/gpu_companion.log").read_text().replace(f"test/{GPU0} PASSED", "")), "INCOMPLETE", "planned missing")
    case("J1 a case outside the inventory replaces a planned one", lambda r: edit_xml(r, "gpu_companion", lambda root, s: s[0].set("name", "test_unplanned")),
         "INCOMPLETE", "unplanned")
    case("J2 a <testcase> nested outside the suite's direct children", lambda r: edit_xml(r, "gpu_companion",
         lambda root, s: s[0].append(__import__("xml.etree.ElementTree", fromlist=["x"]).Element("testcase", classname="a", name="b"))), "INCOMPLETE",
         "outside the one suite's direct children")
    case("J3 a case with two outcomes", lambda r: edit_xml(r, "gpu_companion", lambda root, s: (
         s[0].append(__import__("xml.etree.ElementTree", fromlist=["x"]).Element("failure")), s[0].append(__import__("xml.etree.ElementTree", fromlist=["x"]).Element("skipped")))),
         "INCOMPLETE", "more than one outcome")
    case("J4 a suite without declared totals", lambda r: edit_xml(r, "gpu_companion", lambda root, s: [s.attrib.pop(k) for k in ("tests", "failures", "errors", "skipped")]),
         "INCOMPLETE", "is not a declared count")
    case("J5 two suites in the envelope", lambda r: edit_xml(r, "gpu_companion", lambda root, s: root.append(__import__("xml.etree.ElementTree", fromlist=["x"]).Element("testsuite"))),
         "INCOMPLETE", "not exactly one <testsuite>")
    case("J6 a JUnit with a DTD is refused", lambda r: (r / "20_companion/gpu_companion.xml").write_text("<!DOCTYPE x [<!ENTITY a 'b'>]>" +
         (r / "20_companion/gpu_companion.xml").read_text().split("?>", 1)[1]), "INCOMPLETE", "carries a DTD")
    case("J7 a valid suite inside a non-pytest envelope", lambda r: (r / "20_companion/gpu_companion.xml").write_text(
         "<results>" + (r / "20_companion/gpu_companion.xml").read_text().split("<testsuites name=\"pytest tests\">", 1)[1].replace("</testsuites>", "") + "</results>"),
         "INCOMPLETE", "is not pytest's")
    case("J8 the full inventory plus one planned case recorded twice (tests=142)", lambda r: edit_xml(r, "gpu_companion",
         lambda root, s: (s.append(__import__("copy").deepcopy(s[0])), s.set("tests", "142"))), "INCOMPLETE", "a duplicate test case")
    case("J9 a consistent run of only 135 of the 141 planned cases (log, JUnit and exit code agree)", lambda r: write_run_partial(r, 135),
         "INCOMPLETE", "the cases are not the planned inventory")
    case("H1 a host process still running after the cleanup's sweep: not verified", lambda r: (r / "host_sessions_final.txt").write_text(
         "sessions=3 live=1 killed=1 still_running=1 not_swept=0 ok=0\n4102 bash killed=1 result=still_running pids=4107\n"), "INCOMPLETE", "a HOST PROCESS of this job is still running")
    case("H2 a leftover host process the sweep killed and verified gone: verified, with a finding", lambda r: (r / "host_sessions_final.txt").write_text(
         "sessions=3 live=1 killed=1 still_running=0 not_swept=0 ok=1\n4102 bash killed=1 result=gone\n"), "COMPLETE", "the cleanup killed leftover host process(es)")
    case("H3 no final host sweep record", lambda r: (r / "host_sessions_final.txt").unlink(), "INCOMPLETE", "no valid final host sweep record")
    case("H4 the watchdog not confirmed stopped (read back)", lambda r: (r / "watchdog_final.txt").write_text("RUNNING after its stop\n"), "INCOMPLETE", "was not published as verified")
    case("H5 a malformed sweep record", lambda r: (r / "host_sessions_final.txt").write_text("sessions=3 ok=1\n"), "INCOMPLETE", "no valid final host sweep record")
    # ---- v3: Sol's re-check of v2 (REVIEW_sol.md), his five summary cases literally (the sweep record is v3's final one)
    case("SOL2-final_failure: INCOMPLETE", lambda r: (r / "host_sessions_final.txt").write_text(
         "sessions=5 live=1 killed=1 still_running=1 not_swept=0 ok=0\n4104 python3 killed=1 result=still_running pids=4105\n"), "INCOMPLETE", "does not reconcile")
    case("SOL2-corrupt_session_list: INCOMPLETE", lambda r: (r / "host_sessions.txt").write_text("garbage\n"), "INCOMPLETE", "malformed line")
    case("SOL2-empty_session_list: INCOMPLETE", lambda r: (r / "host_sessions.txt").write_text(""), "INCOMPLETE", "missing or empty")
    case("SOL2-contradictory_sweep_totals: INCOMPLETE", lambda r: (r / "host_sessions_final.txt").write_text(
         "sessions=1 live=999 killed=0 still_running=0 not_swept=0 ok=1\n"), "INCOMPLETE", "does not reconcile")
    case("SOL2-empty_done_and_garbage_decode_log: INCOMPLETE", lambda r: (edit_json(r, "10_decode/run/stage_decode.json", lambda d: d.update(items_done=[])),
         (r / "10_decode/probe.log").write_text("not a decode run\n")), "INCOMPLETE", "not all 20 planned items done exactly once")
    # ---- v3: each evidence file on its own
    case("V1 the ledger names a session twice", lambda r: (r / "host_sessions.txt").write_text("4101 5000 md5sum\n4101 5000 md5sum\n4103 5002 fetcher\n"),
         "INCOMPLETE", "names a session twice")
    case("V2 a sweep row for a session the ledger does not have", lambda r: (r / "host_sessions_final.txt").write_text(
         "sessions=3 live=1 killed=1 still_running=0 not_swept=0 ok=1\n9999 bash killed=1 result=gone\n"), "INCOMPLETE", "does not reconcile")
    case("V3 a session not swept before the sweep's end", lambda r: (r / "host_sessions_final.txt").write_text(
         "sessions=3 live=0 killed=0 still_running=0 not_swept=1 ok=0\n4103 fetcher result=not_swept\n"), "INCOMPLETE", "was not swept before the sweep's end")
    case("V4 a sweep that says ok while its rows show a survivor", lambda r: (r / "host_sessions_final.txt").write_text(
         "sessions=3 live=1 killed=1 still_running=1 not_swept=0 ok=1\n4102 bash killed=1 result=still_running pids=4107\n"), "INCOMPLETE", "does not reconcile")
    case("V5 the summary was withheld (publication record)", lambda r: (r / "publication.txt").write_text("withheld: the summary container is present; \n"),
         "INCOMPLETE", "was not published as verified")
    case("V6 the summary container not confirmed gone", lambda r: (r / "summary_container_final.txt").write_text("present\n"), "INCOMPLETE", "was not published as verified")
    case("V7 no publication record", lambda r: (r / "publication.txt").unlink(), "INCOMPLETE", "was not published as verified")
    case("V8 the decode container's own outcome differs from the step's", lambda r: (r / "10_decode/step_outcome.txt").write_text("ran: the decode process exited 0 after 1 s (cap 240 s)\n"),
         "INCOMPLETE", "the decode container's own outcome")
    case("V9 the companion container's own outcome missing", lambda r: (r / "20_companion/step_outcome.txt").unlink(), "INCOMPLETE", "the companion container's own outcome")
    case("V10 one planned item missing from the done list (its record and log line present)", lambda r: edit_json(r, "10_decode/run/stage_decode.json",
         lambda d: d["items_done"].pop()), "INCOMPLETE", "not all 20 planned items done exactly once")
    case("V11 an item done twice in the done list", lambda r: edit_json(r, "10_decode/run/stage_decode.json",
         lambda d: d["items_done"].__setitem__(-1, d["items_done"][0])), "INCOMPLETE", "not all 20 planned items done exactly once")
    case("V12 the decode log has an ERROR line for a planned item", lambda r: (r / "10_decode/probe.log").write_text(
         (r / "10_decode/probe.log").read_text() + "L6.r3: ERROR RuntimeError: x\n"), "INCOMPLETE", "with an ERROR line")
    case("V13 the decode log has two done lines for one item", lambda r: (r / "10_decode/probe.log").write_text(
         (r / "10_decode/probe.log").read_text() + "L6.r3: done 1.0s\n"), "INCOMPLETE", "without exactly one 'done' line")
    case("V14 the decode step was cut by its container's kill", lambda r: ((r / "10_decode/outcome.txt").write_text(
         "cut: the decode container did not finish by its work end and was killed (no step outcome)\n"), (r / "10_decode/step_outcome.txt").unlink()),
         "INCOMPLETE", "decode rows NOT RUN: cut")
    case("D1 the decode process log missing", lambda r: (r / "10_decode/probe.log").unlink(), "INCOMPLETE", "decode process log missing")
    case("D2 the decode log lacks an item the stage lists done", lambda r: (r / "10_decode/probe.log").write_text("L17.r0: done 1s\n"),
         "INCOMPLETE", "19 planned item(s) without exactly one 'done' line")
    case("D3 the decode container start record missing", lambda r: (r / "10_decode/container_run.rc").unlink(), "INCOMPLETE", "container start record is not 0")
    case("C1 the stage record's config md5s are not the sealed ones (blocker 4)", lambda r: edit_json(r, "10_decode/run/stage_decode.json",
         lambda d: d["configs_md5"].__setitem__("config.json", "0" * 32)), "INCOMPLETE", "configs_md5")


# ------------------------------------------------------------------------------------------ mutation test
TIMESTAMPS = {"utc", "started_utc", "ended_utc", "checked_utc"}
FIGURES = {"seconds", "started_epoch", "elapsed_s", "bytes_used"}


def whitelist(rel: str, path: tuple, kind: str):
    """The reason a JSON mutation may leave the summary unchanged, or None (it must then change the status or a finding)."""
    key = next((k for k in reversed(path) if isinstance(k, str)), "")
    value_kinds = ("value x 1.5",)
    if key in ("bias", "excess") and kind in value_kinds:
        return "a decode statistic: the observation itself (reported as a value)"
    if key == "bias" and kind == "negative":
        return "block_stats' bias is signed: a negative bias is an observation"
    if key in FIGURES and kind in value_kinds:
        return "diagnostic: a duration, timestamp or size; not completion or stop evidence"
    if key in TIMESTAMPS and kind == "string":
        return "a timestamp label replaced by another string"
    if rel == "fetch/fetch_state.json" and key != "status" and path[-1] != "status":
        return "fetcher diagnostics (structural changes included): only the fetch status is judged; the item observations are judged from their own records"
    if rel == "10_decode/run/stage_decode.json" and path[:1] == ("build",) and key == "defines":
        return "diagnostic only (structural changes included): the build's flag list; the family and library tag are judged instead, and nothing here validates compiler flags"
    if rel == "cleanup_receipt.json" and key in ("by", "checked_utc") and kind in ("string",) + value_kinds:
        return "a receipt label or timestamp"
    return None


def whitelist_text(rel: str, kind: str):
    """v2 (Sol's blocker 2): no blanket log exemption. Each file the summary deliberately does not judge, named, with why."""
    if rel.endswith((".seconds", ".cap")) or rel == "00_setup/tree.seconds":
        return "diagnostic: a duration or cap; the summary certifies no runtime or budget from it"
    if rel == "scratch_removed.txt":
        return "redundant: the scratch is judged by the cleanup receipt's scratch_absent"
    if rel == "late_signal.txt":
        return "diagnostic: only the value 1 records a late signal; it cannot certify that no signal came"
    if rel == "20_companion/pytest_version.log" and kind == "changed":
        return "the version text is reported; the probe's exit code and a nonempty text are judged"
    return None


def leaf_paths(v, path=()):
    if isinstance(v, dict):
        yield path, v
        for k, x in v.items():
            yield from leaf_paths(x, path + (k,))
    elif isinstance(v, list):
        yield path, v
        for i, x in enumerate(v[:3]):
            yield from leaf_paths(x, path + (i,))
    else:
        yield path, v


def get(d, path):
    for k in path:
        d = d[k]
    return d


def json_mutations(d):
    for path, v in list(leaf_paths(d)):
        if not path:
            continue
        parent, key = get(d, path[:-1]), path[-1]
        if isinstance(parent, dict):
            yield path, "delete", lambda x, p=path: get(x, p[:-1]).pop(p[-1])
        for label, new in (("None", None), ("string", "x"), ("negative", -1), ("list", [1]), ("NaN", float("nan")), ("dict", {"a": 1}), ("True", True)):
            if new == v and type(new) is type(v):
                continue
            yield path, label, lambda x, p=path, n=new: get(x, p[:-1]).__setitem__(p[-1], copy.deepcopy(n))
        if isinstance(v, list) and len(v) > 1:
            yield path, "shorter list", lambda x, p=path: get(x, p).pop()
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            yield path, "value x 1.5", lambda x, p=path: get(x, p[:-1]).__setitem__(p[-1], get(x, p) * 1.5 + 0.001)
    for path, v in list(leaf_paths(d)):
        if isinstance(v, dict):
            yield path + ("<new>",), "add unknown key", lambda x, p=path: get(x, p).__setitem__("unexpected_key", 1)


def mutation_test(base: Path):
    rc0, rep0, _, _ = summarize(base)
    key0 = (rep0["status"], sorted(rep0["findings"]))
    jsons = ["10_decode/run/stage_decode.json", "10_decode/run/items/L17.r0.json", "10_decode/run/items/L52.r7.json",
             "fetch/fetch_state.json", "cleanup_receipt.json"]
    texts = [str(p.relative_to(base)) for p in sorted(base.rglob("*")) if p.is_file() and p.suffix not in (".json",) and p.name != "REPORT_ONLY.md"]
    # every pytest log, JUnit file and exit code of both runs is in `texts` (deleted / emptied / garbage / truncated), and none is whitelisted
    n = changed = white = crash = 0
    unwhitelisted, reasons = [], {}
    with tempfile.TemporaryDirectory() as td:
        res = Path(td) / "r"

        def trial(label, mutate, wl_reason=None):
            nonlocal n, changed, white, crash
            if res.exists():
                shutil.rmtree(res)
            shutil.copytree(base, res)
            for f in ("report.json", "REPORT_ONLY.md"):
                (res / f).unlink(missing_ok=True)
            mutate(res)
            rc, rep, md, err = summarize(res)
            n += 1
            if rep is None or md is None or rc not in (0, 3) or "SUMMARY ERROR" in json.dumps(rep.get("findings", [])):
                crash += 1
                unwhitelisted.append((label, "CRASH or no summary", err[-200:]))
                return
            if (rep["status"], sorted(rep["findings"])) != key0:
                changed += 1
            elif wl_reason:
                white += 1
                reasons[wl_reason] = reasons.get(wl_reason, 0) + 1
            else:
                unwhitelisted.append((label, "no change", ""))

        for rel in jsons:
            d0 = json.loads((base / rel).read_text())
            for path, kind, fn in json_mutations(copy.deepcopy(d0)):
                wl = whitelist(rel, path, kind)
                def mut(r, rel=rel, fn=fn):
                    d = json.loads((r / rel).read_text())
                    fn(d)
                    (r / rel).write_text(json.dumps(d))
                trial(f"{rel}:{'/'.join(map(str, path))}:{kind}", mut, wl)
            for kind, f in (("deleted", lambda p: p.unlink()), ("empty", lambda p: p.write_text("")), ("invalid JSON", lambda p: p.write_text("{x")),
                            ("truncated", lambda p: p.write_text(p.read_text()[: len(p.read_text()) // 2]))):
                trial(f"{rel}:{kind}", lambda r, rel=rel, f=f: f(r / rel), None)
        for rel in texts:
            for kind, f in (("deleted", lambda p: p.unlink()), ("empty", lambda p: p.write_text("")), ("changed", lambda p: p.write_text("garbage\n")),
                            ("truncated", lambda p: p.write_bytes(p.read_bytes()[: len(p.read_bytes()) // 2]))):
                if kind == "truncated" and len((base / rel).read_bytes()) < 40:
                    continue   # a one-value record: "changed" covers it
                trial(f"{rel}:{kind}", lambda r, rel=rel, f=f: f(r / rel), whitelist_text(rel, kind))
    (HERE / "out").mkdir(exist_ok=True)
    (HERE / "out/mutation_summary.json").write_text(json.dumps({"mutations": n, "changed": changed, "whitelisted_unchanged": white, "crashes": crash,
                                                                "unwhitelisted_unchanged": unwhitelisted,
                                                                "whitelist_reasons": reasons}, indent=1) + "\n")
    print(f"MUTATION {n} mutations: {changed} change the status or findings, {white} allowed (diagnostic fields or the observations themselves; reasons below), {crash} crashes, "
          f"{len(unwhitelisted)} NOT whitelisted and unchanged")
    for u in unwhitelisted[:30]:
        print("   UNCAUGHT", u)
    for r_, c_ in sorted(reasons.items(), key=lambda x: -x[1]):
        print(f"   whitelisted {c_:4d}: {r_}")
    check(f"Z the mutation test: 0 crashes and 0 non-whitelisted mutations that change nothing ({n} mutations)", crash == 0 and not unwhitelisted,
          unwhitelisted[:5])


def main() -> int:
    with tempfile.TemporaryDirectory() as td:
        base = Path(td) / "complete"
        base.mkdir()
        make_complete(base)
        fixtures(base)
        if not os.environ.get("RO_SUMMARY_FIXTURES_ONLY"):
            mutation_test(base)
    n = sum(RESULTS)
    print(f"RO_SUMMARY_TESTS {n}/{len(RESULTS)} OK")
    return 0 if n == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
