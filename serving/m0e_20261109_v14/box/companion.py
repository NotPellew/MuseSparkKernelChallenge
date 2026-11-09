#!/usr/bin/env python3
"""REPORT ONLY (v14; Yannic, 2026-11-09 ~09:55 UTC, AskUserQuestion): the companion SM90 GPU regression test of patch
8c74d628 (serving/m0e_reshape_20261109_v4_companion/, GPU_RUN.md), run by box/companion.sh after BOTH verdicts are written.
Standard library only. Nothing here is a verdict input: box/m0e_score.py, box/stage2b_score.py and box/verdicts.py never
read 40_companion/, and the launcher's exit code is the verdicts' code whatever happens here.

  python3 -I companion.py eligible --results DIR --job-exit N --cleanup-verified 0|1 --snapshot PATH
      prints RUN, or "not run: <reason>" (exit 0 either way). RUN only if the cleanup was verified, the job exit is 0 and
      verdicts.json says STAGE 2 PASS and PASS with job_exit 0, and the verified copy of the patched tree exists
      (40_companion/snapshot.txt says "ok PATH"): it never runs after a failed stage 2b or stage 3.
  python3 -I companion.py record --results DIR --job-exit N --cleanup-verified 0|1
      -> 40_companion/companion.json (the run's facts, JUnit counts, findings); "expected" = cleanup verified and job exit 0
      (both verdicts passed): only then is a run that did not happen a finding
  python3 -I companion.py report --results DIR      -> REPORT_ONLY.md (report_only.json's findings, then the companion's)

Findings (for Yannic and both reviewers, never a verdict): not run while the verdicts were PASS / PASS; a run that did not
start or was skipped for time; a nonzero pytest exit; a timeout (exit 124 or 137); a missing or unreadable JUnit file;
failures or errors; skipped cases or a case count other than expected on the GPU file (GPU_RUN.md: 141, all on SM90); a
CPU count other than 72 passed; a container not confirmed removed; a copied file whose md5 is not the pinned one.
"""
from __future__ import annotations

import argparse
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
M0E = HERE.parent
COMP = "serving/m0e_reshape_20261109_v4_companion"
GPU_EXPECTED = 141      # GPU_RUN.md "Expected": 47 cases per scale format, 3 formats
CPU_EXPECTED = 72       # GPU_RUN.md "Expected": 72 passed
RUNS = ("cpu_companion", "gpu_companion")
JUNIT_MAX = 20_000_000


def read(p: Path):
    try:
        return p.read_text().strip()
    except OSError:
        return None


def read_json(p: Path):
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return None


def eligible(results: Path, job_exit: str, cleanup_verified: str, snapshot: str) -> str:
    if cleanup_verified != "1":
        return "not run: the launcher's cleanup was not verified (the job exits 6)"
    if job_exit != "0":
        return f"not run: the job exit is {job_exit} (stage 2b or stage 3 did not pass, or stage 3 did not run)"
    v = read_json(results / "verdicts.json")
    if not isinstance(v, dict):
        return "not run: no readable verdicts.json"
    if v.get("stage2b") != "STAGE 2 PASS" or v.get("stage3") != "PASS" or v.get("job_exit") != 0:
        return (f"not run: verdicts.json says stage 2b {v.get('stage2b')!r}, stage 3 {v.get('stage3')!r}, job exit "
                f"{v.get('job_exit')!r} (it runs only after STAGE 2 PASS and PASS)")
    snap = read(results / "40_companion" / "snapshot.txt")
    if not snapshot or snap != f"ok {snapshot}" or not Path(snapshot).is_dir():
        return f"not run: no verified copy of the patched tree (40_companion/snapshot.txt: {snap!r})"
    return "RUN"


def junit(p: Path) -> dict:
    """Counts and the non-passing cases of one pytest JUnit file; {'present': False} if absent, 'error' if unreadable."""
    if not p.exists():
        return {"present": False}
    data = p.read_bytes()
    if len(data) > JUNIT_MAX or b"<!DOCTYPE" in data or b"<!ENTITY" in data:
        return {"present": True, "error": "refused: too large or carries a DTD"}
    try:
        root = ET.fromstring(data)
    except ET.ParseError as exc:
        return {"present": True, "error": f"not XML: {exc}"[:200]}
    cases, bad = 0, {"failed": [], "error": [], "skipped": []}
    for tc in root.iter("testcase"):
        cases += 1
        name = f"{tc.get('classname', '')}::{tc.get('name', '')}"
        for kind, tagname in (("failed", "failure"), ("error", "error"), ("skipped", "skipped")):
            if tc.find(tagname) is not None:
                bad[kind].append(name)
    out = {"present": True, "cases": cases, "failed": len(bad["failed"]), "errors": len(bad["error"]),
           "skipped": len(bad["skipped"]), "passed": cases - len(bad["failed"]) - len(bad["error"]) - len(bad["skipped"])}
    out["non_passing"] = {k: v[:60] for k, v in bad.items() if v}
    return out


# The bytes box/companion.sh copies into the tree copy (paths inside it): the companion's 8 files (its MD5SUMS, md5
# f5d92aed0aa59457b19b3e8ceda722c3) and a55ab7d5's test/pytest.ini (manifest/a55ab7d5_test_pytest.ini). tools/seal_v14.py
# checks these against the companion's MD5SUMS, the manifest copy and PINS_m0e.md5; the launcher checks PINS at its start.
PINNED = {"test/registered/kernels/ops/moe/test_muse_spark_wgs.py": "9098a403de90c76a7f89ff23cb441a39",
          "test/registered/unit/layers/moe/muse_spark_wgs/test_admission.py": "e7f32bb750a29e67fbee4af23e8fa328",
          "test/registered/unit/layers/moe/muse_spark_wgs/test_lifecycle.py": "44c7ea59d2cb77637698ade7e9fa9f16",
          "test/registered/unit/layers/moe/muse_spark_wgs/test_packing.py": "9924462ba5becad999f9ffaf49768e80",
          "test/registered/unit/layers/moe/muse_spark_wgs/test_runner_dispatch.py": "2744960d7391c6a9c39fe8ab799487fc",
          "test/registered/unit/layers/moe/muse_spark_wgs/test_selftest_launches.py": "2fe327a1520c078727c2b360358a006f",
          "test/registered/unit/layers/moe/muse_spark_wgs/test_selftest_stats.py": "0ed5047aac5cc5f710fcf4c7672eaee8",
          "test/registered/unit/layers/quantization/test_muse_spark_nvfp4_moe_fast_moe.py": "26bdf8553c5b5c9eb8cf1f745679c585",
          "test/pytest.ini": "1bbb1cdb2872e5c27083f565e2a8743e"}


def pinned_md5s() -> dict:
    return dict(PINNED)


def record(results: Path, expected: bool) -> dict:
    d = results / "40_companion"
    rec = {"report_only": True, "expected": expected, "started_utc": read(d / "started_utc.txt"), "not_run": read(d / "not_run"),
           "snapshot": read(d / "snapshot.txt"), "snapshot_removed": read(d / "snapshot_removed.txt"),
           "container": read(d / "container_name.txt"), "container_final": read(d / "container_final.txt"),
           "pytest_version": read(d / "pytest_version.log"), "pytest_version_rc": read(d / "pytest_version.rc"), "runs": {}}
    files = {}
    for line in (read(d / "files.md5") or "").splitlines():
        h, f = line.split(None, 1)
        files[f.strip().lstrip("*")] = h
    want = pinned_md5s()
    rec["files_md5_ok"] = (files == want) if files else None
    rec["files_md5"] = files
    for run in RUNS:
        r = {"skipped": read(d / f"{run}.skipped"), "rc": read(d / f"{run}.rc"), "seconds": read(d / f"{run}.seconds"),
             "cap_s": read(d / f"{run}.cap"), "log": (d / f"{run}.log").exists(), "junit": junit(d / f"{run}.xml")}
        if run == "gpu_companion":
            r["not_started"] = read(d / "gpu_not_run")
        r["timed_out"] = r["rc"] in ("124", "137")
        rec["runs"][run] = r
    rec["findings"] = findings(rec)
    (d / "companion.json").write_text(json.dumps(rec, indent=1) + "\n")
    return rec


def findings(rec: dict) -> list:
    f = []
    if rec["not_run"]:
        if not rec["expected"]:
            return []   # a stage did not pass or the cleanup was not verified: it must not run (PREREG section 10)
        f.append(f"companion GPU test NOT RUN although both verdicts passed: {rec['not_run']}")
    if rec["files_md5_ok"] is False:
        f.append(f"companion files copied with md5s other than the pinned ones: {rec['files_md5']}")
    if rec["container"] and rec["container_final"] != "absent":
        f.append(f"companion container {rec['container']} not confirmed removed ({rec['container_final']})")
    if rec["snapshot_removed"] and rec["snapshot_removed"] != "removed":
        f.append(f"the copy of the patched tree was not removed: {rec['snapshot_removed']}")
    if rec["not_run"]:
        return f
    for run, want in (("cpu_companion", CPU_EXPECTED), ("gpu_companion", GPU_EXPECTED)):
        r, label = rec["runs"][run], "GPU" if run == "gpu_companion" else "CPU"
        if run == "gpu_companion" and r.get("not_started"):
            f.append(f"companion {label} test not started: {r['not_started']}")
            continue
        if r["skipped"]:
            f.append(f"companion {label} test skipped: {r['skipped']}")
            continue
        if r["rc"] is None:
            f.append(f"companion {label} test: no exit code recorded")
            continue
        if r["timed_out"]:
            f.append(f"companion {label} test TIMED OUT (exit {r['rc']}, cap {r['cap_s']} s, {r['seconds']} s)")
        elif r["rc"] == "143":
            f.append(f"companion {label} test interrupted by a signal")
        elif r["rc"] != "0":
            f.append(f"companion {label} test FAILED: pytest exit {r['rc']}")
        j = r["junit"]
        if not j.get("present"):
            f.append(f"companion {label} test: no JUnit file ({run}.xml missing)")
        elif j.get("error"):
            f.append(f"companion {label} test: JUnit file unreadable ({j['error']})")
        else:
            if j["failed"] or j["errors"]:
                f.append(f"companion {label} test: {j['failed']} failed, {j['errors']} errors: {j['non_passing']}")
            if label == "GPU" and (j["cases"] != want or j["skipped"]):
                f.append(f"companion GPU test: {j['cases']} cases, {j['skipped']} skipped (GPU_RUN.md expects {want}, none skipped on SM90)")
            if label == "CPU" and j["passed"] != want:
                f.append(f"companion CPU test: {j['passed']} passed of {j['cases']} (GPU_RUN.md expects {want} passed)")
    return f


def report(results: Path) -> list:
    """REPORT_ONLY.md: every report-only finding in one place, first line the count."""
    ro = read_json(results / "report_only.json")
    comp = read_json(results / "40_companion" / "companion.json")
    if isinstance(ro, dict):
        f_ro = list(ro.get("findings", []))
    else:
        f_ro = ["report_only.json missing or unreadable"] if (results / "summary.json").exists() else []
    if isinstance(comp, dict):
        f_c = list(comp.get("findings", []))
    else:
        f_c = ["40_companion/companion.json missing or unreadable"] if (results / "40_companion").exists() else []
    allf = [f"stage 3 report: {x}" for x in f_ro] + [f"companion: {x}" for x in f_c]
    lines = [f"# REPORT-ONLY FINDINGS for Yannic and both reviewers: {len(allf)} (no verdict input)", "",
             "Nothing here changes VERDICTS.md, verdicts.json, summary.json or the job exit (PREREG_m0e.md section 10).", ""]
    lines += [f"- {x}" for x in allf] or ["- none"]
    if isinstance(comp, dict):
        lines += ["", "## Companion GPU regression test (serving/m0e_reshape_20261109_v4_companion, GPU_RUN.md)", ""]
        if comp.get("not_run"):
            lines.append(f"- {comp['not_run']}")
        for run, r in comp.get("runs", {}).items():
            j = r.get("junit", {})
            lines.append(f"- {run}: exit {r.get('rc')}, {r.get('seconds')} s of a {r.get('cap_s')} s cap, timed out {r.get('timed_out')}, "
                         f"JUnit {'present' if j.get('present') else 'MISSING'}"
                         + (f": {j.get('cases')} cases, {j.get('passed')} passed, {j.get('failed')} failed, {j.get('errors')} errors, "
                            f"{j.get('skipped')} skipped" if j.get("present") and not j.get("error") else "")
                         + (f" (skipped: {r['skipped']})" if r.get("skipped") else "") + (f" ({r['not_started']})" if r.get("not_started") else ""))
        lines.append(f"- pytest in the image: {comp.get('pytest_version')} (rc {comp.get('pytest_version_rc')}); container "
                     f"{comp.get('container')}: {comp.get('container_final')}; copied files match the pins: {comp.get('files_md5_ok')}")
        lines.append("- full outputs: 40_companion/cpu_companion.log, gpu_companion.log, *.xml, *.rc, *.seconds, companion.json")
    if isinstance(ro, dict) and not ro.get("error"):
        lines += ["", "## Stage 3 report-only rows", "", "Decode-width rows and the t32 / t1024 margins: SUMMARY.md, last section, "
                  "and report_only.json."]
    (results / "REPORT_ONLY.md").write_text("\n".join(lines) + "\n")
    print(lines[0])
    for x in allf:
        print(f"REPORT-ONLY FINDING: {x}")
    return allf


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("eligible", "record", "report"))
    ap.add_argument("--results", required=True)
    ap.add_argument("--job-exit")
    ap.add_argument("--cleanup-verified")
    ap.add_argument("--snapshot", default="")
    a = ap.parse_args()
    results = Path(a.results)
    if a.cmd == "eligible":
        print(eligible(results, str(a.job_exit), str(a.cleanup_verified), a.snapshot))
    elif a.cmd == "record":
        record(results, a.cleanup_verified == "1" and str(a.job_exit) == "0")
    else:
        report(results)
    return 0


if __name__ == "__main__":
    sys.exit(main())
