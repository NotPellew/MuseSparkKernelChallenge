#!/usr/bin/env python3
"""Fixtures and a mutation test for box/ro_summary.py (the report-only job's summary; no verdict).

  python3 -I -B serving/m0e_reportonly_20261109/tests/test_summary.py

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


def junit_xml(n, fail=0, skip=0, err=0):
    cases = []
    for i in range(n):
        body = "<failure message='x'/>" if i < fail else ("<error message='e'/>" if i < fail + err else ("<skipped/>" if i < fail + err + skip else ""))
        cases.append(f"<testcase classname='t' name='c{i}'>{body}</testcase>")
    return f"<testsuites><testsuite>{''.join(cases)}</testsuite></testsuites>"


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
    w("10_decode/probe.rc", "0\n")
    w("10_decode/probe.cap", "240\n")
    w("10_decode/probe.seconds", "95\n")
    w("10_decode/container_name.txt", "m0e_ro_dec_1_2\n")
    w("10_decode/container_final.txt", "absent\n")
    st = {"stage": "decode", "started_utc": "x", "schema": "m0e_ro_decode_v1", "cuda_sha256": CUDA_SHA, "main_bounds": list(RS.MAIN_BOUNDS),
          "items_planned": [it["tag"] for it in plan], "items_done": [it["tag"] for it in plan], "items_failed": [], "started_epoch": 1.5,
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
    w("20_companion/outcome.txt", "ran: CPU exit 0, GPU exit 0\n")
    w("20_companion/container_name.txt", "m0e_ro_comp_1_3\n")
    w("20_companion/container_final.txt", "absent\n")
    w("20_companion/pytest_version.log", "8.3.4\n")
    w("20_companion/pytest_version.rc", "0\n")
    for run, n, sec in (("cpu_companion", 72, "14"), ("gpu_companion", 141, "390")):
        w(f"20_companion/{run}.rc", "0\n")
        w(f"20_companion/{run}.cap", "600\n")
        w(f"20_companion/{run}.seconds", sec + "\n")
        w(f"20_companion/{run}.log", "log\n")
        w(f"20_companion/{run}.xml", junit_xml(n))
    w("cleanup_verified.txt", "1\n")
    w("cleanup_receipt.json", json.dumps({"verified": True, "by": "launcher", "container": "m0e_ro_comp_1_3", "container_absent": True,
                                          "scratch": "/var/tmp/m0e_ro_weights_x", "scratch_absent": True, "checked_utc": "u"}))
    w("containers_final.txt", "m0e_ro_dec_1_2 absent\nm0e_ro_comp_1_3 absent\n")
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


def fixtures(base: Path):
    def case(name, mut, status, finding=None, n=None, exit_=None):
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

    rep = case("Y0 the complete fixture", None, "COMPLETE", n=0)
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
    case("Y11 a GPU test failure", lambda r: ((r / "20_companion/gpu_companion.rc").write_text("1\n"), (r / "20_companion/gpu_companion.xml").write_text(junit_xml(141, fail=3))),
         "COMPLETE", "3 failed")
    case("Y12 a GPU test timeout", lambda r: (r / "20_companion/gpu_companion.rc").write_text("137\n"), "INCOMPLETE", "GPU test TIMED OUT")
    case("Y13 no GPU JUnit", lambda r: (r / "20_companion/gpu_companion.xml").unlink(), "INCOMPLETE", "no JUnit file (gpu_companion.xml missing)")
    case("Y14 an unreadable JUnit", lambda r: (r / "20_companion/cpu_companion.xml").write_text("<testsuite"), "INCOMPLETE", "CPU test: JUnit file unreadable")
    case("Y15 pytest missing in the image", lambda r: (r / "20_companion/outcome.txt").write_text(
         "not run: pytest is not importable in the judge image (pytest_version.log); nothing was installed\n"), "INCOMPLETE", "pytest is not importable")
    case("Y16 the GPU file with 135 cases and 6 skipped", lambda r: (r / "20_companion/gpu_companion.xml").write_text(junit_xml(135, skip=6)),
         "COMPLETE", "135 cases, 6 skipped")
    case("Y17 the CPU files with 70 passed", lambda r: (r / "20_companion/cpu_companion.xml").write_text(junit_xml(72, err=2)), "COMPLETE", "70 passed of 72")
    case("Y18 a GPU run skipped for time", lambda r: ((r / "20_companion/gpu_companion.rc").unlink(), (r / "20_companion/gpu_companion.skipped").write_text("not started: 200 s left\n")),
         "INCOMPLETE", "GPU test not run: not started")
    case("Y19 the cleanup not verified", lambda r: (r / "cleanup_verified.txt").write_text("0\n"), "INCOMPLETE", "cleanup NOT verified")
    case("Y20 a container not confirmed removed", lambda r: (r / "20_companion/container_final.txt").write_text("PRESENT_OR_UNKNOWN\n"),
         "COMPLETE", "companion container m0e_ro_comp_1_3 not confirmed removed")
    case("Y21 another judge image", lambda r: (r / "batch_env.txt").write_text((r / "batch_env.txt").read_text().replace(RS.MAIN_IMAGE_ID, "sha256:0000")),
         "COMPLETE", "is not the main job's")
    case("Y25 a container this job made but the final inventory does not list", lambda r: (r / "containers_final.txt").write_text("m0e_ro_comp_1_3 absent\n"),
         "INCOMPLETE", "cleanup NOT verified")
    case("Y26 a receipt naming another scratch", lambda r: edit_json(r, "cleanup_receipt.json", lambda d: d.update(scratch="/var/tmp/m0e_weights_RKuGb4")),
         "INCOMPLETE", "cleanup NOT verified")
    case("Y27 a negative excess is malformed (block_stats' excess is an L2 ratio)", lambda r: edit_json(r, "10_decode/run/items/L17.r0.json",
         lambda d: d["decode_rows"]["t8"]["per_expert"]["excess"].__setitem__(0, -1e-4)), "INCOMPLETE", "a negative per-expert excess")
    case("Y28 a negative bias is an observation (block_stats' bias is signed)", lambda r: edit_json(r, "10_decode/run/items/L17.r0.json",
         lambda d: d["decode_rows"]["t8"]["per_expert"]["bias"].__setitem__(0, -0.05)), "COMPLETE", n=0)
    case("Y22 the weight fetch incomplete", lambda r: edit_json(r, "fetch/fetch_state.json", lambda d: d.update(status="aborted")), "COMPLETE", "weight fetch status 'aborted'")
    case("Y23 an item record naming another layer", lambda r: edit_json(r, "10_decode/run/items/L24.r5.json", lambda d: d.update(layer=25)), "INCOMPLETE", "the plan says L24.r5 24 5")
    case("Y24 an empty results directory (nothing ran): a summary, INCOMPLETE", lambda r: [shutil.rmtree(x) if x.is_dir() else x.unlink() for x in list(r.iterdir())],
         "INCOMPLETE", "the step left no outcome record")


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
        return "a duration, timestamp or size: reported, not judged"
    if key in TIMESTAMPS and kind == "string":
        return "a timestamp label replaced by another string"
    if rel == "fetch/fetch_state.json" and key != "status" and path[-1] != "status":
        return "the pinned fetcher's own record: only its status is judged (its absence is a finding)"
    if rel == "10_decode/run/stage_decode.json" and path[:1] in (("items_done",), ("build",)) and key == "defines":
        return "the build's flag list: its family and library name are judged"
    if rel == "10_decode/run/stage_decode.json" and path[:1] == ("items_done",):
        return "the stage's own done list: each item is judged from its own record"
    if rel == "cleanup_receipt.json" and key in ("by", "checked_utc") and kind in ("string",) + value_kinds:
        return "a receipt label or timestamp"
    return None


def whitelist_text(rel: str, kind: str):
    if rel.endswith((".seconds", ".cap", ".log")) or rel in ("00_setup/tree.seconds", "scratch_removed.txt"):
        return "a reported figure or log, not judged (the receipt and the daemon's answers are)"
    if rel == "late_signal.txt":
        return "only the value 1 is a late signal; absent, empty or other = none recorded"
    if rel.endswith("container_run.err") or rel.endswith("container_id.txt"):
        return "a diagnostic of the container start"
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
            for kind, f in (("deleted", lambda p: p.unlink()), ("empty", lambda p: p.write_text("")), ("changed", lambda p: p.write_text("garbage\n"))):
                trial(f"{rel}:{kind}", lambda r, rel=rel, f=f: f(r / rel), whitelist_text(rel, kind))
    (HERE / "out").mkdir(exist_ok=True)
    (HERE / "out/mutation_summary.json").write_text(json.dumps({"mutations": n, "changed": changed, "whitelisted_unchanged": white, "crashes": crash,
                                                                "unwhitelisted_unchanged": unwhitelisted,
                                                                "whitelist_reasons": reasons}, indent=1) + "\n")
    print(f"MUTATION {n} mutations: {changed} change the status or findings, {white} whitelisted value-only, {crash} crashes, "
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
