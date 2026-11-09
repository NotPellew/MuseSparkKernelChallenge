#!/usr/bin/env python3
"""The report-only job's summary (serving/m0e_reportonly_20261109/PREREG.md section 5). Standard library only; run on the box
by box/ro_lib.sh ro_cleanup after the cleanup, and on the PC on the fetched copy (it reads only, and writes only
REPORT_ONLY.md and report.json in the results directory it is given):

  python3 -I box/ro_summary.py --results DIR [--out-dir DIR2]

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
STAGE_KEYS = {"stage", "started_utc", "schema", "cuda_sha256", "main_bounds", "items_planned", "items_done", "items_failed",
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
        if s.get("schema") != "m0e_ro_decode_v1":
            p.append(f"stage record schema {s.get('schema')!r}")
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


# ------------------------------------------------------------------------------------------ JUnit (v15 companion.py's parser)
def junit(p: Path) -> dict:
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
    if not out["outcome"].startswith("ran:"):
        return out
    if not (out["container"] and NAME_RE["dec"].fullmatch(out["container"])):
        F.append(f"decode step ran without a valid container name record ({out['container']!r})")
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
    out["items_valid"] = good
    out["complete"] = (out["outcome"].startswith("ran:") and out["probe_rc"] == 0 and not sp and isinstance(s, dict)
                       and s.get("status") == "DONE" and good == len(plan()))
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
    for run, label, want in (("cpu_companion", "CPU", CPU_EXPECTED), ("gpu_companion", "GPU", GPU_EXPECTED)):
        r = {"skipped": read(d / f"{run}.skipped"), "rc": rc_of(d, run), "seconds": read(d / f"{run}.seconds"),
             "cap_s": read(d / f"{run}.cap"), "log": (d / f"{run}.log").exists(), "junit": junit(d / f"{run}.xml")}
        out["runs"][run] = r
        if r["skipped"]:
            F.append(f"companion {label} test not run: {r['skipped']}")
            complete = False
            continue
        if r["rc"] is None or r["rc"] == "malformed":
            F.append(f"companion {label} test: no exit code recorded")
            complete = False
            continue
        if r["rc"] in (124, 137):
            F.append(f"companion {label} test TIMED OUT (exit {r['rc']}, cap {r['cap_s']} s, {r['seconds']} s)")
            complete = False
        elif r["rc"] == 143:
            F.append(f"companion {label} test interrupted by a signal")
            complete = False
        elif r["rc"] != 0:
            F.append(f"companion {label} test FAILED: pytest exit {r['rc']}")
        j = r["junit"]
        if not j.get("present"):
            F.append(f"companion {label} test: no JUnit file ({run}.xml missing)")
            complete = False
        elif j.get("error"):
            F.append(f"companion {label} test: JUnit file unreadable ({j['error']})")
            complete = False
        else:
            if j["failed"] or j["errors"]:
                F.append(f"companion {label} test: {j['failed']} failed, {j['errors']} errors: {j['non_passing']}")
            if label == "GPU" and (j["cases"] != want or j["skipped"]):
                F.append(f"companion GPU test: {j['cases']} cases, {j['skipped']} skipped (GPU_RUN.md expects {want}, none skipped on SM90)")
            if label == "CPU" and j["passed"] != want:
                F.append(f"companion CPU test: {j['passed']} passed of {j['cases']} (GPU_RUN.md expects {want} passed)")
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
    out = {"verified": read(res / "cleanup_verified.txt") == "1" and receipt_ok and finals_ok,
           "receipt": rec, "containers_final": read(res / "containers_final.txt"), "scratch": read(res / "scratch_removed.txt"),
           "tree": read(res / "tree_removed.txt"), "late_signal": read(res / "late_signal.txt"), "containers_made": made}
    if not out["verified"]:
        F.append(f"cleanup NOT verified (cleanup_verified.txt {read(res / 'cleanup_verified.txt')!r}; receipt ok {receipt_ok}; "
                 f"containers made {made}, asked again {final})")
    if env.get("tree") and out["tree"] != "removed":
        F.append(f"the tree {env.get('tree')} was not confirmed removed: {out['tree']!r}")
    if out["late_signal"] == "1":
        F.append("a signal arrived during the cleanup (recorded, the cleanup went on)")
    return out


def fmt(v, nd=3):
    return "-" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


def summarize(res: Path) -> dict:
    F: list = []
    setup = setup_part(res, F)
    dec = decode_part(res, F)
    comp = companion_part(res, F)
    clean = cleanup_part(res, F)
    status = "COMPLETE" if dec["complete"] and comp["complete"] and clean["verified"] and setup["tree_rc"] == "0" else "INCOMPLETE"
    return {"report_only": True, "verdict": None, "status": status, "findings": F, "setup": setup, "decode": dec,
            "companion": comp, "cleanup": clean, "main_bounds": list(MAIN_BOUNDS)}


def report_md(rep: dict) -> str:
    L = [f"# M0e REPORT-ONLY job: {rep['status']}, {len(rep['findings'])} finding(s) (no stage verdict)", "",
         "For Yannic and the reviewers as written (serving/m0e_reportonly_20261109/PREREG.md section 5).", "", "## Findings", ""]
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
        j = r.get("junit", {})
        L.append(f"- {run}: exit {r.get('rc')}, {r.get('seconds')} s of a {r.get('cap_s')} s cap, JUnit "
                 + ("MISSING" if not j.get("present") else (f"unreadable ({j['error']})" if j.get("error") else
                    f"{j['cases']} cases, {j['passed']} passed, {j['failed']} failed, {j['errors']} errors, {j['skipped']} skipped"))
                 + (f" (not run: {r['skipped']})" if r.get("skipped") else ""))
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
    a = ap.parse_args()
    res = Path(a.results)
    out = Path(a.out_dir) if a.out_dir else res
    try:
        rep = summarize(res)
        md = report_md(rep)
    except Exception as exc:  # noqa: BLE001  (a summary is always written; an internal error is INCOMPLETE)
        rep = {"report_only": True, "verdict": None, "status": "INCOMPLETE", "findings": [f"SUMMARY ERROR {type(exc).__name__}: {exc}"[:400]],
               "traceback": traceback.format_exc()[-3000:]}
        md = f"# M0e REPORT-ONLY job: INCOMPLETE (summary error)\n\n- {rep['findings'][0]}\n"
    (out / "report.json").write_text(json.dumps(rep, indent=1, default=str) + "\n")
    (out / "REPORT_ONLY.md").write_text(md)
    print(md.splitlines()[0])
    for x in rep["findings"]:
        print(f"REPORT-ONLY FINDING: {x}")
    return 0 if rep["status"] == "COMPLETE" else 3


if __name__ == "__main__":
    sys.exit(main())
