#!/usr/bin/env python3
"""The job's two verdicts, kept apart (PREREG_m0e.md section 4). Standard library only.

  python3 -I verdicts.py --results DIR --stage3-exit CODE|none [--ext-exit CODE|none]   -> VERDICTS.md, verdicts.json; exit = the job's code

Stage 2b: 02b_tiny/score.json from stage2b_score.py ("STAGE 2 PASS" / "STAGE 2 FAIL"); a missing or unreadable record is
STAGE 2 FAIL. Stage 3: only if stage 2b passed and stage 3 ran, summary.json from m0e_score.py (its verdict and exit
code, which must agree); else NOT RUN with the reason in 30_stage3/not_run.
Exit: 20 = stage 2b not PASS (stage 3 not run); 21 = stage 2b PASS but stage 3 refused by its handoff checks or not run;
otherwise m0e_score.py's code (0 PASS smoke, 1 FAIL, 3 INCOMPLETE, 4 FETCH FAILED CLOSED, 7 INVALID; v13: no 5, Part A
is gone); a stage 3 record that contradicts its exit code is 7.
v26 (PREREG_m0e.md section 0.X): stage 3 also needs its extension (50_v2e/v2e_report.json from box/v2e_score.py, whose
verdict and exit code must agree, as summary.json's). When m0e_score.py says PASS, stage 3 is the extension's verdict:
PASS 0, FAIL 1, INCOMPLETE 3, INVALID 7; a missing extension result (the extension never started, or no --ext-exit) is
INCOMPLETE, never a pass. Any other m0e_score.py verdict stands. The extension's SPEED verdict (GO / BETWEEN / STOP /
INVALID / INCOMPLETE) is reported beside the two, and never changes the exit code.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

S3_CODES = {"PASS": 0, "FAIL": 1, "INCOMPLETE": 3, "FETCH FAILED CLOSED": 4, "INVALID": 7}   # v13: no NOT SEPARABLE


def read_json(p: Path):
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return None


EXT_CODES = {"PASS": 0, "FAIL": 1, "INCOMPLETE": 3, "INVALID": 7}


def extension(results: Path, ext_exit: str) -> tuple:
    """(verdict, why, speed) of the v26 extension, fail closed."""
    r = read_json(results / "50_v2e" / "v2e_report.json") or {}
    e = r.get("extension") if isinstance(r.get("extension"), dict) else {}
    sp = r.get("speed") if isinstance(r.get("speed"), dict) else {}
    speed = sp.get("status") if sp.get("status") in ("GO", "BETWEEN", "STOP", "INVALID", "INCOMPLETE") else "NOT RUN"
    try:
        rc = int(ext_exit)
    except ValueError:
        return "INCOMPLETE", "the stage 3 extension gave no result (50_v2e/not_run, or no score)", speed
    v = e.get("status")
    if v in EXT_CODES and EXT_CODES[v] == rc and r.get("exit") == rc:
        return v, "", speed
    return "INVALID", f"extension record {v!r} / exit {r.get('exit')!r} contradicts the scorer's exit {ext_exit}", speed


def decide(results: Path, s3_exit: str, ext_exit: str = "none") -> dict:
    s2 = read_json(results / "02b_tiny" / "score.json") or {}
    v2b = s2.get("verdict") if s2.get("verdict") in ("STAGE 2 PASS", "STAGE 2 FAIL") else "STAGE 2 FAIL"
    findings2 = s2.get("findings") or ([] if s2 else [["record", "no stage 2b score record"]])
    not_run = results / "30_stage3" / "not_run"
    ran = (results / "01_warm").exists() or (results / "summary.json").exists()
    if v2b != "STAGE 2 PASS":
        if ran:
            v3, code, why = "INVALID (stage 3 ran although stage 2b did not pass)", 7, ""
        else:
            v3, code, why = "NOT RUN", 20, "stage 2b did not pass: no weights fetched, no Part B"
    elif s3_exit == "none" or not ran:
        why = not_run.read_text().strip() if not_run.exists() else "stage 3 did not start (no record)"
        v3, code = "NOT RUN", 21
    else:
        s = read_json(results / "summary.json") or {}
        v = s.get("verdict")
        try:
            rc = int(s3_exit)
        except ValueError:
            rc = -1
        if v in S3_CODES and S3_CODES[v] == rc and s.get("exit") == rc:
            v3, code, why = v, rc, ""
            if v == "PASS":   # v26: the extension decides
                ev, ewhy, _ = extension(results, ext_exit)
                if ev != "PASS":
                    v3, code, why = ev, EXT_CODES[ev], f"Part B PASS; the extension: {ev}" + (f" ({ewhy})" if ewhy else "")
        else:
            v3, code, why = "INVALID", 7, f"stage 3 record {v!r} / exit {s.get('exit')!r} contradicts the scorer's exit {s3_exit}"
    agr = s2.get("agreement_status") or "no record"
    note = s2.get("agreement_note") or "Stage 2b is not agreement evidence (STAGES.md)."
    speed = extension(results, ext_exit)[2]
    return {"stage2b": v2b, "stage2b_output_match": agr, "stage2b_note": note, "stage2b_findings": findings2,
            "stage3": v3, "stage3_note": why, "speed": speed, "job_exit": code}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--stage3-exit", required=True)
    ap.add_argument("--ext-exit", default="none")
    a = ap.parse_args()
    results = Path(a.results)
    r = decide(results, a.stage3_exit, a.ext_exit)
    (results / "verdicts.json").write_text(json.dumps(r, indent=1) + "\n")
    lines = ["# M0e job (the one-build patch, PREREG_m0e.md): two verdicts", "",
             f"STAGE 2B (tiny model): {r['stage2b']} (condition 2, output match: {r['stage2b_output_match']}). {r['stage2b_note']}",
             f"STAGE 3 (real weights): {r['stage3']}" + (f" - {r['stage3_note']}" if r["stage3_note"] else ""),
             f"SPEED (the extension, section 4.3; no exit code): {r['speed']}", "",
             f"job exit {r['job_exit']}", ""]
    lines += [f"- 2b {k}: {why}" for k, why in r["stage2b_findings"]]
    (results / "VERDICTS.md").write_text("\n".join(lines) + "\n")
    print(f"STAGE 2B {r['stage2b']} (output match: {r['stage2b_output_match']}; not agreement evidence)")
    print(f"STAGE 3 {r['stage3']}")
    print(f"SPEED {r['speed']}")
    return r["job_exit"]


if __name__ == "__main__":
    sys.exit(main())
