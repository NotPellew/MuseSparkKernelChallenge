#!/usr/bin/env python3
"""The job's two verdicts, kept apart (PREREG_m0e.md section 4). Standard library only.

  python3 -I verdicts.py --results DIR --stage3-exit CODE|none   -> VERDICTS.md, verdicts.json; exit = the job's code

Stage 2b: 02b_tiny/score.json from stage2b_score.py ("STAGE 2 PASS" / "STAGE 2 FAIL"); a missing or unreadable record is
STAGE 2 FAIL. Stage 3: only if stage 2b passed and stage 3 ran, summary.json from m0e_score.py (its verdict and exit
code, which must agree); else NOT RUN with the reason in 30_stage3/not_run.
Exit: 20 = stage 2b not PASS (stage 3 not run); 21 = stage 2b PASS but stage 3 refused by its handoff checks or not run;
otherwise m0e_score.py's code (0 PASS smoke, 1 FAIL, 3 INCOMPLETE, 4 FETCH FAILED CLOSED, 7 INVALID; v13: no 5, Part A
is gone); a stage 3 record that contradicts its exit code is 7.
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


def decide(results: Path, s3_exit: str) -> dict:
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
        else:
            v3, code, why = "INVALID", 7, f"stage 3 record {v!r} / exit {s.get('exit')!r} contradicts the scorer's exit {s3_exit}"
    agr = s2.get("agreement_status") or "no record"
    note = s2.get("agreement_note") or "Stage 2b is not agreement evidence (STAGES.md)."
    return {"stage2b": v2b, "stage2b_output_match": agr, "stage2b_note": note, "stage2b_findings": findings2,
            "stage3": v3, "stage3_note": why, "job_exit": code}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--stage3-exit", required=True)
    a = ap.parse_args()
    results = Path(a.results)
    r = decide(results, a.stage3_exit)
    (results / "verdicts.json").write_text(json.dumps(r, indent=1) + "\n")
    lines = ["# M0e job (the one-build patch, PREREG_m0e.md): two verdicts", "",
             f"STAGE 2B (tiny model): {r['stage2b']} (condition 2, output match: {r['stage2b_output_match']}). {r['stage2b_note']}",
             f"STAGE 3 (real weights): {r['stage3']}" + (f" - {r['stage3_note']}" if r["stage3_note"] else ""), "",
             f"job exit {r['job_exit']}", ""]
    lines += [f"- 2b {k}: {why}" for k, why in r["stage2b_findings"]]
    (results / "VERDICTS.md").write_text("\n".join(lines) + "\n")
    print(f"STAGE 2B {r['stage2b']} (output match: {r['stage2b_output_match']}; not agreement evidence)")
    print(f"STAGE 3 {r['stage3']}")
    return r["job_exit"]


if __name__ == "__main__":
    sys.exit(main())
