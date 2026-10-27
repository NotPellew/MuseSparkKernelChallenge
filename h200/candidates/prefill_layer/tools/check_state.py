#!/usr/bin/env python3
"""LOCAL ONLY (never on the rental): refresh ../check_state.json (h200/candidates/prefill_layer/) from the queued okc checks of the
prefill track, read-only (`okc status <job> --json`; never okc check / submit). experiments/prefill_layer.py reads
check_state.json to switch its Saturday entries: F1's check answered -> do not re-test it on the rental.

  PATH=$HOME/.okc/bin:$PATH python3 h200/candidates/prefill_layer/tools/check_state.py      # before the rsync to the rental

state per job: "pending" (queued / running / unknown), "pass" (passed, speedup), "fail" (first failing record),
"pass_fallback" (passed but < 1.05x or a FALLBACK [validate] line: the deq path did not run on the judge).
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent  # h200/candidates/prefill_layer
JOBS = {  # job id -> what it runs (as launched; see problems/prefill_layer/NOTES.md)
    "e15271ba5102415e": "cand_f1.py FROZEN, align fix, deq at T=3012/16384 (= pinned 10_f1.py)",
    "9268a22a08a945f4": "cand_r2e.py TUNE as launched 19:51 UTC: TMA deq GEMMs + Marlin bsm, WITHOUT the align fix",
    "6114f0dfc431442c": "cand_f0.py FROZEN, check-2 table, WITHOUT the align fix",
}


def one(job: str) -> dict:
    try:
        r = subprocess.run(["okc", "status", job, "--json"], capture_output=True, text=True, timeout=90)
        d = json.loads(r.stdout)
    except Exception as e:  # noqa: BLE001
        return {"state": "pending", "note": f"okc status failed: {type(e).__name__}: {str(e)[:120]}"}
    res = d.get("result") or {}
    if d.get("status") != "done" or not isinstance(res, dict) or "passed" not in res:
        return {"state": "pending", "okc_status": d.get("status")}
    out = {"state": "pass" if res.get("passed") else "fail", "speedup": res.get("speedup"),
           "speedup_ci": res.get("speedup_ci"), "per_shape": {}}
    for rec in res.get("records") or []:
        if rec.get("event") == "benchmark" and rec.get("status") == "pass" and rec.get("speedup"):
            c = rec.get("case") or {}
            out["per_shape"][str(rec.get("index"))] = {"q_len": c.get("q_len"), "batch": c.get("batch"),
                                                       "ctx": c.get("ctx"), "layer": c.get("layer"),
                                                       "speedup": round(rec["speedup"], 4)}
        if rec.get("status") == "fail" and "first_fail" not in out:
            out["first_fail"] = {"event": rec.get("event"), "index": rec.get("index"), "case": rec.get("case"),
                                 "error": (rec.get("error") or rec.get("message") or "")[:300]}
    tail = res.get("log_tail") or ""
    out["validate_lines"] = [ln for ln in tail.splitlines() if ln.startswith("[validate]")][:8]
    # Fix stage 2026-10-24: a pass that ran the Marlin FALLBACK (prepare's replay validation rejected the deq path)
    # is not evidence for the deq path: the rental must still gate it (prefill_layer.py treats it like "pending").
    sp = res.get("speedup") or 0.0
    if out["state"] == "pass" and (any("FALLBACK" in ln for ln in out["validate_lines"]) or sp < 1.05):
        out["state"] = "pass_fallback"
        out["note"] = f"passed at {sp:.4f}x" + (" with a FALLBACK validate line" if any(
            "FALLBACK" in ln for ln in out["validate_lines"]) else " (< 1.05x: deq path probably not used)")
    return out


def main() -> int:
    state = {"refreshed_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), "jobs": {}}
    for job, what in JOBS.items():
        s = one(job)
        s["what"] = what
        state["jobs"][job] = s
        print(f"{job}: {s['state']}  {s.get('speedup') or ''}  {what}")
    (HERE / "check_state.json").write_text(json.dumps(state, indent=1) + "\n")
    print(f"wrote {HERE / 'check_state.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
