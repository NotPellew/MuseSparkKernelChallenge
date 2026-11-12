#!/usr/bin/env python3
"""ev4 summary (stdlib only; on the box last, and on the PC): Part 1's verdict, recomputed here from the records by the
packet's own judge (box/ev1_companion.py), and the job's findings, in SUMMARY.md / summary.json.

  python3 -I ev1_summary.py --results DIR [--out NEW_DIR]

REPORT ONLY: nothing gates on it. ev4 has no memory part (Yannic, 2026-11-12 ~12:05 UTC: removed; the memory question is
out of scope for ev4 and paused until today's stage 4 result shows whether the judge reports or enforces GPU memory), so
the summary states no memory result of any kind. Exit: 0 Part 1 complete (PASS or FAIL, whatever it found), 3 INCOMPLETE,
2 usage. The launcher exits 6 instead when its cleanup was not verified.
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MEMORY = "out of scope for ev4: paused until today's stage 4 result shows whether the judge reports or enforces GPU memory"


def judge_module(name: str):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True, type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    res = a.results.resolve()
    if not res.is_dir():
        print("usage: --results must be a directory", file=sys.stderr)
        return 2
    out = res if a.out is None else a.out.resolve()
    if a.out is not None and (out == res or res in out.parents or (out.exists() and any(out.iterdir()))):
        print("usage: --out must be a new or empty directory outside the results", file=sys.stderr)
        return 2
    comp = judge_module("ev1_companion").judge(res)
    complete = comp["verdict"] != "INCOMPLETE"
    rep = {"job": "m0e_20261112_ev4", "report_only": True, "part1_companion": comp["verdict"], "memory": MEMORY,
           "complete": complete, "exit": 0 if complete else 3, "runs": {k: v["headline"] for k, v in comp["runs"].items()},
           "findings": comp["findings"]}
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(rep, indent=1) + "\n")
    md = ["# ev4 summary (report only; box/ev1_summary.py)", "", f"Results: `{res}`", "",
          f"- **Part 1, companion: {comp['verdict']}**"] + [f"  - {h}" for h in rep["runs"].values()] + \
         [f"- **Memory:** {MEMORY}", "", "Findings:"] + ([f"- {f}" for f in rep["findings"]] or ["- none"])
    (out / "SUMMARY.md").write_text("\n".join(md) + "\n")
    print(f"EV4 SUMMARY part1={comp['verdict']} complete={complete}")
    for h in rep["runs"].values():
        print("  " + h)
    print("  memory: " + MEMORY)
    for f in rep["findings"]:
        print("FINDING " + f)
    return rep["exit"]


if __name__ == "__main__":
    sys.exit(main())
