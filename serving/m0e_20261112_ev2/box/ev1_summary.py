#!/usr/bin/env python3
"""ev1 summary (stdlib only; on the box last, and on the PC): both parts' verdicts, recomputed here from the records by the
packet's own judges (box/ev1_companion.py, box/ev1_mem_score.py), and the job's findings, in SUMMARY.md / summary.json.

  python3 -I ev1_summary.py --results DIR [--out NEW_DIR]

REPORT ONLY: nothing gates on it, and it asserts no memory compliance (ev2, Sol's ev1 QA B2 / B3: Part 2's COMPLETE means
its records are complete and consistent; its torch peaks are true peaks of torch-managed memory, its NVML values sampled
maxima, and what it does not cover is listed as INCOMPLETE / UNKNOWN). Exit: 0 both parts complete (Part 1 PASS or FAIL,
Part 2's records COMPLETE; whatever they found), 3 a part INCOMPLETE, 2 usage. The launcher exits 6 instead when its
cleanup was not verified.
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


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
    mem = judge_module("ev1_mem_score").score(res)
    fetch = {}
    try:
        fetch = json.loads((res / "fetch/fetch_state.json").read_text())
    except (OSError, ValueError):
        pass
    complete = comp["verdict"] != "INCOMPLETE" and mem["status"] == "COMPLETE"
    rep = {"job": "m0e_20261112_ev2", "report_only": True, "part1_companion": comp["verdict"], "part2_memory": mem["status"],
           "part2_over": mem["over"], "part2_peak_coverage": mem["peak_coverage"],
           "part2_not_covered": mem["not_covered"], "complete": complete, "exit": 0 if complete else 3,
           "runs": {k: v["headline"] for k, v in comp["runs"].items()}, "memory_headline": mem["headline"],
           "findings": comp["findings"] + mem.get("findings", []) + ([f"fetch status {fetch.get('status')!r}"] if fetch.get("status") != "complete" else []),
           "fetch": {k: fetch.get(k) for k in ("status", "items_done", "items_total", "bytes_used", "mb_per_s", "elapsed_s")}}
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(rep, indent=1) + "\n")
    md = ["# ev1 summary (report only; box/ev1_summary.py)", "", f"Results: `{res}`", "",
          f"- **Part 1, companion: {comp['verdict']}**"] + [f"  - {h}" for h in rep["runs"].values()] + \
         [f"- **Part 2, memory: {mem['headline']}**"] + [f"  - NOT COVERED: {x}" for x in mem["not_covered"]] + \
         ["", "Findings:"] + ([f"- {f}" for f in rep["findings"]] or ["- none"])
    (out / "SUMMARY.md").write_text("\n".join(md) + "\n")
    print(f"EV1 SUMMARY part1={comp['verdict']} part2={mem['status']} over={mem['over']} complete={complete}")
    for h in rep["runs"].values():
        print("  " + h)
    print("  " + mem["headline"])
    for x in mem["not_covered"]:
        print("  NOT COVERED: " + x)
    for f in rep["findings"]:
        print("FINDING " + f)
    return rep["exit"]


if __name__ == "__main__":
    sys.exit(main())
