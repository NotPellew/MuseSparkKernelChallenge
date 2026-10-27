#!/usr/bin/env python3
"""Self-test of the replica's statistics against the judge: for every okc profile JSON in the repo, feed the
judge's own raw repetitions (runs_ns, baseline_runs_ns, replay_overhead) through replica_core.shape_stats +
aggregate and compare paired_ratio / median_ns per shape and the overall speedup + 95% CI with what okc reported.
CPU only (no torch needed).  usage: python h200/selftest_stats.py [json ...]
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import replica_core as rc  # noqa: E402


def check(path: str) -> tuple[bool, str]:
    d = json.loads(Path(path).read_text())
    bs = d.get("benchmarks") or []
    if not bs or not d.get("summary", {}).get("speedup"):
        return True, "skip (no benchmarks)"
    shapes, worst_shape = [], 0.0
    for b in bs:
        ov = b["replay_overhead"]["overhead_ns"]
        st = rc.shape_stats(b["runs_ns"], b["baseline_runs_ns"], ov, paired=True)
        worst_shape = max(worst_shape, abs(st["paired_ratio"] / b["paired_ratio"] - 1),
                          abs(st["median_ns"] / b["median_ns"] - 1))
        st["case"] = b["case"]
        shapes.append(st)
    agg = rc.aggregate(shapes, boot=1000)
    s = d["summary"]
    dsp = abs(agg["speedup"] / s["speedup"] - 1)
    ci, jci = agg["speedup_ci"], s["speedup_ci"]
    rel = lambda c, p: [round(x / p, 4) for x in c]  # noqa: E731
    ok = worst_shape < 1e-6 and dsp < 1e-6
    return ok, (f"speedup judge {s['speedup']:.5f} replica {agg['speedup']:.5f} | worst shape rel diff {worst_shape:.1e}"
                f" | CI judge {rel(jci, s['speedup'])} replica {rel(ci, agg['speedup'])}")


def main():
    files = sys.argv[1:] or sorted(glob.glob(str(rc.REPO / "**/profiles/*.json"), recursive=True))
    bad = 0
    for f in files:
        if "/.venv" in f:
            continue
        ok, msg = check(f)
        bad += not ok
        print(f"{'OK ' if ok else 'BAD'} {Path(f).name[:52]:<52} {msg}")
    print("ALL MATCH" if not bad else f"{bad} MISMATCHES")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
