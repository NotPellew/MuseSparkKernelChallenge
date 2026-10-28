#!/usr/bin/env python3
"""Summarise a torch-profiler chrome trace (optionally .gz) into per-kernel GPU time shares.

    python3 trace_summary.py --trace c16-xxxx-TP-0.trace.json.gz [--top 10] [--out summary.json]

Events with cat in {kernel, gpu_memcpy, gpu_memset} are aggregated by name: total us, calls, share of
the traced GPU time, and the grid/block seen. `--json` prints the whole table as JSON on stdout (the
caller writes it next to the trace). This is the reader for E13: which kernel dominates the step at a
given decode batch, on the CPU-side profiler SGLang itself exposes (/start_profile), so no nsys and no
server patch are needed.
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path


def load(path: Path) -> dict:
    if path.suffix == ".gz":
        with gzip.open(path, "rt", errors="replace") as fh:
            return json.load(fh)
    return json.loads(path.read_text(errors="replace"))


def summarise(doc: dict, top: int) -> dict:
    agg: dict[str, dict] = {}
    cats: dict[str, float] = {}
    events = doc.get("traceEvents") or (doc.get("trace") or {}).get("events") or []
    for e in events:
        if e.get("ph") != "X":
            continue
        cat = e.get("cat")
        if cat not in ("kernel", "gpu_memcpy", "gpu_memset"):
            continue
        dur = float(e.get("dur") or 0.0)
        name = e.get("name") or "?"
        cats[cat] = cats.get(cat, 0.0) + dur
        row = agg.setdefault(name, {"name": name, "cat": cat, "calls": 0, "us": 0.0, "grid": None, "block": None})
        row["calls"] += 1
        row["us"] += dur
        a = e.get("args") or {}
        if row["grid"] is None and isinstance(a.get("grid"), list):
            row["grid"] = a["grid"]
            row["block"] = a.get("block")
    total = sum(r["us"] for r in agg.values())
    rows = sorted(agg.values(), key=lambda r: -r["us"])
    for r in rows:
        r["us"] = round(r["us"], 3)
        r["share_pct"] = round(100 * r["us"] / total, 2) if total else None
    return {"total_gpu_us": round(total, 2), "n_kernels": sum(r["calls"] for r in rows),
            "n_distinct": len(rows), "by_cat_us": {k: round(v, 2) for k, v in cats.items()},
            "kernels": rows[:top], "kernels_all": rows}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trace", required=True)
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--out", default=None, help="write the full table (all kernels) here as JSON")
    ap.add_argument("--json", action="store_true", help="print JSON instead of a table")
    a = ap.parse_args(argv)
    path = Path(a.trace)
    if path.is_dir():
        print(f"{path} is a directory", file=sys.stderr)
        return 2
    doc = load(path)
    s = summarise(doc, a.top)
    if a.out:
        Path(a.out).write_text(json.dumps(s, indent=1))
    if a.json:
        print(json.dumps({k: v for k, v in s.items() if k != "kernels_all"}, indent=1))
        return 0
    print(f"{path.name}: {s['n_kernels']} kernel launches, {s['n_distinct']} distinct, "
          f"{s['total_gpu_us']:.1f} us GPU  {s['by_cat_us']}")
    print(f"{'us':>10} {'share':>6} {'calls':>6}  kernel")
    for r in s["kernels"]:
        print(f"{r['us']:>10.2f} {r['share_pct']:>5.1f}% {r['calls']:>6}  {r['name'][:100]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
