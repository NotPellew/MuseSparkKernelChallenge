#!/usr/bin/env python3
"""Shape selection for the phase pass's ncu step (KernelLab zw must-fix 3; T3 2026-10-31).

ncu SourceCounters + PC sampling runs only at:
  (1) 3 base shapes: the smallest, the median (lower) and the largest scored shape by the TASK floor
      (`ftdrv.py --mode list`; ties -> lower index), and
  (2) a greedy cover of the kernel mix seen in the clean node trace (kernels_n.csv, every shape): each kernel that appears
      at any shape is profiled at >= 1 shape. MIX=family (default): a kernel = its demangled name before the template /
      argument list ('void ' stripped), so template configs of one family count once. MIX=inst: the full name (every
      instantiation; the literal reading, profiles most bf16 shapes). Greedy step: the shape covering the most uncovered
      kernels; ties -> larger weight x span (shapes_n.csv, else weight x floor), then lower index.
      Non-kernel nodes ('[CUDA memset]', '[CUDA memcpy ...]') and spin markers are ignored.
The numeric tables (times pass: all shapes) are untouched. Without kernels_n.csv only the 3 base shapes run (logged).

  phase_shapes.py --list shapes_list.txt [--kernels kernels_n.csv] [--shapes-csv shapes_n.csv] [--mix family|inst]

stdout: one line, the comma list of shape indices (sorted). stderr: the reasoning (phase.sh keeps it in shapes_sel.txt).
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

LIST_RE = re.compile(r"^\s*(\d+)\s+w(\d+)\s+floor\s+([0-9.]+)\s+us\s+(.*)$")


def read_list(path: Path) -> list[dict]:
    out = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        m = LIST_RE.match(line)
        if not m:
            raise SystemExit(f"phase_shapes: cannot parse shape list line {line!r}")
        out.append({"idx": int(m.group(1)), "weight": float(m.group(2)), "floor": float(m.group(3)), "label": m.group(4).strip()})
    if not out:
        raise SystemExit("phase_shapes: empty shape list")
    return out


def family(name: str) -> str:
    n = name.strip()
    if n.startswith("void "):
        n = n[5:]
    cut = [i for i in (n.find("<"), n.find("(")) if i > 0]
    return n[:min(cut)] if cut else n


def is_kernel(name: str) -> bool:
    n = name.strip()
    return bool(n) and not n.startswith("[") and "spin_kernel" not in n


def base_shapes(shapes: list[dict]) -> list[int]:
    s = sorted(shapes, key=lambda r: (r["floor"], r["idx"]))
    return sorted({s[0]["idx"], s[(len(s) - 1) // 2]["idx"], s[-1]["idx"]})


def select(shapes: list[dict], kernel_rows: list[dict] | None, span: dict[int, float], mix: str = "family"):
    """-> (sorted indices, log lines)"""
    log = []
    base = base_shapes(shapes)
    by_idx = {r["idx"]: r for r in shapes}
    log.append("base (smallest / median / largest TASK floor): " + ", ".join(
        f"{i} [{by_idx[i]['floor']:g} us] {by_idx[i]['label']}" for i in base))
    if kernel_rows is None:
        log.append("kernel-mix cover NOT applied: no kernels_n.csv (times pass missing) -> base shapes only")
        return base, log
    key = family if mix == "family" else (lambda n: n.strip())
    mixes: dict[int, set[str]] = defaultdict(set)
    for r in kernel_rows:
        if is_kernel(r["kernel"]):
            mixes[int(r["shape_idx"])].add(key(r["kernel"]))
    missing = [i for i in by_idx if i not in mixes]
    if missing:
        log.append(f"shapes without kernels in kernels_n.csv (not usable for the cover): {missing}")
    chosen = set(base)
    covered = set().union(*(mixes.get(i, set()) for i in chosen))
    every = set().union(*mixes.values()) if mixes else set()
    log.append(f"mix={mix}: {len(every)} distinct kernels over {len(mixes)} shapes; base covers {len(covered & every)}")

    def rel(i):
        return by_idx[i]["weight"] * span.get(i, by_idx[i]["floor"])
    while covered < every:
        cand = [i for i in mixes if i not in chosen]
        if not cand:
            break
        best = max(cand, key=lambda i: (len(mixes[i] - covered), rel(i), -i))
        new = sorted(mixes[best] - covered)
        if not new:
            break
        chosen.add(best)
        covered |= mixes[best]
        log.append(f"+ {best} {by_idx[best]['label']}: covers {len(new)} new: " + "; ".join(n[:70] for n in new))
    log.append(f"selected {len(chosen)} of {len(shapes)} shapes: {sorted(chosen)}")
    return sorted(chosen), log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", required=True)
    ap.add_argument("--kernels")
    ap.add_argument("--shapes-csv")
    ap.add_argument("--mix", default="family", choices=["family", "inst"])
    a = ap.parse_args()
    shapes = read_list(Path(a.list))
    rows = None
    if a.kernels and Path(a.kernels).is_file():
        with open(a.kernels, newline="") as f:
            rows = list(csv.DictReader(f))
    span = {}
    if a.shapes_csv and Path(a.shapes_csv).is_file():
        with open(a.shapes_csv, newline="") as f:
            for r in csv.DictReader(f):
                try:
                    span[int(r["shape_idx"])] = float(r["span_us"])
                except (KeyError, ValueError):
                    pass
    sel, log = select(shapes, rows, span, a.mix)
    for line in log:
        print(line, file=sys.stderr)
    print(",".join(str(i) for i in sel))


if __name__ == "__main__":
    main()
