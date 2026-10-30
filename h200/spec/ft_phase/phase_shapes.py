#!/usr/bin/env python3
"""Shape selection for the phase pass's ncu step (KernelLab zw must-fix 3 + zzc F1; T3 2026-10-31).

ncu SourceCounters + PC sampling runs only at:
  (1) 3 base shapes: the smallest, the median (lower) and the largest scored shape by the TASK floor
      (`ftdrv.py --mode list`; ties -> lower index), plus
  (2) a cover of the kernels seen in the clean node trace (kernels_n.csv, every shape):
      MIX=time (default, KernelLab zzc F1): key = the full kernel instantiation, key weight = sum over its rows of
          shape weight x excl_us. Greedy from the base: add the shape that adds the most UNCOVERED key weight, until
          >= COVER (default 0.90) of the total is covered or MAXSHAPES shapes (default 14, base included) are picked.
          Then a family fill: every kernel family with ZERO coverage gets one shape (may exceed MAXSHAPES; logged).
      MIX=family: every kernel FAMILY (name before the template / argument list, 'void ' stripped) at >= 1 shape.
      MIX=inst:   every instantiation at >= 1 shape (the widest).
      family / inst greedy step: the shape covering the most uncovered keys. Ties everywhere -> larger weight x span
      (shapes_n.csv, else weight x floor), then lower index.
      Non-kernel nodes ('[CUDA memset]', '[CUDA memcpy ...]') and spin markers are ignored.
The numeric tables (times pass: all shapes) are untouched. Without kernels_n.csv only the 3 base shapes run (logged).

  phase_shapes.py --list shapes_list.txt [--kernels kernels_n.csv] [--shapes-csv shapes_n.csv]
                  [--mix time|family|inst] [--cover 0.90] [--max-shapes 14]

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


def _f(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return 0.0


def select(shapes: list[dict], kernel_rows: list[dict] | None, span: dict[int, float], mix: str = "time",
           cover: float = 0.90, max_shapes: int = 14):
    """-> (sorted indices, log lines)"""
    log = []
    base = base_shapes(shapes)
    by_idx = {r["idx"]: r for r in shapes}
    log.append("base (smallest / median / largest TASK floor): " + ", ".join(
        f"{i} [{by_idx[i]['floor']:g} us] {by_idx[i]['label']}" for i in base))
    if kernel_rows is None:
        log.append("kernel cover NOT applied: no kernels_n.csv (times pass missing) -> base shapes only")
        return base, log

    def rel(i):
        return by_idx[i]["weight"] * span.get(i, by_idx[i]["floor"])

    inst: dict[int, set[str]] = defaultdict(set)
    kw: dict[str, float] = defaultdict(float)
    for r in kernel_rows:
        if not is_kernel(r["kernel"]):
            continue
        i, k = int(r["shape_idx"]), r["kernel"].strip()
        if i not in by_idx:
            continue
        inst[i].add(k)
        kw[k] += by_idx[i]["weight"] * _f(r.get("excl_us"))
    missing = [i for i in by_idx if i not in inst]
    if missing:
        log.append(f"shapes without kernels in kernels_n.csv (not usable for the cover): {missing}")
    chosen = set(base)
    total = sum(kw.values())
    if mix == "time" and total <= 0:
        log.append("mix=time: no excl_us time in kernels_n.csv -> falling back to mix=family")
        mix = "family"

    if mix == "time":
        covered = set().union(*(inst.get(i, set()) for i in chosen))

        def share(keys):
            return sum(kw[k] for k in keys) / total
        log.append(f"mix=time: {len(kw)} instantiations over {len(inst)} shapes; weighted total {total:.1f} (weight x excl_us); "
                   f"base covers {100 * share(covered):.1f} %; target {100 * cover:.0f} %, cap {max_shapes} shapes")
        while share(covered) < cover and len(chosen) < max_shapes:
            cand = [i for i in inst if i not in chosen]
            if not cand:
                break
            best = max(cand, key=lambda i: (sum(kw[k] for k in inst[i] - covered), rel(i), -i))
            gain = inst[best] - covered
            if sum(kw[k] for k in gain) <= 0:
                break
            chosen.add(best)
            covered |= inst[best]
            log.append(f"+ {best} {by_idx[best]['label']}: +{100 * share(gain):.1f} % -> {100 * share(covered):.1f} % ("
                       + "; ".join(k[:60] for k in sorted(gain)) + ")")
        fams_all = {family(k) for k in kw}
        fams_missing = fams_all - {family(k) for k in covered}
        while fams_missing:
            cand = [i for i in inst if i not in chosen and {family(k) for k in inst[i]} & fams_missing]
            if not cand:
                break
            best = max(cand, key=lambda i: (len({family(k) for k in inst[i]} & fams_missing),
                                            sum(kw[k] for k in inst[i] - covered), rel(i), -i))
            got = {family(k) for k in inst[best]} & fams_missing
            chosen.add(best)
            covered |= inst[best]
            fams_missing -= got
            log.append(f"+ {best} {by_idx[best]['label']}: family fill ({'; '.join(sorted(got))}) -> {100 * share(covered):.1f} %")
        log.append(f"COVERED {100 * share(covered):.1f} % of weight x excl_us with {len(chosen)} of {len(shapes)} shapes")
    else:
        key = family if mix == "family" else (lambda n: n.strip())
        mixes = {i: {key(k) for k in ks} for i, ks in inst.items()}
        covered = set().union(*(mixes.get(i, set()) for i in chosen))
        every = set().union(*mixes.values()) if mixes else set()
        log.append(f"mix={mix}: {len(every)} distinct kernels over {len(mixes)} shapes; base covers {len(covered & every)}")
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
        if total > 0:
            cov_inst = set().union(*(inst.get(i, set()) for i in chosen))
            log.append(f"COVERED {100 * sum(kw[k] for k in cov_inst) / total:.1f} % of weight x excl_us with {len(chosen)} of {len(shapes)} shapes")
    log.append(f"selected {len(chosen)} of {len(shapes)} shapes: {sorted(chosen)}")
    return sorted(chosen), log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", required=True)
    ap.add_argument("--kernels")
    ap.add_argument("--shapes-csv")
    ap.add_argument("--mix", default="time", choices=["time", "family", "inst"])
    ap.add_argument("--cover", type=float, default=0.90)
    ap.add_argument("--max-shapes", type=int, default=14)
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
    sel, log = select(shapes, rows, span, a.mix, a.cover, a.max_shapes)
    for line in log:
        print(line, file=sys.stderr)
    print(",".join(str(i) for i in sel))


if __name__ == "__main__":
    main()
