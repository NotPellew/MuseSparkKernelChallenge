#!/usr/bin/env python3
"""Score judge_replica --vs repeats against the same-run unchanged median.

Usage:
  summarize.py aa results/aa_r1.json results/aa_r2.json
  summarize.py router results/r128_r1.json results/r128_r2.json [--aa aa_r1.json aa_r2.json]
  summarize.py unpooler results/un32_r1.json results/un32_r2.json [--aa aa_r1.json aa_r2.json]

Ratio is candidate net median / incumbent net median (ours_net_ns / baseline_ns),
the same definition as the 0571 0.965 figures. It is not 1/speedup. speedup in
the JSON is the paired AB/BA ratio and is printed beside the median ratio.

A shape is unchanged when its profiled kernel names match the baseline. The
lean of a repeat is the median ratio of those shapes. Router targets count only
when both repeats are at or below that lean (and at or below the A/A median,
when those jsons are passed). Unpooler targets count only when both repeats are
at least 3% under that baseline. The A/A arm never counts a shape.

The A/A median is the min across repeats of that same-kernel lean. It is not
the median of every shape. Job 0592's all-shape figure 0.8956 mixed v18 with
the r12 fallback after rc 912 and is not a lean.
"""
import json
import sys
from pathlib import Path

TARGETS = {
    "router": lambda layer, m: layer == "router" and m in (128, 256),
    "unpooler": lambda layer, m: layer == "unpooler" and m == 32,
    "aa": lambda layer, m: False,
}


def median(xs):
    ys = sorted(x for x in xs if x is not None)
    n = len(ys)
    if not n:
        return None
    if n % 2:
        return ys[n // 2]
    return 0.5 * (ys[n // 2 - 1] + ys[n // 2])


def names(row, key):
    out = []
    for item in row.get(key) or []:
        if isinstance(item, (list, tuple)) and item:
            out.append(str(item[0]))
        elif isinstance(item, str):
            out.append(item)
    return out


def load(path):
    data = json.loads(Path(path).read_text())
    rows = {}
    for row in data.get("shapes_detail") or []:
        lab = row.get("label")
        if lab:
            rows[lab] = row
    return data, rows


def ratio(row):
    ours = row.get("ours_net_ns")
    base = row.get("baseline_ns")
    if not ours or not base:
        return None
    return ours / base


def aa_median(paths):
    """Min across repeats of the median ratio of same-kernel shapes."""
    vals = []
    for path in paths:
        _data, rows = load(path)
        same = []
        for row in rows.values():
            if names(row, "kernels") and names(row, "kernels") == names(row, "baseline_kernels"):
                rel = ratio(row)
                if rel is not None:
                    same.append(rel)
        vals.append(median(same))
    known = [v for v in vals if v is not None]
    if not known:
        return None
    return min(known)


def main(argv) -> int:
    if len(argv) < 4:
        print(__doc__.strip())
        return 2
    kind = argv[1]
    if kind not in TARGETS:
        print(f"unknown kind {kind}")
        return 2
    paths = []
    aa_paths = []
    i = 2
    while i < len(argv):
        if argv[i] == "--aa":
            aa_paths.extend(argv[i + 1:])
            break
        paths.append(argv[i])
        i += 1
    if len(paths) != 2:
        print("need exactly two repeat jsons")
        return 2
    aa_lean = aa_median(aa_paths) if aa_paths else None
    repeats = []
    for path in paths:
        if not Path(path).exists():
            print(f"no json {path}")
            return 1
        data, rows = load(path)
        print(f"\n== {path} status {data.get('status')} shapes {len(rows)}")
        unchanged = []
        parsed = []
        for lab, row in rows.items():
            case = row.get("case") or {}
            rel = ratio(row)
            same = names(row, "kernels") == names(row, "baseline_kernels")
            if names(row, "kernels") and same and rel is not None:
                unchanged.append(rel)
            parsed.append((lab, case.get("layer"), case.get("m"), rel, same, row.get("status"), row.get("speedup")))
        lean = median(unchanged)
        print(f"unchanged {len(unchanged)} median_ratio {None if lean is None else round(lean, 4)}")
        if aa_lean is not None:
            print(f"A/A median_ratio {aa_lean:.4f}")
        repeats.append((lean, parsed))
        for lab, layer, m, rel, same, status, speedup in parsed:
            mark = "same" if same else "DIFF"
            rel_s = "na" if rel is None else f"{rel:.4f}"
            sp_s = "na" if speedup is None else f"{speedup:.4f}"
            print(f"  {mark:4} ratio {rel_s:>8} paired {sp_s:>8} {status} {layer} m={m} {lab}")
    if kind == "aa":
        print("\nA/A counts nothing. The medians above are the harness lean.")
        return 0
    target = TARGETS[kind]
    counted = []
    print("\n-- targets --")
    # Pair by label from the first repeat.
    by_label = []
    first = {lab: item for item in repeats[0][1] for lab in (item[0],)}
    second = {lab: item for item in repeats[1][1] for lab in (item[0],)}
    for lab, item in first.items():
        _lab, layer, m, rel1, same1, status1, _sp = item
        other = second.get(lab)
        if other is None or not target(layer, m):
            continue
        rel2, same2, status2 = other[3], other[4], other[5]
        lean1, lean2 = repeats[0][0], repeats[1][0]
        bars = []
        for lean in (lean1, lean2):
            if lean is None:
                bars.append(None)
                continue
            base = lean if aa_lean is None else min(lean, aa_lean)
            bars.append(base if kind == "router" else 0.97 * base)
        ok = (
            rel1 is not None and rel2 is not None
            and bars[0] is not None and bars[1] is not None
            and status1 == "pass" and status2 == "pass"
            and not same1 and not same2
            and rel1 <= bars[0] and rel2 <= bars[1]
        )
        if ok:
            counted.append(lab)
        print(
            f"{'COUNT' if ok else 'no':5} {layer} m={m} "
            f"ratios {None if rel1 is None else round(rel1, 4)} / {None if rel2 is None else round(rel2, 4)} "
            f"bars {None if bars[0] is None else round(bars[0], 4)} / {None if bars[1] is None else round(bars[1], 4)} "
            f"kernels {'DIFF' if not (same1 and same2) else 'same'}"
        )
    rule = "<= same-run unchanged median" if kind == "router" else "<= 0.97 x same-run unchanged median"
    if aa_lean is not None:
        rule += " and the A/A median"
    print(f"counted {len(counted)} {kind} target(s) on both repeats, {rule}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
