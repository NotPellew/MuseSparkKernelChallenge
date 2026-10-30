#!/usr/bin/env python3
"""Pick the top-N kernels (by in-graph duration) of some shapes from nsys_report's kernels_<tag>.csv and print an ncu
`--kernel-name regex:` expression (function-name base; the spin marker is always included so ncu results can be cut
into shapes).   python3 pick_top.py --kernels kernels_n.csv --shapes 0,3,4,7 --top 6 [--count]
--count prints the launch count to give ncu (picked kernels per shape + 1 marker, per shape, plus slack)."""
import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ftlib  # noqa: E402


def func_name(n: str) -> str:
    n = re.sub(r"\(.*$", "", n.strip())
    n = re.sub(r"<.*$", "", n)
    n = re.sub(r"^void\s+", "", n)
    return n.split("::")[-1].strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernels", required=True)
    ap.add_argument("--shapes", required=True)
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--count", action="store_true")
    a = ap.parse_args()
    want = {int(x) for x in a.shapes.split(",")}
    rows = [r for r in ftlib.read_rows(Path(a.kernels)) if int(r["shape_idx"]) in want and not r["kernel"].startswith("[CUDA")]
    names, per_shape = [], {}
    for idx in sorted(want):
        ks = sorted((r for r in rows if int(r["shape_idx"]) == idx), key=lambda r: -float(r["dur_us"] or 0))[:a.top]
        per_shape[idx] = len(ks)
        for r in ks:
            f = func_name(r["kernel"])
            if f and f not in names:
                names.append(f)
    if a.count:
        # every launch of a picked name in a shape's replay counts (a name can repeat inside one graph): over-estimate
        n = 0
        for idx in sorted(want):
            allk = [r for r in ftlib.read_rows(Path(a.kernels)) if int(r["shape_idx"]) == idx and func_name(r["kernel"]) in names]
            n += len(allk) + 1
        print(n + 4)
    else:
        print("regex:(" + "|".join(re.escape(x) for x in names + ["spin_kernel"]) + ")")


if __name__ == "__main__":
    main()
