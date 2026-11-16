#!/usr/bin/env python3
"""V2F: copy the route counts per local expert of the v28 H200 timing run (U, R and S sets, every item and token count)
into tests/sset_counts_v28.json, the fixture of hot_cpu.py's and decode_gemm_gpu.py's S-set checks. Light (reads JSON).

  python3 -I serving/m0e_v2f_20261115/tools/extract_sset_counts.py \
      h200/results/m0e_20261116T090449Z/raw_results/50_v2e/time_b*/run/stage_time.json \
      --out serving/m0e_v2f_20261115/tests/sset_counts_v28.json

Each stage_time.json cell "<item>|<set>|<T>" holds "counts": the routes of that call per local expert (32 ints, in
expert order). The script checks that every run (time_b1..b3) has the same counts, and that S's sorted counts are the
same on every item (S is the harness's synthetic board-like skew; each item puts it on its own expert order), and writes
every set per item. The source files' md5s are recorded.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    runs = [(Path(f), json.loads(Path(f).read_text())) for f in sorted(a.files)]
    cells = runs[0][1]["cells"]
    for p, d in runs[1:]:
        if {k: v["counts"] for k, v in d["cells"].items()} != {k: v["counts"] for k, v in cells.items()}:
            print(f"counts differ between {runs[0][0]} and {p}", file=sys.stderr)
            return 1
    keys = [k.split("|") for k in cells]
    items = sorted({i for i, _, _ in keys})
    shapes = sorted({int(t) for _, _, t in keys})
    out = {
        "source": "v28 H200 timing run m0e_20261116T090449Z, 50_v2e/time_b*/run/stage_time.json, cells[*].counts",
        "files": {str(p): hashlib.md5(p.read_bytes()).hexdigest() for p, _ in runs},
        "started_utc": [d["started_utc"] for _, d in runs],
        "items": items,
        "shapes": shapes,
        "S": {},
        "U": {},
        "R": {},
    }
    for t in shapes:
        s = {i: cells[f"{i}|S|{t}"]["counts"] for i in items}
        if any(sorted(v) != sorted(s[items[0]]) for v in s.values()):
            print(f"S's sorted counts differ between items at T={t}", file=sys.stderr)
            return 1
        for kind in ("S", "U", "R"):
            out[kind][str(t)] = {i: cells[f"{i}|{kind}|{t}"]["counts"] for i in items}
    for kind in ("S", "U", "R"):
        for t in shapes:
            for c in out[kind][str(t)].values():
                if len(c) != 32 or sum(c) > 8 * t or min(c) < 0:
                    print(f"{kind} T={t}: not 32 counts within 8 T routes", file=sys.stderr)
                    return 1
    text = json.dumps(out, indent=None, separators=(",", ":"))
    Path(a.out).write_text(text.replace(',"', ',\n"') + "\n")
    print(f"wrote {a.out}: {len(items)} items, T {shapes}, md5 {hashlib.md5(Path(a.out).read_bytes()).hexdigest()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
