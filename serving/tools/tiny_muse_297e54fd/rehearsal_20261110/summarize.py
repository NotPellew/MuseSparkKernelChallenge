#!/usr/bin/env python3
"""Tabulate the local rehearsal: tokens per turn per arm and load, and identical turns between arms.

    python3 -I summarize.py ARMS_DIR REF_TAG TAG [TAG ...]

Tokens come from client.py's own lines ("req i turn j: tokens N ..."), ids from --save-ids. Identical turns use
STAGES.md stage 2b's rule: count turns whose id lists are equal, with every turn present in both files.
"""

import json
import os
import re
import sys

TURN = re.compile(r"^  req (\d+) turn (\d+): tokens\s+(\d+)\s")
SUM = re.compile(r"^(\d+) of (\d+) turns ok, (\d+) bad")


def client(d, c):
    p = os.path.join(d, f"client_c{c}.log")
    if not os.path.exists(p):
        return None
    toks, summ = [], None
    for ln in open(p):
        m = TURN.match(ln)
        if m:
            toks.append(int(m.group(3)))
        m = SUM.match(ln)
        if m:
            summ = tuple(int(x) for x in m.groups())
    rc = open(os.path.join(d, f"client_c{c}.rc")).read().strip() if os.path.exists(os.path.join(d, f"client_c{c}.rc")) else "?"
    return toks, summ, rc


def ids(d, c):
    p = os.path.join(d, f"ids_c{c}.json")
    return json.load(open(p)) if os.path.exists(p) else None


def same(a, b):
    k = sorted(set(a) | set(b))
    miss = sum(a.get(x) is None or b.get(x) is None for x in k)
    s = sum(a.get(x) == b.get(x) for x in k) - sum(a.get(x) is None and b.get(x) is None for x in k)
    return s, len(k), miss


def main(argv):
    root, ref, tags = argv[1], argv[2], argv[3:]
    print("| run | concurrency | turns ok / planned, bad | tokens per turn | client exit | identical turns vs " + ref + " |")
    print("|---|---|---|---|---|---|")
    for t in [ref] + [x for x in tags if x != ref]:
        for c in (1, 4):
            r = client(os.path.join(root, t), c)
            if r is None:
                print(f"| {t} | {c} | not run | | | |")
                continue
            toks, summ, rc = r
            cmp = ""
            if t != ref:
                a, b = ids(os.path.join(root, ref), c), ids(os.path.join(root, t), c)
                if a is not None and b is not None:
                    s, n, miss = same(a, b)
                    cmp = f"{s} of {n}" + (f", {miss} without ids" if miss else "")
            ts = sorted(set(toks))
            print(f"| {t} | {c} | {summ[0]} / {summ[1]}, {summ[2]} bad | {ts if len(ts) > 1 else ts[0] if ts else '-'}"
                  f" (n={len(toks)}) | {rc} | {cmp} |")


if __name__ == "__main__":
    main(sys.argv)
