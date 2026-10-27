"""Freeze a tuned candidate: parse the [table] line of a check log and write <out> with TUNE=False and the table
as a literal (no import-time sweep).

usage: python freeze.py <cand.py> <check.log> <out.py> [--override 'fB1L8=c1/c640/st3/g16' ...]
"""
from __future__ import annotations

import re
import sys


def parse_choice(txt):
    parts = txt.split("/")
    if parts[0] == "c1":
        cfg = (int(parts[1][1:]), int(parts[2][2:]), int(parts[3][1:]))
        if len(parts) > 4:
            cfg += (int(parts[4][1:]),)
        return ("c1", cfg)
    if parts[0] == "hyb":
        ns = int(parts[1][2:])
        p = parts[2][1:]
        return ("hyb", (ns, None if p == "None" else p == "True"))
    # k1: h{hpc}/b{bn}/{c|s}{ns}/w{nw}/st{st}[/pv8][/nf][/pl][/g{gs}]
    hpc = int(parts[0][1:])
    bn = int(parts[1][1:])
    cm = 1 if parts[2][0] == "c" else 0
    ns = int(parts[2][1:])
    nw = int(parts[3][1:])
    st = int(parts[4][2:])
    rest = parts[5:]
    pv8 = int("pv8" in rest)
    nf = int("nf" in rest)
    pl = int("pl" in rest)
    gs = next((int(r[1:]) for r in rest if r.startswith("g")), 0)
    return ("k1", (hpc, bn, ns, cm, nw, st, pv8, nf, pl, gs))


def parse_table(line):
    table = {}
    for item in line.split("[table]", 1)[1].strip().split("; "):
        if not item:
            continue
        key, val = item.split(":", 1)
        m = re.fullmatch(r"([sf])B(\d+)L(\d+)", key)
        sliding, batch, length = m.group(1) == "s", int(m.group(2)), int(m.group(3))
        table[(sliding, batch, length, 16, 2, 1)] = parse_choice(val)
    return table


def main():
    cand, log, out = sys.argv[1:4]
    overrides = [a for a in sys.argv[4:] if a != "--override"]
    line = next(ln for ln in open(log) if ln.startswith("[table]"))
    table = parse_table(line)
    for ov in overrides:
        k, v = ov.split("=", 1)
        table.update(parse_table(f"[table] {k}:{v}"))
    src = open(cand).read()
    src = re.sub(r"^TUNE = True$", "TUNE = False", src, count=1, flags=re.M)
    lit = "_TABLE: dict = {\n" + "".join(f"    {k!r}: {v!r},\n" for k, v in sorted(table.items())) + "}\n"
    assert "_TABLE: dict = {}\n" in src
    src = src.replace("_TABLE: dict = {}\n", lit, 1)
    open(out, "w").write(src)
    print(f"wrote {out} with {len(table)} entries:")
    for k, v in sorted(table.items()):
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
