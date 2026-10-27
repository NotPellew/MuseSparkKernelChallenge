"""Freeze a round-2 tuned candidate (cand_r2*.py): parse the [table] and [rr] lines of a check log and write
<out> with TUNE=False, the table and the RoPE-mode table as literals (no import-time sweep, no lab code).

usage: python freeze2.py <cand.py> <check.log> <out.py> [--override 'fB1L8=h128/ns0/pNone' ...] [--rr 'sB1L1=2' ...]
       [--rr-all 1]  (applied in order; --rr-all sets every table key)
"""
from __future__ import annotations

import re
import sys

import freeze as F


def parse_choice(txt):
    parts = txt.split("/")
    if parts[0] == "h128":
        ns = int(parts[1][2:])
        p = parts[2][1:]
        return ("h128", (ns, None if p == "None" else p == "True"))
    if parts[0] == "c1":
        cfg = (int(parts[1][1:]), int(parts[2][2:]), int(parts[3][1:]))
        if len(parts) > 4:
            cfg += (int(parts[4][1:]),)
        return ("c1", cfg)
    return F.parse_choice(txt)


def parse_kv(line, tag, fn):
    out = {}
    body = line.split(tag, 1)[1].strip()
    for item in body.split("; "):
        if not item:
            continue
        key, val = item.split(":", 1)
        m = re.fullmatch(r"([sf])B(\d+)L(\d+)", key)
        out[(m.group(1) == "s", int(m.group(2)), int(m.group(3)), 16, 2, 1)] = fn(val)
    return out


def main():
    cand, log, out = sys.argv[1:4]
    args = sys.argv[4:]
    lines = open(log).read().splitlines()
    table = parse_kv(next(ln for ln in lines if ln.startswith("[table]")), "[table]", parse_choice)
    rr_line = next((ln for ln in lines if ln.startswith("[rr]")), "[rr] ")
    rr = parse_kv(rr_line, "[rr]", int)
    rr_default = None
    i = 0
    while i < len(args):
        if args[i] == "--override":
            k, v = args[i + 1].split("=", 1)
            table.update(parse_kv(f"[table] {k}:{v}", "[table]", parse_choice))
        elif args[i] == "--rr":
            k, v = args[i + 1].split("=", 1)
            rr.update(parse_kv(f"[rr] {k}:{v}", "[rr]", int))
        elif args[i] == "--rr-all":
            rr = {k: int(args[i + 1]) for k in table}
            rr_default = int(args[i + 1])
        i += 2
    src = open(cand).read()
    cut = src.find("# ---------------------------------------------------------------------------------- H200 LAB")
    if cut >= 0:
        src = src[:cut].rstrip() + "\n"
    src, n = re.subn(r"^TUNE = True$", "TUNE = False", src, count=1, flags=re.M)
    hv_old = """        c = ("hyb", (0, None))
    if c is None and _C1_TRUST["ok"]"""
    hv_new = """        # Full layers at batch >= 8 use the hdim-128 view (check b1c44eac8f354d78: 165 vs 203 us at B16, 300 vs
        # 387 at B32, FA3's own split count within 0.5% of the best); batch 1 and sliding layers keep the 64-dim
        # call (h128 lost there: 40.6 vs 35.0 us at full B1, 30.6 vs 24.3 at sliding B1).
        c = ("h128", (0, None)) if (not cfg["window"] and cfg["batch"] >= 8 and _h128_ok(cfg)) else ("hyb", (0, None))
    if c is None and _C1_TRUST["ok"]"""
    assert src.count(hv_old) == 1
    src = src.replace(hv_old, hv_new, 1)
    assert n == 1
    lit = "_TABLE: dict = {\n" + "".join(f"    {k!r}: {v!r},\n" for k, v in sorted(table.items())) + "}\n"
    assert "_TABLE: dict = {}\n" in src
    src = src.replace("_TABLE: dict = {}\n", lit, 1)
    old_rr = "_RR_TABLE: dict = {}  # RoPE mode per tuned shape (default 2)\n"
    if old_rr not in src:
        assert not rr or set(rr.values()) == {2}, "candidate has no RoPE modes"
        old_rr = None
    else:
        src = src.replace(old_rr, "_RR_TABLE: dict = {  # RoPE mode per tuned shape (default 2)\n" +
                          "".join(f"    {k!r}: {v!r},\n" for k, v in sorted(rr.items())) + "}\n", 1)
    if rr_default is not None:
        assert src.count("\nRR_DEFAULT = 2  ") == 1
        src = src.replace("\nRR_DEFAULT = 2  ", f"\nRR_DEFAULT = {rr_default}  ", 1)
    open(out, "w").write(src)
    print(f"wrote {out}: {len(table)} table entries, {len(rr)} rr entries")
    for k, v in sorted(table.items()):
        print(f"  {k}: {v}  rr={rr.get(k, 2)}")


if __name__ == "__main__":
    main()
