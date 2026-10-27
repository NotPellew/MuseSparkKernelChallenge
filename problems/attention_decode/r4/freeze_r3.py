"""Freeze an r3 sliding table from a TUNE_SL check log.

usage: python r3/freeze_r3.py <check log> <out.py> [--v1] [--min-gain 0.0]
  Reads the `[sl-table] {...}` line if present, else the per-shape `slide B.. L.. | old <cfg> <t> | t:cfg(xN) ...`
  lines (first entry = the winner). A shape moves to SL only if its winner is SL and beats the old choice by more
  than --min-gain (fraction); other shapes keep cand_r2a_frozen's choice. Writes a frozen file (TUNE_SL False).
  --v1: patch the checked v1 file (cand_r3a.py) instead of building from r3/sl.cu (v2).
"""
import ast
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def parse(log):
    txt = open(log).read()
    table = {}
    for m in re.finditer(r"^(slide|full) B(\d+)\s+L(\d+) \| old (\S+) ([0-9.na]+) \| (.*)$", txt, re.M):
        sliding = m.group(1) == "slide"
        b, l, old_t, rest = int(m.group(2)), int(m.group(3)), m.group(5), m.group(6)
        entries = re.findall(r"([0-9.]+):(\S+?)\(x(\d+)\)", rest)
        if not entries:
            continue
        t_best, c_best, _ = entries[0]
        table[(sliding, b, l, 16, 2, 1)] = (float(t_best), c_best, float(old_t) if old_t != "nan" else float("nan"))
    return table


def to_choice(s):
    mw = re.match(r"wv/s(\d+)(/d)?(/f)?(/nf)?(/t)?(/b)?$", s)
    if mw and not mw.group(4):  # /nf is a diagnostic, never frozen
        return ("wv", (int(mw.group(1)), (1 if mw.group(2) else 0) + (2 if mw.group(3) else 0) + (8 if mw.group(5) else 0)
                       + (16 if mw.group(6) else 0)))
    m = re.match(r"sl/n(\d+)(?:/pad(\d+)k)?(?:/w(\d+)|/m(3))?(?:/c(\d+))?(/p)?$", s)
    if not m:
        return None
    ns, pad, nw = int(m.group(1)), int(m.group(2) or 0) * 1024, int(m.group(3) or m.group(4) or 8)
    ncl = int(m.group(5) or 1)
    if m.group(6):
        return ("sl", (ns, pad, nw, ncl, 1))
    if ncl > 1:
        return ("sl", (ns, pad, nw, ncl))
    return ("sl", (ns, pad) if nw == 8 else (ns, pad, nw))


def main():
    log, out = sys.argv[1], sys.argv[2]
    v1 = "--v1" in sys.argv
    min_gain = float(sys.argv[sys.argv.index("--min-gain") + 1]) if "--min-gain" in sys.argv else 0.0
    rows = parse(log)
    frozen = {}
    for k, (t, c, told) in sorted(rows.items()):
        ch = to_choice(c)
        keep_old = ch is None or (told == told and t > told * (1 - min_gain))
        print(f"{k}: best {c} {t:.2f} vs old {told:.2f} -> {'old' if keep_old else c}")
        if not keep_old:
            frozen[k] = ch
    lit = repr(frozen)
    if v1:
        src = open(os.path.join(HERE, "..", "cand_r3a.py")).read()
        line = "_TABLE_OLD = dict(_TABLE)  # r2a_frozen's choices (fallback if SL can't run)\n"
        assert src.count("TUNE_SL = True") == 1 and src.count(line) == 1
        src = src.replace("TUNE_SL = True", "TUNE_SL = False")
        src = src.replace(line, line + f"_TABLE.update({lit})  # r3 frozen sliding entries\n")
        open(out, "w").write(src)
        print("wrote", out)
    else:
        extra = []
        if "--sl-maxb" in sys.argv:
            extra = ["--sl-maxb", sys.argv[sys.argv.index("--sl-maxb") + 1]]
        subprocess.check_call([sys.executable, os.path.join(HERE, "build.py"), out, "--table", lit] + extra)
    print("table", lit)


if __name__ == "__main__":
    main()
