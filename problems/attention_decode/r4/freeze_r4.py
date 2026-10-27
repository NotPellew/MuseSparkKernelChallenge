"""Freeze a round-4 table from one or more TUNE_SL / LAB wv check logs.

usage: python r4/freeze_r4.py <out.py> <log> [<log> ...] [--min-gain 0.02] [--sl-maxb "1:1 << 30,8:40"] [--dry]
  SL rows ("slide|full B.. L.. | old <cfg> <t> | t:cfg(xN) ..."): the first (fastest) entry, if it is SL and beats the
  old choice by more than --min-gain (fraction). With several logs, a shape takes the config with the best mean rank.
  WV rows ("LAB wv [sf]B.. L8 | t:cfg(err=..) ..."): the fastest WV config whose self-check error is < 0.01, if it
  beats both the run's incumbent and the shape's SL winner (if any) by more than --min-gain.
"""
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from freeze_r3 import to_choice  # noqa: E402


def parse_sl(txt):
    rows = {}
    for m in re.finditer(r"^(slide|full) B(\d+)\s+L(\d+) \| old (\S+) ([0-9.na]+) \| (.*)$", txt, re.M):
        key = (m.group(1) == "slide", int(m.group(2)), int(m.group(3)), 16, 2, 1)
        old_t = float(m.group(5)) if m.group(5) != "nan" else float("nan")
        entries = [(float(t), c) for t, c, _ in re.findall(r"([0-9.]+):(\S+?)\(x(\d+)\)", m.group(6))]
        rows[key] = (old_t, entries)
    return rows


def parse_wv(txt):
    """LAB wv rows: {key: (base time, [(time, cfg, err)])}; re-timed entries (cfg*) are averaged in."""
    rows = {}
    for m in re.finditer(r"^LAB wv ([sf]?)B(\d+) L8 \| (.*)$", txt, re.M):
        key = (m.group(1) == "s", int(m.group(2)), 8, 16, 2, 1)
        ents = re.findall(r"([0-9.]+):(\S+?)(?:\(err=([0-9.e+-]+)/[0-9.e+-]+\))?(?=\s|$)", m.group(3))
        times, errs = {}, {}
        for t, c, e in ents:
            c0 = c.rstrip("*")
            times.setdefault(c0, []).append(float(t))
            if e:
                errs[c0] = float(e)
        base = [sum(v) / len(v) for c, v in times.items() if not c.startswith("wv/")]
        wv = [(sum(v) / len(v), c, errs[c]) for c, v in times.items() if c.startswith("wv/") and c in errs]
        rows[key] = (base[0] if base else float("nan"), wv)
    return rows


def main():
    args = sys.argv[1:]
    dry = "--dry" in args
    min_gain = float(args[args.index("--min-gain") + 1]) if "--min-gain" in args else 0.02
    maxb = args[args.index("--sl-maxb") + 1] if "--sl-maxb" in args else "1:1 << 30,8:40"
    pos = [a for i, a in enumerate(args) if not a.startswith("--") and (i == 0 or args[i - 1] not in ("--min-gain", "--sl-maxb"))]
    out, logs = pos[0], pos[1:]
    sl_rows, wv_rows = {}, {}
    for lg in logs:
        txt = open(lg).read()
        for k, v in parse_sl(txt).items():
            sl_rows.setdefault(k, []).append(v)
        for k, v in parse_wv(txt).items():
            wv_rows.setdefault(k, []).append(v)
    table, best_t = {}, {}
    for k, runs in sorted(sl_rows.items()):
        # per config: times relative to the run's old choice, averaged over runs that measured it
        rel = {}
        for old_t, ents in runs:
            for t, c in ents:
                rel.setdefault(c, []).append(t / old_t if old_t == old_t else t)
        ranked = sorted(((sum(v) / len(v), c) for c, v in rel.items() if to_choice(c) is not None), key=lambda x: x[0])
        if ranked and ranked[0][0] < 1 - min_gain:
            table[k] = to_choice(ranked[0][1])
            best_t[k] = ranked[0][0]
        print(f"{k}: best SL {ranked[0] if ranked else None} -> {table.get(k, 'old')}")
    for k, runs in sorted(wv_rows.items()):
        rel = {}
        for base_t, ents in runs:
            for t, c, e in ents:
                if e < 0.01 and base_t == base_t:
                    rel.setdefault(c, []).append(t / base_t)
        ranked = sorted(((sum(v) / len(v), c) for c, v in rel.items()), key=lambda x: x[0])
        # sliding rows: the lab's incumbent is the tuned SL choice itself; full rows: the old (r2a) choice
        sl_ref = 1.0 if k[0] else best_t.get(k, 1.0)
        if ranked and ranked[0][0] < 1 - min_gain and ranked[0][0] < sl_ref * (1 - min_gain):
            table[k] = to_choice(ranked[0][1])
        print(f"{k}: best WV {ranked[0] if ranked else None} (SL rel {best_t.get(k)}) -> {table.get(k, 'old')}")
    lit = repr(table)
    print("table", lit)
    cmd = [sys.executable, os.path.join(HERE, "build.py"), out, "--table", lit, "--sl-maxb", maxb]
    if any(v[0] == "wv" for v in table.values()):
        cmd.append("--wv")
    print(" ".join(cmd[1:3]), "...")
    if not dry:
        subprocess.check_call(cmd)


if __name__ == "__main__":
    main()
