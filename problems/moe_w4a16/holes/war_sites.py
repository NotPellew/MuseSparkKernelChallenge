#!/usr/bin/env python3
"""List preflight's war sites (shared loads in flight at a SYNCS.ARRIVE, dev/tools/preflight.py inflight_at_arrive) per
kernel of a PREFLIGHT_DUMP_SASS file: the arrive and each pending load, with the nearest preceding source line hint.
  python3 problems/moe_w4a16/holes/war_sites.py <dump.sass> [kernel-substring]"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "dev", "tools"))
import preflight as pf  # noqa: E402

text = open(sys.argv[1]).read()
want = sys.argv[2] if len(sys.argv) > 2 else ""
for sym, instrs in pf.parse_sass(text).items() if isinstance(pf.parse_sass(text), dict) else pf.parse_sass(text):
    if want not in sym:
        continue
    targets = set()
    for ins in instrs:
        m = pf.BRA_RE.search(ins["text"])
        if m:
            targets.add(int(m.group(1), 16))
    pending, sites = [], []
    for ins in instrs:
        if ins["addr"] in targets:
            pending = []
        op = ins["op"]
        if op.startswith("MEMBAR"):
            pending = []
        elif pf.is_arrive(op):
            for d, li in pending:
                sites.append((ins, li))
        else:
            regs = {int(x) for x in pf._REG_RE.findall(ins["text"])}
            if pending and regs:
                pending = [(d, li) for d, li in pending if not (d & regs)]
            if pf.is_shared_load(op):
                d = pf._load_dests(ins["text"])
                if d:
                    pending.append((d, ins))
        if pf.is_term(op):
            pending = []
    print(f"{sym[:70]}  war {len(sites)}")
    for a, l in sites:
        print(f"   arrive @{a['addr']:#06x} {a['text'].strip()[:70]}\n      load @{l['addr']:#06x} {l['text'].strip()[:70]}")
