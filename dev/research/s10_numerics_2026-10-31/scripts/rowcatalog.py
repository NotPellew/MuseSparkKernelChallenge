#!/usr/bin/env python3
"""Closed-set test: catalogue the distinct per-token output rows (hidden bf16 + stream fp32 bits) and router rows (ids + weight
bits) of the IDENTICAL tokens, pooled over cases that share the seed and token data, all 7 sides, every call. If stack10's
rows are drawn from the same small set as stack9 / stack8d's (with similar frequencies), V1z did not change the computation,
and the variants are discrete rounding outcomes of one computation. CPU only."""
import collections
from pathlib import Path
import torch
PT = Path("h200/results/s10_skew/cases/pt")
SIDES = ["s10on", "s10off", "s10def", "s9on", "s9off", "s8d", "s8doff"]
GROUPS = [  # (label, [(case, identical tokens)], O1 filter)  O1 matters only at T <= 8
    ("S9+U9 (seed 5318, sliding, MID)", [("S9", range(9)), ("U9", range(8))], None),
    ("S16+U16 (seed 5301, sliding, MID)", [("S16", range(16)), ("U16", range(15))], None),
    ("S16F (full, MID)", [("S16F", range(16))], None),
    ("S8 O1 on (TINY2)", [("S8", range(8))], True),
    ("S8 O1 off (TINY2)", [("S8", range(8))], False),
]

def calls(r):
    return [("e%d" % i, c) for i, c in enumerate(r["eager"])] + [("g%d" % i, c) for i, c in enumerate(r["graph"])]

for label, members, o1 in GROUPS:
    outs, rts = collections.OrderedDict(), collections.OrderedDict()
    for case, toks in members:
        for s in SIDES:
            r = torch.load(PT / f"{s}__{case}.pt")
            for n, c in calls(r):
                if o1 is not None and c["o1"] != o1:
                    continue
                for t in toks:
                    ko = c["hidden"][t].contiguous().view(torch.int16).numpy().tobytes() + c["stream"][t].contiguous().view(torch.int32).numpy().tobytes()
                    kr = c["rids"][t].numpy().tobytes() + c["rwts"][t].contiguous().view(torch.int32).numpy().tobytes()
                    new = s.startswith("s10")
                    outs.setdefault(ko, [0, 0])[0 if new else 1] += 1
                    rts.setdefault(kr, [0, 0])[0 if new else 1] += 1
    tot_new = sum(v[0] for v in outs.values()); tot_old = sum(v[1] for v in outs.values())
    print(f"== {label}: {tot_new} stack10 token-rows, {tot_old} old token-rows")
    print(f"   output rows: {len(outs)} distinct; " + "; ".join(f"R{i} new {v[0]} old {v[1]}" for i, v in enumerate(outs.values()) if i < 12)
          + (" ..." if len(outs) > 12 else ""))
    only_new = sum(v[0] for v in outs.values() if v[1] == 0); only_old = sum(v[1] for v in outs.values() if v[0] == 0)
    print(f"   output token-rows whose value the other group never produced: stack10 {only_new}/{tot_new}, old {only_old}/{tot_old}")
    print(f"   router rows: {len(rts)} distinct; " + "; ".join(f"r{i} new {v[0]} old {v[1]}" for i, v in enumerate(rts.values())))
