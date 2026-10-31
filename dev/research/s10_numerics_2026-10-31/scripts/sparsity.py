#!/usr/bin/env python3
"""Every distinct output variant of every side vs the case's modal output (over all 41 calls): is the difference a
sparse rounding pattern (a few bf16 flips in f / hidden, the rest at the fp32 rmsnorm-echo level) or a dense change (what a
lost / doubled partial sum, a stale row or a torn read would give)?  Per token row: |ds|/|s|, share of |ds|^2 in the top 64
columns, median |ds/s| of the other columns, hidden bf16 elements that differ. Prints the worst row per variant and a
summary per case. CPU only, reads h200/results/s10_skew/cases/pt."""
import collections
from pathlib import Path
import torch
PT = Path("h200/results/s10_skew/cases/pt")
SIDES = ["s10on", "s10off", "s10def", "s9on", "s9off", "s8d", "s8doff"]
CASES = ["S8", "S9", "U9", "S16", "U16", "S16F"]

def calls(r):
    return [("e%d" % i, c) for i, c in enumerate(r["eager"])] + [("g%d" % i, c) for i, c in enumerate(r["graph"])]

def key(c):
    return c["hidden"].contiguous().view(torch.int16).numpy().tobytes() + c["stream"].contiguous().view(torch.int32).numpy().tobytes()

worst_all = []
for case in CASES:
    R = {s: torch.load(PT / f"{s}__{case}.pt") for s in SIDES}
    allc = [(s, n, c) for s in SIDES for n, c in calls(R[s])]
    # O1 on/off give different (both valid) results at T <= 8: modal per O1 state
    groups = collections.defaultdict(list)
    for s, n, c in allc:
        groups[c["o1"]].append((s, n, c))
    for o1, members in groups.items():
        cnt = collections.Counter(key(c) for _, _, c in members)
        modal_key, nmodal = cnt.most_common(1)[0]
        M = next(c for _, _, c in members if key(c) == modal_key)
        seen = {}
        for s, n, c in members:
            k = key(c)
            if k == modal_key:
                continue
            seen.setdefault(k, []).append(f"{s}.{n}")
        print(f"=== {case} (O1 {'on' if o1 else 'off'}): {len(members)} calls, modal {nmodal}, {len(seen)} other variants")
        for k, who in seen.items():
            c = next(cc for _, _, cc in members if key(cc) == k)
            rows = []
            for t in range(M["stream"].shape[0]):
                ds = (c["stream"][t] - M["stream"][t]).double(); s = M["stream"][t].double()
                if ds.abs().max() == 0 and torch.equal(c["hidden"][t], M["hidden"][t]):
                    continue
                e = ds.pow(2); o = e.argsort(descending=True)
                top = float(e[o[:64]].sum() / e.sum()) if e.sum() > 0 else 1.0
                rest = (ds[o[64:]] / s[o[64:]]).abs().median().item()
                nh = int((c["hidden"][t] != M["hidden"][t]).sum())
                rr = not torch.equal(c["rwts"][t], M["rwts"][t])
                rows.append((float(ds.norm() / s.norm()), top, rest, nh, rr, t))
            if not rows:
                continue
            w = max(rows)
            worst_all.append((w[0], case, who[0], w))
            print(f"  {len(who):2d} call(s) e.g. {who[:3]}: {len(rows)} rows differ; worst row t{w[5]}: |ds|/|s| {w[0]:.2e}, top-64 share "
                  f"{w[1]:.3f}, rest median |ds/s| {w[2]:.1e}, hidden elems {w[3]}, router row changed {w[4]}; "
                  f"min top-64 share over rows {min(r[1] for r in rows):.3f}, max rest median {max(r[2] for r in rows):.1e}")
print("\nLARGEST variant gaps overall:")
for g in sorted(worst_all, reverse=True)[:8]:
    print(f"  {g[1]:5s} {g[2]:10s} |ds|/|s| {g[0]:.2e}  top-64 {g[3][1]:.3f}  rest {g[3][2]:.1e}  hidden {g[3][3]}  router-row-changed {g[3][4]}")
