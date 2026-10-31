#!/usr/bin/env python3
"""Per-call analysis of h200/results/s10_skew/cases/pt (CPU only). For each case: every side's calls vs s9on eager[0]
(and vs each side's own eager[0]); which tokens / columns differ; router row variants per token across ALL sides."""
import sys, collections
from pathlib import Path
import torch

PT = Path(sys.argv[1] if len(sys.argv) > 1 else "h200/results/s10_skew/cases/pt")
SIDES = ["s10on", "s10off", "s10def", "s9on", "s9off", "s8d", "s8doff"]
CASES = ["S8", "S9", "U9", "S16", "U16", "S16F"]

def frel(x, y):
    return max(((x[k].float() - y[k].float()).abs().max() / (y[k].float().abs().max() + 1e-30)).item() for k in ("hidden", "stream"))

def rowkey(c, t):
    return (c["rids"][t].numpy().tobytes(), c["rwts"][t].contiguous().view(torch.int32).numpy().tobytes())

for case in CASES:
    R = {s: torch.load(PT / f"{s}__{case}.pt") for s in SIDES if (PT / f"{s}__{case}.pt").exists()}
    ref = R["s9on"]["eager"][0]
    T = ref["hidden"].shape[0]
    print(f"===== {case}: T {T}")
    # per-call distance to s9on eager0, and which tokens differ in hidden / stream
    out_variants = collections.OrderedDict()
    for s, r in R.items():
        calls = [("e%d" % i, c) for i, c in enumerate(r["eager"])] + [("g%d" % i, c) for i, c in enumerate(r["graph"])]
        parts = []
        for nm, c in calls:
            d = frel(c, ref)
            dh = (c["hidden"].float() - ref["hidden"].float()).abs().amax(-1)
            ds = (c["stream"].float() - ref["stream"].float()).abs().amax(-1)
            toks = [t for t in range(T) if dh[t] > 0 or ds[t] > 0]
            # output variant id (hash of hidden+stream bytes)
            key = (c["hidden"].contiguous().view(torch.int16).numpy().tobytes(), c["stream"].contiguous().view(torch.int32).numpy().tobytes())
            vid = out_variants.setdefault(key, len(out_variants))
            parts.append(f"{nm}:v{vid}" + (f"({d:.1e} tok{toks})" if d > 0 else ""))
        print(f"  {s:7s} " + " ".join(parts))
    # router-row variants per token over every call of every side
    print("  router-row variants per token (side:calls listed by variant index):")
    for t in range(T):
        var = collections.OrderedDict()
        hits = collections.defaultdict(list)
        for s, r in R.items():
            calls = [("e%d" % i, c) for i, c in enumerate(r["eager"])] + [("g%d" % i, c) for i, c in enumerate(r["graph"])]
            for nm, c in calls:
                k = rowkey(c, t)
                vid = var.setdefault(k, len(var))
                hits[vid].append(f"{s}.{nm}")
        if len(var) > 1:
            print(f"    tok {t}: {len(var)} variants: " + " | ".join(f"v{v}: {len(h)} calls [{', '.join(h[:40])}]" for v, h in hits.items()))
    # identical-token symmetry inside one call: for S cases all tokens are identical inputs
    c = R["s9on"]["eager"][0]
    h = c["hidden"].float(); st = c["stream"].float()
    sym = [(t, (h[t]-h[0]).abs().max().item(), (st[t]-st[0]).abs().max().item()) for t in range(T)]
    print("  s9on.e0 token-vs-token0 max abs diff (hidden, stream):", [(t, f"{a:.2e}", f"{b:.2e}") for t, a, b in sym])
