#!/usr/bin/env python3
"""Per-expert token counts (32 experts) for rr_test: reference.generate_input routings (normal + skewed) at several bs, + synthetic hot experts."""
import os, random, sys
import torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import reference
out = []
for bs in (32, 33, 64, 100, 128, 192, 256, 257, 300, 384):
    for sd in range(8):
        for dist in ("normal", "skewed"):
            ids = reference.generate_input(bs, "ep8", seed=sd * 31 + bs, dist=dist, device="cpu")["topk_ids"]
            c = torch.bincount(ids[(ids >= 0) & (ids < 32)].long(), minlength=32).tolist()
            out.append(c)
r = random.Random(1)
for _ in range(60):  # synthetic: a few hot experts
    c = [0] * 32
    for e in r.sample(range(32), r.randint(1, 30)):
        c[e] = r.choice([1, 3, 8, 9, 20, 40, 63, 64, 65, 66, 100, 127, 128, 129, 190, 256, 300, 384])
    out.append(c)
for c in out:
    print(" ".join(map(str, c)))
