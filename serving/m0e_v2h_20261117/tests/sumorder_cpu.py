#!/usr/bin/env python3
"""V2G T4 (DECISION_fable.md 3.4, report only): how much the order of a BF16 cross-rank sum changes it. Stock's all-reduce
and v2g's reduce-scatter both sum 8 ranks' BF16 expert partials; NCCL picks the order (ring or tree), so the order
differs between them and between NCCL's own algorithms (C3).

Partials with stock-like sparsity: [T, 4096] per rank, T = 4096; each token routes to 8 of 256 experts (32 per rank),
so a rank's row is nonzero only if it holds one of the token's experts (about 5.3 of 8 ranks), N(0, 1) x its route count.
Orders, each accumulating in BF16 after every addition as a ring or tree step does: sequential 0..7, the ring order of
the reduce-scatter for the row's owner (starting at owner + 1), a pairwise tree. Reports the rate of elements that
differ between orders and the largest difference in BF16 ulps. Prints SUMORDER_CPU REPORT ... and exits 0.
"""
import argparse
import json
import sys
from pathlib import Path

import torch


def ordinal(t):
    b = t.contiguous().view(torch.int16).to(torch.int32)
    return torch.where(b < 0, -32768 - b, b)


def bf16_sum(parts):
    acc = parts[0].clone()
    for p in parts[1:]:
        acc = (acc.float() + p.float()).to(torch.bfloat16)
    return acc


def tree_sum(parts):
    while len(parts) > 1:
        parts = [(parts[i].float() + parts[i + 1].float()).to(torch.bfloat16) for i in range(0, len(parts), 2)]
    return parts[0]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(2)
    g = torch.Generator().manual_seed(4)
    t, h, w = 4096, 4096, 8
    ids = torch.rand((t, 256), generator=g).argsort(1)[:, :8]
    per_rank = torch.stack([((ids // 32) == r).sum(1) for r in range(w)])  # [w, t] routes per rank
    parts = [(torch.randn((t, h), generator=g) * per_rank[r].unsqueeze(1).float()).to(torch.bfloat16) for r in range(w)]
    seq = bf16_sum(parts)
    c = t // w
    ring = torch.empty_like(seq)
    for owner in range(w):
        order = [(owner + 1 + i) % w for i in range(w)]
        ring[owner * c:(owner + 1) * c] = bf16_sum([parts[q][owner * c:(owner + 1) * c] for q in order])
    tree = tree_sum(list(parts))
    exact = sum(p.double() for p in parts).to(torch.bfloat16)
    rec = {"ranks_per_token": float((per_rank > 0).sum(0).float().mean())}
    for name, x, y in (("ring vs sequential", ring, seq), ("tree vs sequential", tree, seq), ("ring vs tree", ring, tree),
                       ("ring vs exact-then-round", ring, exact)):
        d = (ordinal(x) - ordinal(y)).abs()
        rec[name] = {"rate": float((d > 0).float().mean()), "max_ulp": int(d.max())}
    print("SUMORDER_CPU REPORT " + json.dumps(rec))
    Path(a.out).write_text(json.dumps(rec, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
