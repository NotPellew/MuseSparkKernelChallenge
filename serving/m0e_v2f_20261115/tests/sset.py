"""V2F: the v28 H200 timing run's route counts per local expert (tests/sset_counts_v28.json, written by
tools/extract_sset_counts.py from h200/results/m0e_20261116T090449Z/raw_results/50_v2e/time_b*/run/stage_time.json)
as routings, for hot_cpu.py's and decode_gemm_gpu.py's S-set checks.

Sets: S the harness's board-like skew (the same sorted counts on every item, on each item's own expert order), R the
real router weights on proxy activations, U uniform; items "L<layer>.r<rank>"; token counts 753 .. 16,384.
"""
import hashlib
import json
from pathlib import Path

import torch

FIXTURE = Path(__file__).resolve().parent / "sset_counts_v28.json"
FIXTURE_MD5 = "5b29f26b2b4a772db6768e7ca18a24e6"


def load() -> dict:
    data = FIXTURE.read_bytes()
    md5 = hashlib.md5(data).hexdigest()
    if md5 != FIXTURE_MD5:
        raise RuntimeError(f"{FIXTURE.name}: md5 {md5}, want {FIXTURE_MD5}")
    return json.loads(data)


def rank_lo(item: str, nloc: int = 32) -> int:
    """The first global expert of the item's rank (EP8: rank r owns experts 32 r .. 32 r + 31)."""
    return nloc * int(item.rsplit(".r", 1)[1])


def ids_from_counts(counts, m: int, lo: int, seed: int, n_glob: int = 256, nloc: int = 32) -> torch.Tensor:
    """topk_ids [m, 8] (int32, CPU) with exactly counts[e] routes to local expert lo + e: every slot starts with a
    distinct non-local expert; then each local expert, largest count first, takes counts[e] random tokens that still
    have a non-local slot, and one random such slot of each. Ids stay distinct within a token."""
    if len(counts) != nloc or sum(counts) > 8 * m:
        raise ValueError(f"{len(counts)} counts summing to {sum(counts)} for {m} tokens")
    g = torch.Generator().manual_seed(seed)
    others = torch.cat((torch.arange(0, lo), torch.arange(lo + nloc, n_glob)))
    ids = others[torch.rand((m, others.numel()), generator=g).argsort(1)[:, :8]]
    free = torch.ones((m, 8), dtype=torch.bool)
    for e in sorted(range(nloc), key=lambda e: (-counts[e], e)):
        c = counts[e]
        if not c:
            continue
        cand = torch.nonzero(free.any(1)).squeeze(1)
        if cand.numel() < c:
            raise ValueError(f"expert {e}: {c} routes, {cand.numel()} tokens with a free slot")
        tok = cand[torch.randperm(cand.numel(), generator=g)[:c]]
        slot = torch.rand((c, 8), generator=g).masked_fill(~free[tok], -1.0).argmax(1)
        ids[tok, slot] = lo + e
        free[tok, slot] = False
    return ids.to(torch.int32)
