"""Skew-stress inputs for the decode layer (stack10 skew job; README: SKEW_README.md).

Every case is a legal judge-style input of `reference.generate_input` (batch = tokens, q_len 1, page 1, spread fixed) in which the
first `same` requests are made IDENTICAL: same residual stream, same normalized attention input, and the same cached K / V
content (request b's cache pages are copies of request 0's pages; all lengths are equal under spread "fixed"). Identical
inputs give identical attention output, identical FFN input and so identical routing out of the CANDIDATE'S OWN router
(nothing is overridden inside the kernel): all `same` tokens pick the same top-8 experts. The remaining requests (U cases) keep
their generated content and are required to avoid every local expert the identical group uses, so the busiest local expert
gets exactly `same` routes.

`build_case` verifies this against the reference's own routing (fp64 router, biased top-8) and retries the data seed until
the case is realised: identical group sets, the busiest LOCAL expert has exactly `same` routes, and the gap between the 8th
and 9th biased score of the group is at least MARGIN_MIN (so a harmless near-tie flip cannot dissolve the case).
local_start is set the way the judge's case_fields does it: the 32-expert range that the routing sends the most pairs to.
"""
from __future__ import annotations

import torch

CASES = [  # name, tokens, same (leading identical requests), layer
    ("S8", 8, 8, "sliding"),     # TINY2 edge: 8 routes on each of the group's experts (largest job TINY2 may see)
    ("S9", 9, 9, "sliding"),     # MID: 9 routes -> a fat expert, split 8 + 1
    ("U9", 9, 8, "sliding"),     # MID: exactly 8 on the busiest local expert (no split), 1 other token elsewhere
    ("S16", 16, 16, "sliding"),  # MID: 16 routes -> 8 + 8
    ("U16", 16, 15, "sliding"),  # MID: 15 routes on the busiest local expert -> 8 + 7, the 16th token elsewhere
    ("S16F", 16, 16, "full"),    # same as S16 on a full-attention layer
]
CTX = 8000
SEED0 = 5301
MARGIN_MIN = 2e-3
LOCAL = 32
N_EXPERTS = 256
TOP_K = 8


def replicate(data: dict, same: int) -> None:
    """Make requests 0 .. same-1 identical (stream, attention input, cached K / V pages). In place."""
    if same <= 1:
        return
    cfg = data["config"]
    assert cfg["page_size"] == 1 and cfg["q_len"] == 1, "skew cases are page 1, q_len 1"
    seq = data["seq_lens"]
    assert bool((seq == seq[0]).all()), "skew cases need equal lengths (spread fixed)"
    for key in ("stream", "attn_input"):
        data[key][1:same] = data[key][0]
    pt = data["page_table"]
    n = int(seq[0]) + cfg["q_len"]          # pages in use per request (the last one is the new token's slot)
    src = pt[0, :n].long()
    for key in ("k_cache", "v_cache"):
        c = data[key].view(torch.uint8)
        for b in range(1, same):
            c[pt[b, :n].long()] = c[src]


def local_hist(ids: torch.Tensor, local_start: int) -> torch.Tensor:
    """Routes per LOCAL expert (index 0..31 = local_start .. local_start + 31) from global ids [T, 8]."""
    loc = (ids.long().cpu() - int(local_start)) % N_EXPERTS
    return torch.bincount(loc[loc < LOCAL], minlength=LOCAL)


def jobs_mid(hist: torch.Tensor, cap: int = 8) -> int:
    """MID's job count for this routing: an expert with more than `cap` routes is split into ceil(routes / cap) jobs."""
    return int(sum(-(-int(c) // cap) for c in hist.tolist() if c > 0))


def build_case(ref, weights, name: str, tokens: int, same: int, layer: str, device: str = "cuda", ctx: int = CTX,
               seed0: int = SEED0, tries: int = 40, verbose: bool = True):
    """(data, info) for one case; info holds CPU tensors / plain numbers only. Raises RuntimeError if not realisable."""
    why = []
    for k in range(tries):
        seed = seed0 + 17 * k
        data = ref.generate_input(batch=tokens, ctx=ctx, layer=layer, seed=seed, q_len=1, spread="fixed", dist="soft",
                                  page=1, local_start=0, device=device)
        replicate(data, same)
        front = ref.ref_front(data, weights)
        biased = front["biased"]
        top = biased.topk(TOP_K + 1, dim=-1)
        ids = top.indices[:, :TOP_K].to(torch.int32)
        margin = (top.values[:, TOP_K - 1] - top.values[:, TOP_K])[:same]
        sets = ids[:same].long().sort(-1).values
        if not bool((sets == sets[0]).all()):
            why.append(f"seed {seed}: identical group routes differently in the reference")
            continue
        pairs = torch.bincount((ids // LOCAL).flatten().long(), minlength=N_EXPERTS // LOCAL)
        ls = LOCAL * int(pairs.argmax())
        hist = local_hist(ids, ls)
        target = int(same)
        if int(hist.max()) != target:
            why.append(f"seed {seed}: busiest local expert has {int(hist.max())} routes, wanted {target}")
            continue
        if float(margin.min()) < MARGIN_MIN:
            why.append(f"seed {seed}: 8th / 9th score gap {float(margin.min()):.1e} < {MARGIN_MIN:g}")
            continue
        data["local_start"] = torch.tensor([ls], dtype=torch.int32, device=data["stream"].device)
        info = {"name": name, "T": tokens, "same": same, "layer": layer, "seed": seed, "tries": k + 1, "ctx": ctx,
                "local_start": ls, "ref_ids": ids.cpu(), "ref_scores": front["scores"].float().cpu(),
                "hist": hist, "target": target, "margin_min": float(margin.min()),
                "group_set": sets[0].cpu().tolist(), "jobs_mid": jobs_mid(hist),
                "fat": int((hist > 8).sum())}
        if verbose:
            print(f"[skew] case {name}: T {tokens} same {same} {layer} seed {seed} (try {k + 1}) local_start {ls}: busiest local "
                  f"expert {target} routes, local routes per expert {sorted([int(c) for c in hist.tolist() if c], reverse=True)}, "
                  f"MID jobs {info['jobs_mid']}, fat experts {info['fat']}, 8th/9th gap {info['margin_min']:.1e}", flush=True)
        return data, info
    raise RuntimeError(f"case {name} not realisable in {tries} seeds: " + "; ".join(why[-4:]))
