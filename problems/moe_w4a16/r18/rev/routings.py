"""Routing helpers for the review drivers."""
import torch
import reference


def make_input(bs, dist, seed):
    if dist in ("normal", "skewed"):
        return reference.generate_input(bs, "ep8", seed=seed, dist=dist)
    d = reference.generate_input(bs, "ep8", seed=seed, dist="normal")
    g = torch.Generator(device="cuda").manual_seed(seed)
    # non-local distinct experts 32..255 per token
    nl = torch.rand((bs, 224), generator=g, device="cuda").argsort(dim=1)[:, :8].to(torch.int32) + 32
    ids = nl.clone()
    if dist == "hot1":
        ids[:, 0] = 0
    elif dist == "hot4":
        ids[:, :4] = torch.arange(4, device="cuda", dtype=torch.int32)
    elif dist == "all8":
        ids[:, :] = torch.arange(8, device="cuda", dtype=torch.int32)
    elif dist == "sparse1":
        ids[bs // 2, 0] = 5
    elif dist == "nolocal":
        pass
    elif dist == "dup":
        loc = torch.randint(0, 32, (bs,), generator=g, device="cuda", dtype=torch.int32)
        ids[:, 0] = loc
        ids[:, 1] = loc
        ids[:, 2] = (loc + 7) % 32
    else:
        raise ValueError(dist)
    perm = torch.rand((bs, 8), generator=g, device="cuda").argsort(dim=1)   # local slots anywhere in the 8
    d["topk_ids"] = torch.gather(ids, 1, perm).contiguous()
    w = torch.rand((bs, 8), generator=g, device="cuda") + 0.05
    d["topk_weights"] = (w / w.sum(-1, keepdim=True)).float().contiguous()
    return d


