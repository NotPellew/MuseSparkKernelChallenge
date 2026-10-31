"""NEVER-SUBMIT. Four-items item 2: heavy-tailed activation generators (spec: four_items_merged_plan_2026-10-31.md).

dists: normal, uniform, laplace, exponential, lognormal, each rescaled per row to the generator's own row RMS;
plus "<base>+o<k>x<m>": base in {normal, laplace}, k in {1, 4} entries per row set to +-m x row RMS
(m in {100, 300, 1000}; random sign and position). Activations only; weights are the harness's.
"""
import math

import torch

BASE = ("normal", "uniform", "laplace", "exponential", "lognormal")
DISTS = BASE + tuple(f"{b}+o{k}x{m}" for b in ("normal", "laplace") for k in (1, 4) for m in (100, 300, 1000))
SEEDS = (1, 2, 3)


def _base(name, shape, gen, device):
    if name == "normal":
        return torch.randn(shape, generator=gen, device=device)
    if name == "uniform":
        return (torch.rand(shape, generator=gen, device=device) * 2 - 1) * math.sqrt(3)
    if name == "laplace":
        u = torch.rand(shape, generator=gen, device=device).clamp(1e-7, 1 - 1e-7) - 0.5
        return -torch.sign(u) * torch.log1p(-2 * u.abs()) / math.sqrt(2)
    if name == "exponential":
        return -torch.log(torch.rand(shape, generator=gen, device=device).clamp(min=1e-12))
    if name == "lognormal":
        return torch.exp(torch.randn(shape, generator=gen, device=device))
    raise ValueError(name)


def rows(dist, target_rms, cols, seed, device="cuda"):
    """[R, cols] float32 rows of `dist`, each row scaled to target_rms[r] (then outliers on top)."""
    gen = torch.Generator(device=device).manual_seed(7919 * seed + 17)
    base, _, out = dist.partition("+")
    r = target_rms.numel()
    x = _base(base, (r, cols), gen, device)
    x = x * (target_rms.float().reshape(-1, 1) / x.pow(2).mean(-1, keepdim=True).sqrt().clamp(min=1e-30))
    if out:
        k, m = (int(v) for v in out[1:].split("x"))
        pos = torch.rand((r, cols), generator=gen, device=device).argsort(-1)[:, :k]
        sign = torch.randint(2, (r, k), generator=gen, device=device).float() * 2 - 1
        x.scatter_(1, pos, sign * m * target_rms.float().reshape(-1, 1))
    return x
