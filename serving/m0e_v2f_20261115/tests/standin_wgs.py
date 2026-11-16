"""V2E: a stand-in for the WGS extension's wgs_moe_forward (no CUDA build), for tests/regroup_cpu.py (T1, T2, T8) and
tests/node_image.py (T5). Device-agnostic torch code; it never runs inside a captured graph segment.

What it reproduces of the real launch (csrc/wgs_launch.cu, wgs_common.cuh route(), wgs_kernel.cuh, wgs_pipeline.cuh
wgs_epi_tile<true>), with the constants parsed from the tree's csrc (csrc_constants), never from runner.py:
  - the launcher's argument checks: M <= MMAX rows, ids int32, contiguous and 16 B aligned, 5 weight tensors;
  - route(): the launch's local (token, slot) entries sorted by local expert, stable in entry order (entry =
    token x 8 + slot); entry q of that order owns ybuf row q;
  - ybuf = scratch[1] from float EMAX on (p.ybuf = p.ss + EMAX), HD floats per row: each local entry's per-route
    FP32 row is written there;
  - the final pass: out[t] = sum over local slots of tw x rsqrt(ss / HD + 1e-8) x y (BF16), in slot order.
The per-route arithmetic is exact and order-independent: y = x[t] (bf16 -> fp32) x f(e), f = 1 + e / 64 on even
columns and 1 - e / 128 on odd ones, for local expert e (a bf16 value times an 8-bit factor is exact in FP32), so a
regrouped call and the direct per-token formula see bit-identical route rows. V2F: f differs between experts in
direction, not only in scale, so a wrong expert survives the finalize's RMS norm (v2e's f = 1 + e / 64 did not). It also records every launch: rows, local entries per row, and the kernel's job sizes
(experts with more than SK_T entries become jobs of at most FT_T tokens), so tests can check that every regrouped
job carries FT_T tokens.
"""
import re
from pathlib import Path

import torch

CSRC = "python/sglang/srt/layers/moe/muse_spark_wgs/csrc"


def csrc_constants(tree: Path) -> dict:
    """FT_T, SK_T, MMAX, EMAX (as MMAX x 8), HD and the ybuf offset expression, parsed from the tree's csrc."""
    common = (tree / CSRC / "wgs_common.cuh").read_text()
    launch = (tree / CSRC / "wgs_launch.cu").read_text()
    ft = int(re.search(r"constexpr int FT_T = (\d+);", common).group(1))
    sk = int(re.search(r"constexpr int SK_T = (\d+);", common).group(1))
    m = re.search(r"constexpr int MMAX = (\d+), EMAX = MMAX \* (\d+),", common)
    hd = int(re.search(r"constexpr int HD = (\d+), ID = (\d+);", common).group(1))
    ybuf = re.search(r"p\.ybuf = p\.ss \+ muse_wgs::(\w+);", launch).group(1)
    ss = re.search(r"p\.ss = \(float\*\)scratch\[(\d)\]\.data_ptr\(\);", launch).group(1)
    return {"FT_T": ft, "SK_T": sk, "MMAX": int(m.group(1)), "EMAX": int(m.group(1)) * int(m.group(2)),
            "TOPK": int(m.group(2)), "HD": hd, "YBUF_AFTER": ybuf, "SS_SCRATCH": int(ss)}


def route_factor(e: torch.Tensor, hd: int = 4096) -> torch.Tensor:
    """f(e) per column, shape e.shape + (hd,): 1 + e / 64 on even columns, 1 - e / 128 on odd ones (V2F)."""
    ef = e.to(torch.float32).unsqueeze(-1)
    even = (torch.arange(hd, device=e.device) % 2 == 0)
    return torch.where(even, 1.0 + ef / 64.0, 1.0 - ef / 128.0)


class StandInExt:
    def __init__(self, consts: dict, *, lo: int, nloc: int = 32):
        self.c, self.lo, self.nloc = consts, lo, nloc
        self.launches = []  # dicts: rows, local entries per row, job sizes
        self.record_only = False  # True: check and record, write nothing (split tests)

    def wgs_moe_forward(self, w, scratch, x, ids, tw, out, lo, nloc, grid):
        c = self.c
        n = x.shape[0]
        assert len(w) == 5, "5 weight tensors"
        assert 1 <= n <= c["MMAX"], ("rows", n)
        assert x.dtype == torch.bfloat16 and x.is_contiguous() and x.shape[1] == c["HD"]
        assert ids.dtype == torch.int32 and ids.is_contiguous() and ids.data_ptr() % 16 == 0, "ids int32, aligned"
        assert tuple(ids.shape) == (n, c["TOPK"]) and tuple(tw.shape) == (n, c["TOPK"]) and tw.dtype == torch.float32
        assert tuple(out.shape) == (n, c["HD"]) and out.dtype == torch.bfloat16
        assert lo == self.lo and nloc == self.nloc, (lo, nloc)
        v = ids.to(torch.int64) - lo
        local = (v >= 0) & (v < nloc)
        e_flat = torch.where(local, v, nloc).view(-1)
        order = torch.sort(e_flat, stable=True).indices  # route(): by expert, stable in entry order
        n_local = int(local.sum())
        ent = order[:n_local]
        counts = torch.bincount(e_flat, minlength=nloc + 1)[:nloc].tolist()
        jobs = []
        for cnt in counts:
            if cnt > c["SK_T"]:
                jobs += [min(c["FT_T"], cnt - q * c["FT_T"]) for q in range(-(-cnt // c["FT_T"]))]
            elif cnt > 0:
                jobs.append(cnt)
        self.launches.append({"rows": n, "local_per_row": local.sum(1).tolist() if n <= 4096 else None,
                              "local_slot0": bool(local[:, 0].all()) and not bool(local[:, 1:].any()),
                              "jobs": jobs})
        if self.record_only:
            return
        tok, e = ent // c["TOPK"], e_flat[ent]
        y = x[tok].to(torch.float32) * route_factor(e, c["HD"])
        ybuf = scratch[c["SS_SCRATCH"]][c["EMAX"]: c["EMAX"] + c["EMAX"] * c["HD"]].view(c["EMAX"], c["HD"])
        ybuf[:n_local] = y
        # final pass (kernel order): per token, slots in order
        acc = torch.zeros((n, c["HD"]), dtype=torch.float32, device=x.device)
        qpos = torch.full((n * c["TOPK"],), -1, dtype=torch.int64, device=x.device)
        qpos[ent] = torch.arange(n_local, device=x.device)
        qpos = qpos.view(n, c["TOPK"])
        for s in range(c["TOPK"]):
            live = qpos[:, s] >= 0
            if not bool(live.any()):
                continue
            rows = ybuf[qpos[:, s].clamp(min=0)]
            r = tw[:, s:s + 1] * torch.rsqrt((rows * rows).sum(1, keepdim=True) / c["HD"] + 1e-8)
            acc = torch.where(live.unsqueeze(1), acc + r * rows, acc)
        out.copy_(acc.to(torch.bfloat16))


def ref_dense(yd: torch.Tensor, live: torch.Tensor, s: torch.Tensor, eps: float) -> torch.Tensor:
    """The per-token formula of stock's finalize on dense route rows yd [T, K, H] (FP32), slot order, in torch:
    var = sum(y^2) / H; acc += (y x rsqrt(var + eps)) x s for live slots; BF16."""
    t, k, h = yd.shape
    acc = torch.zeros((t, h), dtype=torch.float32, device=yd.device)
    for j in range(k):
        y = yd[:, j]
        var = (y * y).sum(-1, keepdim=True) / h
        prod = (y * torch.rsqrt(var + eps)) * s[:, j:j + 1]
        acc = torch.where(live[:, j:j + 1], acc + prod, acc)
    return acc.to(torch.bfloat16)


class RefFinalize:
    """A torch stand-in for finalize.route_norm_weighted_sum (the Triton kernel itself is T3): gathers the rows
    through pos and applies ref_dense; records the gathered rows' live entries for comparison."""

    def __init__(self):
        self.gathered = []

    def __call__(self, y, pos, scores, out, *, eps):
        assert y.dtype == torch.float32 and pos.dtype == torch.int32 and scores.dtype == torch.float32
        assert y.is_contiguous() and pos.is_contiguous() and scores.is_contiguous() and out.is_contiguous()
        assert tuple(out.shape) == (pos.shape[0], y.shape[1])
        live = pos >= 0
        yd = y[pos.clamp(min=0).to(torch.int64)]
        self.gathered.append((yd, live))
        out.copy_(ref_dense(yd, live, scores, eps))


def direct_rows(x: torch.Tensor, ids: torch.Tensor, lo: int, nloc: int = 32):
    """The direct per-route rows [T, K, H] (zeros where not local) and the live mask."""
    v = ids.to(torch.int64) - lo
    live = (v >= 0) & (v < nloc)
    yd = x.to(torch.float32).unsqueeze(1) * route_factor(v.clamp(0, nloc - 1), x.shape[1])
    return torch.where(live.unsqueeze(2), yd, torch.zeros_like(yd)), live
