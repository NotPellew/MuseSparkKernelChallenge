"""Gate measurement: the statistics and the planted defects (PREREG.md sections 3 and 4). Pure torch; runs on CPU (fixtures)
and CUDA (box) unchanged. Every quantity is exact on the BF16 grid: distances are counted in BF16 grid steps between the
arm's output and the FP64 oracle's BF16 output, never estimated.

Terms (PREREG.md 3):
  ord(v)      the BF16 value's position on the ordered grid: +mag for v >= 0, -mag for v < 0, mag = bits & 0x7FFF (so +0 = -0 = 0).
  n_j         grid distance |ord(out_j) - ord(ref_j)| ("ULPs"); n_j = 1 is a one-ULP disagreement.
  m_j         signed move away from zero: sign(ref_j) * (ord(out_j) - ord(ref_j)); for ref_j = 0, |ord(out_j)|.
  step_j      |value at ord(ref_j) +- 1 toward out_j  -  ref_j|: the size of ONE grid step at ref_j in out_j's direction.
  significant |ref_j| >= 2^-8 * max |ref| over the unit (row or block).
Statistics per unit (row or block):
  rel     ||out - ref|| / ||ref||                          (the module's row / expert / batch statistic)
  cf_rel  the same with every n_j = 1 element set to ref_j (the counterfactual: all one-ULP disagreements removed)
  excess  || max(0, |out_j - ref_j| - step_j) || / ||ref||  (error beyond one grid step)
  bias    mean over significant elements of m_j             (signed, in grid steps; > 0 = away from zero)
  ulpmax  max over significant elements of n_j
"""
from __future__ import annotations

import hashlib
import math

import torch

SIG = 2.0 ** -8
ROW_TOL, BATCH_TOL, EXPERT_TOL, POOLED_TOL = 5.2e-3, 1.2e-3, 2.8e-3, 1.0e-3
MIN_SIG_ROW = 32   # a row's bias needs at least this many significant elements to be defined (PREREG 3)


def ordv(b: torch.Tensor) -> torch.Tensor:
    """BF16 tensor -> int64 grid ordinal."""
    bits = b.contiguous().view(torch.int16).to(torch.int64)
    mag = bits & 0x7FFF
    return torch.where(bits < 0, -mag, mag)


def from_ord(o: torch.Tensor) -> torch.Tensor:
    """int64 grid ordinal -> BF16 value (0 -> +0)."""
    mag = o.abs()
    bits = torch.where(o < 0, mag | 0x8000, mag)
    bits = torch.where(bits >= 0x8000, bits - 0x10000, bits)
    return bits.to(torch.int16).view(torch.bfloat16)


def parts(out: torch.Tensor, ref: torch.Tensor) -> dict:
    """Element-level pieces for a [rows, H] pair of BF16 tensors (same shape)."""
    o, r = ordv(out), ordv(ref)
    d = o - r
    n = d.abs()
    rd, od = ref.double(), out.double()
    delta = od - rd
    toward = from_ord(r + torch.sign(d)).double()
    step = (toward - rd).abs()
    excess = torch.where(n >= 1, (delta.abs() - step).clamp_min(0.0), torch.zeros_like(delta))
    m = torch.where(rd != 0, torch.sign(rd).to(torch.int64) * d, o.abs())
    return {"n": n, "m": m, "delta": delta, "excess": excess, "rd": rd, "finite": torch.isfinite(od)}


def _rel(num: torch.Tensor, den: torch.Tensor):
    """rel L2 along the last dim (num, den FP64); den 0 -> num (as the module's _rel_l2)."""
    a, b = num.pow(2).sum(-1).sqrt(), den.pow(2).sum(-1).sqrt()
    return torch.where(b > 0, a / b.clamp_min(1e-300), a)


def row_stats(out: torch.Tensor, ref: torch.Tensor) -> dict:
    """Per row, every statistic (vectors of length rows)."""
    p = parts(out, ref)
    rd, n = p["rd"], p["n"]
    cf = torch.where(n == 1, torch.zeros_like(p["delta"]), p["delta"])
    amax = rd.abs().max(dim=1)
    sig = rd.abs() >= SIG * amax.values[:, None]
    nsig = sig.sum(1)
    msum = torch.where(sig, p["m"], torch.zeros_like(p["m"])).sum(1).double()
    bias = torch.where(nsig >= MIN_SIG_ROW, msum / nsig.clamp_min(1), torch.full_like(msum, float("nan")))
    ulpmax = torch.where(sig, n, torch.zeros_like(n)).max(1).values
    norm2 = rd.pow(2).sum(1)
    dom = amax.indices
    domv = rd.gather(1, dom[:, None])[:, 0]
    up = from_ord(ordv(ref).gather(1, dom[:, None])[:, 0] + torch.where(domv >= 0, 1, -1)).double()
    floor = torch.where(norm2 > 0, (up - domv).abs() / norm2.sqrt().clamp_min(1e-300), torch.zeros_like(domv))
    return {"rel": _rel(p["delta"], rd), "cf_rel": _rel(cf, rd), "excess": _rel(p["excess"], rd), "bias": bias, "n_sig": nsig,
            "ulpmax": ulpmax, "ndiff": (n > 0).sum(1), "ndiff_sig": (sig & (n > 0)).sum(1), "n1": (n == 1).sum(1),
            "n2p_sig": (sig & (n >= 2)).sum(1), "share": torch.where(norm2 > 0, domv.pow(2) / norm2.clamp_min(1e-300), torch.zeros_like(domv)),
            "floor": floor, "dom": dom, "dom_n": n.gather(1, dom[:, None])[:, 0], "nonfinite": (~p["finite"]).sum(1)}


def block_stats(out: torch.Tensor, ref: torch.Tensor, blocks: int) -> dict:
    """Per block of rows (iso batches: block e = local expert e's rows), every statistic (vectors of length blocks)."""
    rows = out.shape[0] // blocks
    p = parts(out, ref)
    H = out.shape[1]
    shp = (blocks, rows * H)
    rd, n, m = p["rd"].reshape(shp), p["n"].reshape(shp), p["m"].reshape(shp)
    delta, ex = p["delta"].reshape(shp), p["excess"].reshape(shp)
    cf = torch.where(n == 1, torch.zeros_like(delta), delta)
    sig = rd.abs() >= SIG * rd.abs().max(1).values[:, None]
    nsig = sig.sum(1)
    bias = torch.where(sig, m, torch.zeros_like(m)).sum(1).double() / nsig.clamp_min(1)
    return {"rel": _rel(delta, rd), "cf_rel": _rel(cf, rd), "excess": _rel(ex, rd), "bias": bias, "n_sig": nsig,
            "ulpmax": torch.where(sig, n, torch.zeros_like(n)).max(1).values, "ndiff": (n > 0).sum(1), "n1": (n == 1).sum(1)}


def batch_stats(out: torch.Tensor, ref: torch.Tensor) -> dict:
    p = parts(out, ref)
    flat = lambda t: t.reshape(1, -1)   # noqa: E731
    cf = torch.where(p["n"] == 1, torch.zeros_like(p["delta"]), p["delta"])
    return {"rel": float(_rel(flat(p["delta"]), flat(p["rd"]))[0]), "cf_rel": float(_rel(flat(cf), flat(p["rd"]))[0]),
            "excess": float(_rel(flat(p["excess"]), flat(p["rd"]))[0]), "nonfinite": int((~p["finite"]).sum())}


def module_gates(case: str, out: torch.Tensor, ref: torch.Tensor) -> dict:
    """The module's own gate statistics for one case (row / batch / iso expert), plus their counterfactuals. T < 8 cases
    carry their rows for the pooled gate (computed by the caller over T1..T7)."""
    rs = row_stats(out, ref)
    g = {"row": float(rs["rel"].max()), "cf_row": float(rs["cf_rel"].max())}
    if not case.startswith("T") or int(case[1:]) >= 8:
        b = batch_stats(out, ref)
        g.update(batch=b["rel"], cf_batch=b["cf_rel"])
    if case.startswith("iso"):
        bs = block_stats(out, ref, 32)
        g.update(expert=float(bs["rel"].max()), cf_expert=float(bs["cf_rel"].max()), worst_expert=int(bs["rel"].argmax()))
    return g


def gate_fails(case: str, g: dict) -> list:
    """Which module gates fail (strict <, as the module), on the measured and on the counterfactual values."""
    out = []
    for kind, val, cfv, bound in (("row", g.get("row"), g.get("cf_row"), ROW_TOL), ("batch", g.get("batch"), g.get("cf_batch"), BATCH_TOL),
                                  ("expert", g.get("expert"), g.get("cf_expert"), EXPERT_TOL), ("pooled", g.get("pooled"), g.get("cf_pooled"), POOLED_TOL)):
        if val is not None and not val < bound:
            out.append({"gate": kind, "value": val, "cf_value": cfv, "bound": bound, "cf_passes": bool(cfv is not None and cfv < bound)})
    return out


# ------------------------------------------------------------------------------------------- planted defects (PREREG 4)
def bump(out: torch.Tensor, rows_mask: torch.Tensor, frac: float, step: int) -> torch.Tensor:
    """The qualification's OracleExt perturbation (serving/m0_20261103/tests/image_check_m0.py), applied to the arm's
    output: on the selected rows, a `frac` share of the nonzero elements moves `step` grid steps away from zero (seed 11)."""
    bits = out.contiguous().view(torch.int16)
    gen = torch.Generator(device=out.device).manual_seed(11)
    sel = (torch.rand(bits.shape, generator=gen, device=out.device) < frac) & rows_mask[:, None] & ((bits & 0x7FFF) != 0)
    return torch.where(sel, bits + step, bits).view(torch.bfloat16)


def tuned_bump(out, ref, rows_mask, target, frac0, step, cap1=False):
    """The qualification's two-pass tuning of the bump share toward a target rel L2 on the selected rows."""
    frac = frac0
    sel = rows_mask.nonzero().flatten()
    for _ in range(2):
        o = bump(out, rows_mask, frac, step)
        e = float(_rel((o[sel].double() - ref[sel].double()).reshape(1, -1), ref[sel].double().reshape(1, -1))[0])
        frac = frac * (target / max(e, 1e-9)) ** 2
        if cap1:
            frac = min(1.0, frac)
    o = bump(out, rows_mask, frac, step)
    e = float(_rel((o[sel].double() - ref[sel].double()).reshape(1, -1), ref[sel].double().reshape(1, -1))[0])
    return o, frac, e


def scale_bytes_defect(sf: torch.Tensor, expert: int, channel: int, kblocks: int) -> tuple:
    """A wrong FP8 block scale: expert `expert`, output channel `channel`, k-blocks 0..kblocks-1 doubled (byte + 8 = exponent
    + 1) or, where that would leave the PRMT/SC6 range 0x40..0x7E, halved (byte - 8). Returns (modified copy, record).
    The record holds POSITIONS, counts and sha256 digests only: no weight or scale byte leaves the box (PREREG_v2 8)."""
    b = sf.contiguous().view(torch.uint8).clone()
    row = b[expert, channel, :kblocks].to(torch.int32)
    new = torch.where(row + 8 <= 0x7E, row + 8, row - 8)
    b[expert, channel, :kblocks] = new.to(torch.uint8)
    dig = lambda t: hashlib.sha256(bytes(t.to(torch.uint8).cpu().tolist())).hexdigest()   # noqa: E731
    return b.view(torch.float8_e4m3fn), {"expert": expert, "channel": channel, "kblocks": kblocks, "doubled": int((new > row).sum()),
                                         "halved": int((new < row).sum()), "sha256_before": dig(row), "sha256_after": dig(new)}


def dose(defect: torch.Tensor, clean: torch.Tensor, rows) -> dict:
    """The planted defect's ACHIEVED dose on its unit, against the arm's own clean output (so legitimate noise does not count):
    steps = mean |grid move| over the unit's nonzero elements; rel = ||defect - clean|| / ||clean||; moved = share moved."""
    d, c = defect[rows], clean[rows]
    mv = (ordv(d) - ordv(c)).abs()
    nz = c.contiguous().view(torch.int16) & 0x7FFF != 0
    n = int(nz.sum())
    cd = c.double()
    num = float((d.double() - cd).pow(2).sum().sqrt())
    den = float(cd.pow(2).sum().sqrt())
    return {"steps": float(mv[nz].double().sum()) / max(n, 1), "rel": num / den if den > 0 else num, "moved": int((mv > 0).sum()) / max(n, 1)}


def instance_facts(gate: str, out: torch.Tensor, ref: torch.Tensor, stock: torch.Tensor, bound: float) -> dict:
    """PREREG_v2 6: the per-instance cause test for one failing gate. The unit is the gate's rows (row / one-row iso expert:
    the worst row; batch / pooled: every row of the case). Recorded directly: the worst row's dominant element (share, its
    grid distance for M0d and stock), how many other elements differ, and three counterfactual gate values: every one-step
    disagreement removed; ONLY the dominant elements' one-step disagreements removed; nothing removed (as measured)."""
    o, r = ordv(out), ordv(ref)
    n = (o - r).abs()
    rd = ref.double()
    rs = row_stats(out, ref)
    wi = int(rs["rel"].argmax())
    dom = rd.abs().argmax(dim=1)
    rows_idx = torch.arange(out.shape[0], device=out.device)
    dom_mask = torch.zeros_like(n, dtype=torch.bool)
    dom_mask[rows_idx, dom] = True
    delta = out.double() - rd
    one = n == 1

    def gate_value(dl):
        if gate == "row" or gate == "expert":
            return float(_rel(dl[wi:wi + 1], rd[wi:wi + 1])[0])
        return float(_rel(dl.reshape(1, -1), rd.reshape(1, -1))[0])
    v = gate_value(delta)
    cf_all = gate_value(torch.where(one, torch.zeros_like(delta), delta))
    cf_dom = gate_value(torch.where(one & dom_mask, torch.zeros_like(delta), delta))
    sn = (ordv(stock) - r).abs()
    dj = int(dom[wi])
    f = {"worst_row": wi, "dominant": dj, "share": float(rs["share"][wi]), "m0d_dom_steps": int(n[wi, dj]), "stock_dom_steps": int(sn[wi, dj]),
         "m0d_equals_stock_at_dom": bool(out[wi, dj].view(torch.int16) == stock[wi, dj].view(torch.int16)),
         "others_differing": int((n[wi] > 0).sum()) - int(n[wi, dj] > 0), "others_sig_2plus": int(rs["n2p_sig"][wi]) - int(n[wi, dj] >= 2),
         "value": v, "cf_all_one_step": cf_all, "cf_dominant_only": cf_dom, "bound": bound}
    f["fails"] = not v < bound
    f["dominant_alone_explains"] = f["fails"] and cf_dom < bound
    f["one_step_explains"] = f["fails"] and cf_all < bound
    f["class"] = ("F1" if f["dominant_alone_explains"] and f["m0d_dom_steps"] == 1 else
                  "F2" if f["one_step_explains"] else "REFUTES" if f["fails"] else "NOT REPRODUCED")
    return f


def elem_dump(out: torch.Tensor, ref: torch.Tensor, row: int, cap: int = 64) -> dict:
    """Element-level evidence for one row: every differing element (up to `cap`, largest |delta| first) with both BF16 bit
    patterns and its signed grid distance, the 8 largest |ref| elements, and the row's concentration facts."""
    o, r = out[row:row + 1], ref[row:row + 1]
    p = parts(o, r)
    rs = row_stats(o, r)
    d = p["delta"][0].abs()
    idx = (p["n"][0] > 0).nonzero().flatten()
    idx = idx[d[idx].argsort(descending=True)][:cap]
    ob, rb = o[0].view(torch.int16), r[0].view(torch.int16)
    sd = (ordv(o) - ordv(r))[0]
    top = r[0].double().abs().topk(8).indices
    return {"row": row, "ndiff": int(rs["ndiff"][0]), "rel": float(rs["rel"][0]), "cf_rel": float(rs["cf_rel"][0]),
            "share": float(rs["share"][0]), "floor": float(rs["floor"][0]), "dom": int(rs["dom"][0]), "dom_n": int(rs["dom_n"][0]),
            "diff": [[int(j), int(rb[j]), int(ob[j]), int(sd[j])] for j in idx.tolist()],
            "top8_ref": [[int(j), int(rb[j])] for j in top.tolist()]}


def bits_list(t: torch.Tensor) -> list:
    return [int(v) for v in t.contiguous().view(torch.int16).flatten().tolist()]


def finite_or_none(x):
    return x if isinstance(x, float) and math.isfinite(x) else None
