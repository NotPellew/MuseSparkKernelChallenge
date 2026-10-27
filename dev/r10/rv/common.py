"""Opus pre-submit review of dev/cz7/cand_cz7_f3.py (lskc): shared helpers.

my_decode_planes / my_apply_exc are an INDEPENDENT decoder of the lskc storage format, derived from
  * the PTX ISA m16n8k16 .bf16 A-fragment layout (a0..a7 of lane = 4*groupID + tig:
    row = groupID + 8 * ((e >> 1) & 1), logical col = 2 * tig + (e & 1) + 8 * (e >> 2)),
  * the kernel's x (B) loads (b0 = x[16t + 4i + {0,1}], b1 = x[16t + 4i + 2 + {0,1}] inside a 64-wide chunk), so
    logical col 2t + e' + 8p of k16 block i <-> physical col 64c + 16t + 4i + 2p + e',
  * the kernel's dec8() / load code: lane's 3 uint4 per (row block, chunk): q0 = s bytes of i 0/1, q1 = s bytes of
    i 2/3 (byte 8*(i&1) + e), q2 = code nibbles (byte 4i + (e&3), nibble e>>2); high byte = sign<<7 | (code&7)+Q,
  * the kernel's epilogue patch: CTA (tile, rank) = group tile*S + rank, entries [off[nl], off[nl+1]) apply to output
    row tile*BN + nl, word = col << 16 | bf16 bits, value effective = decoded + (W - Wa).
It does not call _lskc_decode_mirror, _lsk_pack or _lskc_exc's internals for the decode.
"""
import importlib.util
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "dev", "r5"))
import mock_libs  # noqa: E402  (local only: flashinfer / sglang mocks)
import reference  # noqa: E402  (local tests only)

CAND = os.environ.get("R10_CAND", os.path.join(ROOT, "dev", "r10", "cand_r10_a.py"))


def load(path=CAND, force_coresident=False):
    mock_libs.install()
    spec = importlib.util.spec_from_file_location("cand", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod._set_smem_caps()
    mod.LSK_ONE_PER_SM = mod.WS_ONE_PER_SM
    real = mod._lsk_build()
    assert real is not None, mod._LSK_ERR
    if force_coresident:
        # the 70-SM local GPU cannot co-schedule every cluster of the S > 1 entries; the H200 can (judge log adopts
        # all 8). The filter is a speed heuristic, so bypass it for lskc only (plain lsk keeps the real answer).
        class _P:
            def __getattr__(self, name):
                return getattr(real, name)

            def lskc_occupancy(self, var, s, mins, cap):
                r = real.lskc_occupancy(var, s, mins, cap)
                return 10 ** 9 if r > 0 else r

        mod._LSK = _P()
    return mod


def bf16_bits(w):
    return w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF


def my_decode_planes(planes, q, n, k):
    """planes uint8 [N/16, K/64, 3, 32, 16] -> int32 BF16 bit patterns [N, K] (placeholders included)."""
    nb, nch = n // 16, k // 64
    assert planes.dtype == torch.uint8 and tuple(planes.shape) == (nb, nch, 3, 32, 16), (planes.dtype, planes.shape)
    P = planes.to(torch.int32)
    dev = P.device
    lane = torch.arange(32, device=dev)
    g, t = lane >> 2, lane & 3
    rb = torch.arange(nb, device=dev)
    ch = torch.arange(nch, device=dev)
    out = torch.full((n, k), -1, dtype=torch.int32, device=dev)
    for i in range(4):
        for e in range(8):
            low = P[:, :, i >> 1, :, 8 * (i & 1) + e]  # [nb, nch, 32]
            cb = P[:, :, 2, :, 4 * i + (e & 3)]
            code = (cb >> (4 * (e >> 2))) & 0xF
            hb = ((code >> 3) << 7) | ((code & 7) + q)
            bits = (hb << 8) | low
            row = rb[:, None, None] * 16 + (g + 8 * ((e >> 1) & 1))[None, None, :]  # [nb, 1, 32]
            col = ch[None, :, None] * 64 + (16 * t + 4 * i + 2 * (e >> 2) + (e & 1))[None, None, :]  # [1, nch, 32]
            rr = row.expand(nb, nch, 32)
            cc = col.expand(nb, nch, 32)
            out[rr.reshape(-1), cc.reshape(-1)] = bits.reshape(-1)
    return out


def my_apply_exc(dec, ent, off, cap, n, k, bn, s, q):
    """Apply the (row tile = bn, K split = s) exception lists the way the kernel does. Returns (effective bits [N, K],
    problems list, stats)."""
    probs = []
    nch = k // 64
    ng = (n // bn) * s
    assert ent.dtype == torch.int32 and off.dtype == torch.int32, (ent.dtype, off.dtype)
    if cap:
        assert tuple(ent.shape) == (ng, cap), (ent.shape, ng, cap)
    assert tuple(off.shape) == (ng, bn + 1)
    wa_bits = (2 * q) << 7
    offc = off.cpu().long()
    entc = ent.cpu().long() & 0xFFFFFFFF
    if bool((offc[:, 0] != 0).any()):
        probs.append("off[:,0] != 0")
    if bool((offc[:, 1:] < offc[:, :-1]).any()):
        probs.append("offsets not monotone")
    if bool((offc[:, bn] > max(cap, 0)).any()):
        probs.append("count > cap")
    grp = torch.arange(ng)
    tile, rank = grp // s, grp % s
    cnt = offc[:, bn]
    tot = int(cnt.sum())
    # flatten every live entry: group, local row, entry slot
    rows_l, cols_l, vals_l, grp_l = [], [], [], []
    if tot:
        gi = torch.repeat_interleave(grp, cnt)
        start = torch.cumsum(cnt, 0) - cnt
        slot = torch.arange(tot) - start[gi]
        # row of slot: the nl with off[nl] <= slot < off[nl+1]
        o = offc[gi]  # [tot, bn+1]
        nl = (o[:, 1:] <= slot[:, None]).sum(1)  # number of rows whose end <= slot
        word = entc[gi, slot]
        col = word >> 16
        val = word & 0xFFFF
        row = tile[gi] * bn + nl
        # K split: the kernel's CTA of rank r owns chunks [(r*nch)//s, ((r+1)*nch)//s)
        clo = (rank[gi] * nch) // s
        chi = ((rank[gi] + 1) * nch) // s
        chunk = col // 64
        if bool(((chunk < clo) | (chunk >= chi)).any()):
            probs.append(f"{int(((chunk < clo) | (chunk >= chi)).sum())} entries outside their CTA's K range")
        if bool((col >= k).any()):
            probs.append("col >= K")
        rows_l, cols_l, vals_l = row, col, val
    eff = dec.clone()
    if tot:
        r, c, v = rows_l.to(dec.device), cols_l.to(dec.device), vals_l.to(dec.device, torch.int32)
        lin = r * k + c
        if lin.unique().numel() != lin.numel():
            probs.append("a position is listed twice")
        ph = dec.view(-1)[lin]
        if bool((ph != wa_bits).any()):
            probs.append(f"{int((ph != wa_bits).sum())} listed positions do not decode to the Wa placeholder")
        eff.view(-1)[lin] = v
    return eff, probs, {"entries": tot, "cap": cap, "groups": ng}
