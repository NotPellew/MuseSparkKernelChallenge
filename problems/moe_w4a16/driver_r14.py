
# ----------------------------------------------------------------------------------------------- python driver
import hashlib
import math
import os
import statistics
import sys
import time
from typing import TypedDict

import torch

from nvfp4 import dequantize


class Weights(TypedDict):
    w13: torch.Tensor          # uint8 [256, 2I, H/2], gate rows [0, I) then up rows [I, 2I), packed E2M1
    w13_sf: torch.Tensor       # float8_e4m3fn [256, 2I, H/16]
    w13_gs: torch.Tensor       # float32 [256]
    w2: torch.Tensor           # uint8 [256, H, I/2]
    w2_sf: torch.Tensor        # float8_e4m3fn [256, H, I/16]
    w2_gs: torch.Tensor        # float32 [256]
    post_norm_w: torch.Tensor  # bfloat16 [H], the post-expert RMSNorm's weight (applied as 1 + w)


class Config(TypedDict):
    bs: int
    d_hidden: int
    d_expert: int
    n_experts: int
    local_start: int
    local_count: int
    top_k: int
    sharding: str


class Inputs(TypedDict):
    hidden_states: torch.Tensor  # bfloat16 [M, H]
    topk_ids: torch.Tensor       # int32 [M, 8]
    topk_weights: torch.Tensor   # float32 [M, 8]
    config: Config


HD = 4096
LOCAL0, NLOCAL = 0, 32          # the bank prepared (ep8 rank 0 after the busiest rotation), as in baseline.py
BS_CHUNK = 1024                 # larger batches run as independent 1024-token chunks
TUNE = False
TUNE_BUDGET_S = 170.0
TUNE_KEEP_DEFAULTS = False
# compiled-in optional kernel features (a frozen file turns off the ones its table never uses)
FEATURES = {"PF": 1, "EVF": 1, "W2PF": 1, "XPF": 1, "FUSE": 1, "TIM": 0}
VERBOSE = True

# (nw, ks, rb, nt8, dss, gated, minb, sfgen, adapt); minb sets the register cap (64K / (32 nw minb))
# Compiled set: every (kernel, shape) that made a top-7 list in C3's sweep (304f643c1aef4ac6), plus fallback3.
_K1_SHAPES = (  # (nw, ks, rb, nt8, dss, minb, adapt)
    (8, 1, 1, 2, 2, 2, 1), (8, 1, 1, 4, 1, 2, 1), (8, 1, 1, 1, 2, 2, 0), (8, 1, 2, 2, 1, 2, 1), (8, 1, 2, 4, 1, 1, 1),
    (8, 1, 2, 2, 1, 2, 0), (8, 2, 1, 4, 1, 2, 1), (8, 2, 1, 1, 1, 3, 0), (8, 2, 1, 1, 2, 2, 0), (8, 2, 2, 2, 1, 2, 0),
    (8, 4, 1, 1, 1, 3, 0), (8, 4, 1, 1, 2, 2, 0), (8, 8, 1, 1, 1, 3, 0), (4, 2, 1, 1, 1, 6, 0), (4, 2, 1, 1, 2, 4, 0),
    (4, 4, 1, 1, 1, 6, 0),
)
# cp.async shared-memory ring variants: dss = 16 + stages
_CPA_SHAPES = (
    (8, 4, 1, 1, 18, 3, 0), (8, 4, 1, 1, 20, 2, 0), (8, 2, 1, 1, 18, 3, 0), (8, 2, 1, 1, 20, 2, 0), (8, 1, 1, 1, 20, 2, 0),
    (8, 2, 1, 4, 18, 2, 1), (8, 1, 2, 4, 18, 1, 1), (8, 2, 2, 2, 18, 2, 0),
    # round 2b: deeper rings (8 stages), 4-warp CTAs, 8-way split
    (8, 2, 1, 1, 24, 2, 0), (8, 1, 1, 1, 24, 2, 0), (4, 4, 1, 1, 20, 4, 0), (4, 2, 1, 1, 24, 4, 0), (4, 2, 1, 1, 20, 4, 0),
    (8, 8, 1, 1, 18, 3, 0), (8, 2, 1, 2, 20, 2, 1), (8, 1, 1, 4, 20, 2, 1), (8, 2, 2, 2, 20, 2, 0),
)
_K1_SHAPES = _K1_SHAPES + _CPA_SHAPES
_K2_SHAPES = (
    (8, 1, 1, 2, 2, 2, 1), (8, 1, 1, 4, 1, 2, 1), (8, 1, 1, 1, 2, 2, 0), (8, 1, 2, 2, 1, 2, 1), (8, 1, 2, 4, 1, 1, 1),
    (8, 2, 1, 4, 1, 2, 1), (8, 2, 1, 1, 2, 2, 0), (8, 2, 1, 2, 2, 2, 0), (8, 2, 2, 2, 1, 2, 0), (8, 4, 1, 1, 1, 3, 0),
    (8, 4, 1, 1, 2, 2, 0), (8, 8, 1, 1, 1, 3, 0), (8, 8, 1, 1, 2, 2, 0), (4, 2, 1, 1, 2, 4, 0), (4, 4, 1, 1, 1, 6, 0),
    (4, 4, 1, 1, 2, 4, 0),
) + _CPA_SHAPES
# r10: K2 reads inter (K1's output) only after griddepcontrol.wait and never through ld.global.nc: the fallback and
# generic-scale K2 variants use flavor XLD2 (dss + 256 * xld; 1 = ld.global.cg, 2 = plain L1-cached ld.global)
XLD2 = 2
VARIANTS = []
for _gated, _shapes in ((1, _K1_SHAPES), (0, _K2_SHAPES)):
    for _nw, _ks, _rb, _nt8, _dss, _minb, _ad in _shapes:
        VARIANTS.append((_nw, _ks, _rb, _nt8, _dss, _gated, _minb, 0, _ad))
    VARIANTS.append((8, 2, 1, 2, 2 + (0 if _gated else 256 * XLD2), _gated, 2, 1, 0))   # generic-scale fallback variant


# single-kernel (cooperative, grid barriers) path for small batches: (nw, ks, dss, minb)
MVARIANTS = []
MEGA_MAX_BS = 64
XPF_DEFAULT = 0
XPF_SWEEP = (0, 1, 2)
_MOCC = {}


def _mid(nw, ks, dss, minb):
    return MVARIANTS.index((nw, ks, dss, minb))


def _vid(nw, ks, rb, nt8, dss, gated, sfgen=0, adapt=0, minb=None):
    for i, v in enumerate(VARIANTS):
        if v[:6] == (nw, ks, rb, nt8, dss, gated) and v[7] == sfgen and v[8] == adapt and (minb is None or v[6] == minb):
            return i
    raise KeyError((nw, ks, rb, nt8, dss, gated, sfgen, adapt, minb))


# defaults per bs bucket: (k1 (nw,ks,rb,nt8,dss,adapt,minb), c1, k2, c2, pdl, x1, x2, pf1, pf2, pm, ev1, ev2, w2kb, w2when)
# = the F1 frozen table (C3 304f643c1aef4ac6 winners), with every round-2 knob off
DEFAULTS = {
    1: ((8, 4, 1, 1, 2, 0, 2), 2, (8, 4, 1, 1, 1, 0, 3), 3, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0),
    8: ((8, 4, 1, 1, 1, 0, 3), 3, (8, 4, 1, 1, 1, 0, 3), 3, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0),
    16: ((8, 2, 1, 1, 2, 0, 2), 2, (8, 1, 1, 1, 2, 0, 2), 2, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0),
    32: ((8, 2, 1, 1, 1, 0, 3), 3, (8, 1, 1, 1, 2, 0, 2), 2, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0),
    128: ((8, 2, 1, 4, 1, 1, 2), 2, (8, 2, 1, 4, 1, 1, 2), 2, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0),
    256: ((8, 1, 2, 4, 1, 1, 1), 1, (8, 2, 2, 2, 1, 0, 2), 2, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0),
}
BUCKETS = tuple(sorted(DEFAULTS))

_EXT = None


def _log(*a):
    if VERBOSE:
        print(*a, flush=True)


def _build_ext():
    global _EXT
    if _EXT is not None:
        return _EXT
    from torch.utils.cpp_extension import load_inline

    if os.environ.get("MOE_ARCH"):  # compile-only checks without touching the GPU
        major, minor = (int(c) for c in os.environ["MOE_ARCH"].split("."))
    else:
        major, minor = torch.cuda.get_device_capability()
    arch = f"{major}{minor}"
    src = build_source(VARIANTS, MVARIANTS, FEATURES)
    h = hashlib.sha1((src + arch).encode()).hexdigest()[:12]
    saved_arch = os.environ.get("TORCH_CUDA_ARCH_LIST")
    os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"
    import tempfile
    bdir = os.path.join(tempfile.gettempdir(), f"moe_w4a16_{h}")
    os.makedirs(bdir, exist_ok=True)
    t0 = time.time()
    _EXT = load_inline(
        name=f"moe_w4a16_{h}",
        build_directory=bdir,
        cpp_sources="",
        cuda_sources=src + "\nPYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {\n" + PYBIND + "\n}\n",
        extra_cuda_cflags=["-O3", "-std=c++20", f"-gencode=arch=compute_{arch},code=sm_{arch}",
                           "--expt-relaxed-constexpr", "-lineinfo"],
        extra_cflags=["-O3"],
        verbose=False,
    )
    if saved_arch is None:
        os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
    else:
        os.environ["TORCH_CUDA_ARCH_LIST"] = saved_arch
    _log(f"[build] {time.time() - t0:.1f}s arch=sm_{arch} variants={len(VARIANTS)}")
    return _EXT


# --------------------------------------------------------------------------------------------- repacking
# Layout L11: output o (0..3: a0,a1,a2,a3), half (lo/hi bf16), code bit b (0 m, 1 e0, 2 e1, 3 sign) -> word bit.
_TGT = (6, 7, 8, 15)
POS = [[[0] * 4 for _ in range(2)] for _ in range(4)]
for _h in range(2):
    for _b in range(4):
        t = _TGT[_b] + 16 * _h
        POS[0][_h][_b] = t
        POS[1][_h][_b] = t - 3
        POS[2][_h][_b] = (t - 6) if _b < 3 else (t - 1)
        POS[3][_h][_b] = (t + 3) if _b < 3 else (t - 2)
assert sorted(p for o in POS for h in o for p in h) == list(range(32))


def _row_order(rows, gated, device):
    if not gated:
        return torch.arange(rows, device=device)
    i = rows // 2
    rb = torch.arange(rows // 16, device=device).view(-1, 1)
    m = torch.arange(16, device=device).view(1, -1)
    return torch.where(m < 8, rb * 8 + m, i + rb * 8 + (m - 8)).reshape(-1)


def _repack_one(w, sf, gated):
    """w uint8 [R, K/2] (two E2M1 per byte, low nibble first), sf e4m3 [R, K/16] -> (codes int32 [nrb,64,32,4],
    scales uint8 [nrb,16,16,16]). Lossless; codes of groups whose scale is 0 are zeroed (their values are 0)."""
    R, K2 = w.shape
    K = K2 * 2
    assert K == HD
    dev = w.device
    order = _row_order(R, gated, dev)
    w = w[order]
    sfb = sf.view(torch.uint8)[order]
    codes = torch.stack((w & 0xF, w >> 4), dim=-1).reshape(R, K)
    codes = codes * (sfb != 0).repeat_interleave(16, dim=1).to(torch.uint8)
    nrb = R // 16
    c = codes.view(nrb, 2, 8, 64, 2, 4, 2, 4)            # rb, h', g, q, c', tig, j, i
    c = c.permute(0, 3, 2, 5, 4, 6, 1, 7).reshape(nrb, 64, 32, 4, 8).to(torch.int64)  # (..., (h', i))
    word = torch.zeros((nrb, 64, 32, 4), dtype=torch.int64, device=dev)
    for hp in range(2):
        for i in range(4):
            o = 2 * (i >> 1) + hp
            half = i & 1
            code = c[..., hp * 4 + i]
            for b in range(4):
                word |= ((code >> b) & 1) << POS[o][half][b]
    word = torch.where(word >= 2**31, word - 2**32, word).to(torch.int32).contiguous()
    s = sfb.view(nrb, 2, 8, 16, 8, 2).permute(0, 3, 2, 5, 4, 1).contiguous()   # rb, qq, g, t2, c'', h'
    return word, s


def _repack(weights, start, count):
    out = {}
    for name, gated in (("w13", True), ("w2", False)):
        q_l, s_l = [], []
        for e in range(start, start + count):
            q, s = _repack_one(weights[name][e], weights[name + "_sf"][e], gated)
            q_l.append(q)
            s_l.append(s)
        out[name + "_q"] = torch.stack(q_l).contiguous()
        out[name + "_s"] = torch.stack(s_l).contiguous()
        out[name + "_nrb"] = q_l[0].shape[0]
        out[name + "_gs"] = (weights[name + "_gs"][start:start + count].float() * 256.0).contiguous()
        del q_l, s_l
    sfu = torch.cat([weights[n + "_sf"][start:start + count].view(torch.uint8).flatten() for n in ("w13", "w2")])
    # fast scale path: every scale byte is 0 or a positive normal E4M3 (exponent field 1..15, not NaN)
    exp = (sfu >> 3) & 0xF
    ok = ((sfu == 0) | ((sfu < 0x80) & (exp > 0) & (sfu != 0x7F))).all()
    out["sf_fast"] = bool(ok)
    return out


def _il_copy(q, sc):
    """r14 IL layout (lossless permutation of the packed codes/scales): codes [E][nrb][64][32][4] int32 ->
    [E][nrb/8][16 super-steps][8 rb][4 k64][32][4]; scales [E][nrb][16][256 B] -> [E][nrb/8][16][8][256 B]."""
    E, nrb = q.shape[0], q.shape[1]
    qi = q.view(E, nrb // 8, 8, 16, 4 * 32 * 4).permute(0, 1, 3, 2, 4).contiguous()
    si = sc.view(E, nrb // 8, 8, 16, 256).permute(0, 1, 3, 2, 4).contiguous()
    return qi, si


def _il2_copy(q, sc):
    """r14 IL2: codes and scales of each (expert, 8-row-block group, super-step) in one 18 KB block
    [8 x 2 KB codes][8 x 256 B scales] (lossless permutation; int32 view)."""
    E, nrb = q.shape[0], q.shape[1]
    qi = q.view(E, nrb // 8, 8, 16, 512).permute(0, 1, 3, 2, 4)                           # int32 words
    si = sc.view(E, nrb // 8, 8, 16, 256).permute(0, 1, 3, 2, 4).contiguous().view(torch.int32)   # 64 words
    blk = torch.cat((qi.reshape(E, nrb // 8, 16, 8 * 512), si.reshape(E, nrb // 8, 16, 8 * 64)), dim=-1).contiguous()
    return blk, blk.view(-1)[4096:]   # scales start 16 KB into the first block (16 B aligned)


def _is_il(vi):
    return (VARIANTS[vi][4] // 262144) % 2 == 1


def _is_il2(vi):
    return (VARIANTS[vi][4] // 524288) % 2 == 1


# --------------------------------------------------------------------------------------------- launching
_NSM = None
_OCC = {}


def _num_sms():
    global _NSM
    if _NSM is None:
        _NSM = torch.cuda.get_device_properties(0).multi_processor_count
    return _NSM


_SMEM_MAX = None


def _smem_ok(vi, bs):
    return _EXT.variant_smem(vi, bs) <= _SMEM_MAX


def _init_occupancy():
    """Per variant: opt in to the shared memory the largest chunk needs (capped at the device limit; a variant
    whose need exceeds it at some bs is replaced by fallback3 at that bs, see _fused)."""
    global _SMEM_MAX
    ext = _EXT
    _SMEM_MAX = int(getattr(torch.cuda.get_device_properties(0), "shared_memory_per_block_optin", 227 * 1024))
    for i in range(len(VARIANTS)):
        sm = ext.variant_smem(i, BS_CHUNK)
        if sm > 48 * 1024:
            ext.set_max_smem(i, min(sm, _SMEM_MAX))
        _OCC[i] = max(1, ext.max_blocks_per_sm(i, BS_CHUNK)) if sm <= _SMEM_MAX else 1


def _init_mega_occupancy():
    for i in range(len(MVARIANTS)):
        _MOCC[i] = max(0, _EXT.mega_max_blocks(i, MEGA_MAX_BS))


_OCCB = {}


def _occ(vi, bs):
    """CTAs/SM of variant vi at batch size bs (shared memory grows with bs); host query, cached per (vi, bs)."""
    k = (vi, bs)
    if k not in _OCCB:
        _OCCB[k] = max(1, _EXT.max_blocks_per_sm(vi, bs))
    return _OCCB[k]


def _grid(vi, bs, cps):
    return _num_sms() * max(1, min(cps, _occ(vi, bs)))


def _pick(state, bs):
    table = state["table"]
    b = min(BUCKETS, key=lambda c: (abs(math.log(c) - math.log(max(bs, 1))), c))
    return table[b]


KNOBS0 = (0, 0, 0, 0, 0, 0, 0, 0, 0, 0)   # x1, x2, pf1, pf2, pm, ev1, ev2, w2kb, w2when, fz
NKN = len(KNOBS0)


def _knobs(choice):
    k = tuple(choice[5:]) + KNOBS0[len(choice) - 5:]
    return k[:NKN]


def _with_fz(choice, fz):
    return tuple(choice[:5]) + _knobs(choice)[:NKN - 1] + (fz,)


def _gemm1(state, vi, grid, ids, x, inter, lstart, lcount, pdl, xpf, pfd, pfm, evf, w2kb, w2when, fz=0, cnt=None):
    z = state["zrow"]
    il = "j" if _is_il2(vi) else "i" if _is_il(vi) else ""
    _EXT.gemm(vi, grid, ids, state["w13_q" + il], state["w13_s" + il], state["w13_gs"], x, inter, z, lstart, lcount,
              state["w13_nrb"], pdl, xpf, pfd, pfm, evf, state["w2_q"], state["w2_s"], state["w2_nrb"], w2kb, w2when,
              fz, cnt if fz else z, z, z, z)


def _gemm2(state, vi, grid, ids, inter, y, lstart, lcount, pdl, xpf, pfd, pfm, evf, fz=0, cnt=None, topw=None, out=None):
    z = state["zrow"]
    il = "j" if _is_il2(vi) else "i" if _is_il(vi) else ""
    _EXT.gemm(vi, grid, ids, state["w2_q" + il], state["w2_s" + il], state["w2_gs"], inter, y, z, lstart, lcount,
              state["w2_nrb"], pdl, xpf, pfd, pfm, evf, state["w2_q"], state["w2_s"], state["w2_nrb"], 0, 0,
              fz, cnt if fz else z, topw if fz else z, state["norm_w"] if fz else z, out if fz else z)


def _fused(x, ids, topw, state, choice, lstart, lcount):
    ext = _EXT
    bs = x.shape[0]
    v1, c1, v2, c2, pdl = choice[:5]
    x1, x2, pf1, pf2, pm, ev1, ev2, w2kb, w2when, fz = _knobs(choice)
    if v1 < 0:   # no single-kernel path in this build: use the 3-kernel default
        v1, c1, v2, c2, pdl = state["fallback3"][:5]
        x1, x2, pf1, pf2, pm, ev1, ev2, w2kb, w2when, fz = KNOBS0
    if not state["sf_fast"]:
        v1, v2 = state["sfgen_ids"]
    if fz and not state.get("fz_ok", False):
        fz = 0
    if not (_smem_ok(v1, bs) and _smem_ok(v2, bs)):   # shape-only: this variant cannot run at this bs here
        v1, c1, v2, c2 = state["fallback3"][:4]
    inter = torch.empty((bs * 8, HD), dtype=torch.bfloat16, device=x.device)
    y = torch.empty((bs * 8, HD), dtype=torch.float32, device=x.device)
    out = torch.empty((bs, HD), dtype=torch.bfloat16, device=x.device)
    if fz:   # combine folded into K2 (K1 zeroes the per-token arrival counters)
        cnt = torch.empty((bs,), dtype=torch.int32, device=x.device)
        _gemm1(state, v1, _grid(v1, bs, c1), ids, x, inter, lstart, lcount, False, x1, pf1, pm, ev1, w2kb, w2when, 1, cnt)
        _gemm2(state, v2, _grid(v2, bs, c2), ids, inter, y, lstart, lcount, bool(pdl), x2, pf2, pm, ev2, 1, cnt, topw, out)
        return out
    _gemm1(state, v1, _grid(v1, bs, c1), ids, x, inter, lstart, lcount, False, x1, pf1, pm, ev1, w2kb, w2when)
    _gemm2(state, v2, _grid(v2, bs, c2), ids, inter, y, lstart, lcount, bool(pdl), x2, pf2, pm, ev2)
    ext.combine(ids, topw, y, state["norm_w"], out, lstart, lcount, bool(pdl))
    return out


# --------------------------------------------------------------------------------------------- fallbacks
def _torch_path(data, weights):
    """Correct and slow: per routed local expert, fp32 dequant."""
    cfg = data["config"]
    x = data["hidden_states"].float()
    ids = data["topk_ids"].long()
    out = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
    lo, cnt = cfg["local_start"], cfg["local_count"]
    d = cfg["d_expert"]
    w = weights["post_norm_w"].float() + 1.0
    for e in range(lo, lo + cnt):
        mask = ids == e
        g = (data["topk_weights"] * mask).sum(-1)
        sel = mask.any(-1)
        h = x @ dequantize(weights["w13"][e], weights["w13_sf"][e], weights["w13_gs"][e]).T
        inter = (torch.nn.functional.silu(h[:, :d]) * h[:, d:]).to(torch.bfloat16).float()
        yv = (inter @ dequantize(weights["w2"][e], weights["w2_sf"][e], weights["w2_gs"][e]).T) * w
        yv = yv * torch.rsqrt(yv.pow(2).mean(-1, keepdim=True) + 1e-8)
        out += (g * sel)[:, None] * yv
    return out.to(torch.bfloat16)


def _sgl_prepare(weights):
    """SGLang's own Marlin MoE path (as baseline.py), used only if the fused CUDA path is unavailable."""
    import types
    from sglang.srt.layers.quantization.marlin_utils import marlin_make_workspace
    from sglang.srt.layers.quantization.marlin_utils_fp4 import prepare_moe_nvfp4_layer_for_marlin
    dev = weights["w13"].device
    sl = slice(LOCAL0, LOCAL0 + NLOCAL)
    layer = types.SimpleNamespace(
        quant_config=types.SimpleNamespace(group_size=16), moe_runner_config=types.SimpleNamespace(is_gated=True),
        intermediate_size_per_partition=weights["w13"].shape[1] // 2, params_dtype=torch.bfloat16,
        w13_weight=weights["w13"][sl].contiguous(), w2_weight=weights["w2"][sl].contiguous(),
        w13_weight_scale=weights["w13_sf"][sl].contiguous(), w2_weight_scale=weights["w2_sf"][sl].contiguous(),
        w13_weight_scale_2=weights["w13_gs"][sl].contiguous(), w2_weight_scale_2=weights["w2_gs"][sl].contiguous())
    prepare_moe_nvfp4_layer_for_marlin(layer)
    emap = torch.full((256,), -1, dtype=torch.int32, device=dev)
    emap[sl] = torch.arange(NLOCAL, dtype=torch.int32, device=dev)
    return {"w13": layer.w13_weight.data, "w13_s": layer.w13_weight_scale.data, "w13_gs": layer.w13_weight_scale_2.data,
            "w2": layer.w2_weight.data, "w2_s": layer.w2_weight_scale.data, "w2_gs": layer.w2_weight_scale_2.data,
            "emap": emap, "size_n": layer.intermediate_size_per_partition,
            "ws": marlin_make_workspace(dev, max_blocks_per_sm=4),
            "norm_w": (weights["post_norm_w"].float() + 1.0).to(torch.bfloat16)}


def _sgl_kernel(data, st):
    from sgl_kernel.scalar_type import scalar_types
    from sglang.kernels.ops.activation.activation import silu_and_mul
    from sglang.kernels.ops.moe.moe_wna16_marlin import moe_wna16_marlin_gemm
    from sglang.kernels.ops.muse_spark_v12.fused_post_expert_norm_weighted_sum_triton import (
        fused_post_expert_norm_weighted_sum)
    from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size
    x = data["hidden_states"].contiguous()
    m, k = x.shape
    n = st["size_n"]
    lids = st["emap"][data["topk_ids"].to(torch.int32)].contiguous()
    tw = data["topk_weights"].to(torch.float32).contiguous()
    for bm in (8, 16, 32, 48, 64):
        if m * 8 / NLOCAL / bm < 0.9:
            break
    sid, bexp, npad = moe_align_block_size(lids, bm, 256)
    c2 = torch.empty((m * 8, n), device=x.device, dtype=x.dtype)
    c13 = torch.empty((m * 8 * max(2 * n, k),), device=x.device, dtype=x.dtype)
    c1 = c13[: m * 8 * 2 * n].view(-1, 2 * n)
    c3 = c13[: m * 8 * k].view(-1, k)
    common = dict(moe_block_size=bm, mul_topk_weights=False, is_ep=True, b_q_type=scalar_types.float4_e2m1f,
                  is_k_full=True, use_atomic_add=False, use_fp32_reduce=True, is_zp_float=False)
    c1 = moe_wna16_marlin_gemm(x, c1, st["w13"], None, st["w13_s"], st["w13_gs"], None, None, None, st["ws"],
                               sid, bexp, npad, tw, top_k=8, size_m=m, size_n=2 * n, size_k=k, **common)
    silu_and_mul(c1.view(-1, 2 * n), c2, expert_ids=lids.view(-1), expert_step=1)
    y = moe_wna16_marlin_gemm(c2, c3, st["w2"], None, st["w2_s"], st["w2_gs"], None, None, None, st["ws"],
                              sid, bexp, npad, tw, top_k=1, size_m=m * 8, size_n=k, size_k=n, **common).view(m, 8, k)
    return fused_post_expert_norm_weighted_sum(y, tw, norm_weight=st["norm_w"], eps=1e-8, weight_first=True,
                                               slot_expert_ids=lids)


# --------------------------------------------------------------------------------------------- synthetic routing
def _synth(bs, seed, dist="normal", device="cuda"):
    """Router-like synthetic inputs (uniform scores plus heavy-tailed expert popularity), rotated so experts
    0-31 are the busiest 32-expert group, as the judge's ep8 loads are."""
    gen = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((bs, HD), generator=gen, device=device).to(torch.bfloat16)
    scores = torch.rand((bs, 256), generator=gen, device=device)
    if dist == "normal":
        z = torch.randn((256,), generator=gen, device=device)
        u = torch.rand((256,), generator=gen, device=device).clamp(min=1e-12)
        scores = scores + 0.03 * z / (-u.log()).sqrt()
    else:
        scores = scores + torch.rand((256,), generator=gen, device=device).pow(6) * 4
    r = scores.topk(8, dim=-1)
    ids = r.indices
    pairs = torch.bincount((ids // 32).flatten(), minlength=8)
    ids = (ids - 32 * pairs.argmax()) % 256
    w = (r.values / r.values.sum(-1, keepdim=True)).float()
    cfg = {"bs": bs, "d_hidden": HD, "d_expert": HD, "n_experts": 256, "local_start": 0, "local_count": 32,
           "top_k": 8, "sharding": "ep8"}
    return {"hidden_states": x, "topk_ids": ids.to(torch.int32).contiguous(), "topk_weights": w.contiguous(),
            "config": cfg}


def _ref_out(data, weights):
    return _torch_path(data, weights).float()


def _rel(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm().clamp(min=1e-12))


# --------------------------------------------------------------------------------------------- timing (prepare only)
def _graph_time(fn, flush, reps=15):
    try:
        return _graph_time_raw(fn, flush, reps)
    except Exception as e:  # noqa: BLE001
        _log(f"[tune] candidate failed: {type(e).__name__}: {str(e)[:120]}")
        torch.cuda.synchronize()
        return float("inf")


def _graph_time_raw(fn, flush, reps=15):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn()
        fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(reps)]
    for a, b in ev:
        flush.add_(1.0)
        a.record()
        g.replay()
        b.record()
    torch.cuda.synchronize()
    ts = sorted(a.elapsed_time(b) * 1e3 for a, b in ev)
    del g
    return ts[len(ts) // 2]


# --------------------------------------------------------------------------------------------- API
def prepare(weights):
    dev = weights["w13"].device
    state = {"weights": weights, "mode": "torch", "table": {}}
    state["norm_w"] = weights["post_norm_w"].to(torch.bfloat16).contiguous()  # BF16 as given; kernels add the 1 in FP32
    state["zrow"] = torch.zeros(HD, dtype=torch.bfloat16, device=dev)
    state["bar"] = torch.zeros(2, dtype=torch.int32, device=dev)
    t0 = time.time()
    try:
        _build_ext()
        _num_sms()
        _init_occupancy()
        _init_mega_occupancy()
        state.update(_repack(weights, LOCAL0, NLOCAL))
        if any(_is_il(i) for i in range(len(VARIANTS))):   # r14 IL variants read the interleaved copy
            for n in ("w13", "w2"):
                state[n + "_qi"], state[n + "_si"] = _il_copy(state[n + "_q"], state[n + "_s"])
        if any(_is_il2(i) for i in range(len(VARIANTS))):   # r14 IL2: codes + scales interleaved per super-step
            for n in ("w13", "w2"):
                state[n + "_qj"], state[n + "_sj"] = _il2_copy(state[n + "_q"], state[n + "_s"])
        state["sfgen_ids"] = (_vid(8, 2, 1, 2, 2, 1, 1, 0), _vid(8, 2, 1, 2, 2 + 256 * XLD2, 0, 1, 0))
        state["fallback3"] = (_vid(8, 4, 1, 1, 1, 1, 0, 0, 3), 3, _vid(8, 4, 1, 1, 1 + 256 * XLD2, 0, 0, 0, 3), 3, 1) + KNOBS0
        def _entry(k1, c1, k2, c2, pdl, *kn):
            kn = tuple(kn) + KNOBS0[len(kn):]
            return (_vid(*k1[:5], 1, 0, *k1[5:]), c1, _vid(*k2[:5], 0, 0, *k2[5:]), c2, pdl) + kn[:NKN]
        state["table"] = {b: _entry(*v) for b, v in DEFAULTS.items()}
        regs = []
        for i in range(len(VARIANTS)):
            info = _EXT.variant_info(i)
            regs.append(f"{'K1' if VARIANTS[i][5] else 'K2'}{_fmt_v(i)}{'g' if VARIANTS[i][7] else ''}:"
                        f"{info[9]}r{info[10]}L{_OCC[i]}o")
        _log("[regs] " + " ".join(regs))
        # self-test against an fp32 torch path on synthetic routings (3-kernel path, then the single-kernel path)
        worst = 0.0
        state["mega_ok"] = False
        tests = ((1, "normal"), (5, "normal"), (16, "normal"), (40, "normal"), (128, "skewed"), (257, "normal"))
        tests = tests + tuple((b - 23, "normal") for b in BUCKETS if b > 256)   # every large bucket
        refs = []
        for bs, dist in tests:
            d = _synth(bs, 1000 + bs, dist, dev)
            ref = _ref_out(d, weights)
            refs.append((d, ref))
            ch = _pick(state, bs)
            if ch[0] < 0:
                ch = state["fallback3"]
            got = _fused(d["hidden_states"], d["topk_ids"], d["topk_weights"], state, _with_fz(ch, 0), 0, 32)
            torch.cuda.synchronize()
            err = _rel(got, ref)
            if (not (err < 1e-2) or not torch.isfinite(got).all()) and ch[:4] != state["fallback3"][:4]:
                # r8: a failing bucket choice falls back to the 3-kernel default config for that bucket only
                b = min(BUCKETS, key=lambda c: (abs(math.log(c) - math.log(max(bs, 1))), c))
                _log(f"[prepare] WARNING self-test failed bs={bs} {dist} with bucket {b}'s choice (rel err {err:.3e}); "
                     f"bucket {b} -> fallback3")
                state["table"][b] = state["fallback3"]
                ch = state["fallback3"]
                got = _fused(d["hidden_states"], d["topk_ids"], d["topk_weights"], state, _with_fz(ch, 0), 0, 32)
                torch.cuda.synchronize()
                err = _rel(got, ref)
            worst = max(worst, err)
            if not (err < 1e-2) or not torch.isfinite(got).all():
                raise RuntimeError(f"self-test failed bs={bs} {dist}: rel err {err:.3e}")
        # combine folded into K2: its own self-test; on failure every choice runs the separate combine kernel
        state["fz_ok"] = bool(FEATURES.get("FUSE", 1))
        try:
            if not state["fz_ok"]:
                raise RuntimeError("compiled out")
            fworst = 0.0
            for (d, ref) in refs:
                bs = d["hidden_states"].shape[0]
                ch = _pick(state, bs)
                if ch[0] < 0:
                    ch = state["fallback3"]
                for chx in (_with_fz(ch, 1), _with_fz(state["fallback3"], 1)):
                    got = _fused(d["hidden_states"], d["topk_ids"], d["topk_weights"], state, chx, 0, 32)
                    torch.cuda.synchronize()
                    err = _rel(got, ref)
                    fworst = max(fworst, err)
                    if not (err < 1e-2) or not torch.isfinite(got).all():
                        raise RuntimeError(f"fused-combine self-test failed bs={bs}: rel err {err:.3e}")
            _log(f"[prepare] fused combine ok, worst rel err {fworst:.2e}")
        except Exception as e:  # noqa: BLE001
            state["fz_ok"] = False
            _log(f"[prepare] fused combine disabled: {type(e).__name__}: {str(e)[:300]}")
            torch.cuda.synchronize()
        if MVARIANTS and state["sf_fast"]:
            try:
                state["mega_ok"] = True
                mworst = 0.0
                for (d, ref) in refs:
                    if d["hidden_states"].shape[0] > MEGA_MAX_BS:
                        continue
                    for mi in range(len(MVARIANTS)):
                        for coop in (1, 0):
                            got = _fused(d["hidden_states"], d["topk_ids"], d["topk_weights"], state,
                                         (-1 - mi, 2, -1, 0, coop, 1, 1), 0, 32)
                            torch.cuda.synchronize()
                            err = _rel(got, ref)
                            mworst = max(mworst, err)
                            if not (err < 1e-2) or not torch.isfinite(got).all():
                                raise RuntimeError(f"mega self-test failed {MVARIANTS[mi]} coop={coop}: {err:.3e}")
                _log(f"[prepare] single-kernel path ok, worst rel err {mworst:.2e}")
            except Exception as e:  # noqa: BLE001
                state["mega_ok"] = False
                _log(f"[prepare] single-kernel path disabled: {type(e).__name__}: {str(e)[:300]}")
        state["mode"] = "fused"
        _log(f"[prepare] fused path ok, self-test worst rel err {worst:.2e}, sf_fast={state['sf_fast']}, "
             f"{time.time() - t0:.1f}s")
        if TUNE:
            try:
                _tuned = _tune(state, weights)
                state["tuned"] = _tuned
                if not TUNE_KEEP_DEFAULTS:   # lab checks: print the sweep, time the frozen DEFAULTS
                    state["table"] = _tuned
            except Exception as e:  # noqa: BLE001
                _log(f"[tune] failed, keeping the default table: {type(e).__name__}: {str(e)[:200]}")
                torch.cuda.synchronize()
        _validate_table(state, weights)
        # occupancy (grid size) of every variant the table can launch, for every bs a chunk can have: no host
        # occupancy query is left for kernel_fn
        used = {state["fallback3"][0], state["fallback3"][2]} | set(state["sfgen_ids"])
        for ch in state["table"].values():
            used |= {ch[0], ch[2]}
        for vi in used:
            if vi >= 0:
                for b in range(1, BS_CHUNK + 1):
                    _occ(vi, b)
    except Exception as e:  # noqa: BLE001
        msg = str(e)
        i = msg.find("error")
        _log(f"[prepare] fused path unavailable ({type(e).__name__}): {msg[:400]} ... {msg[max(0, i - 200):i + 1200]}")
        state["mode"] = "torch"
        try:
            state["sgl"] = _sgl_prepare(weights)
            state["mode"] = "sgl"
            _log("[prepare] using SGLang Marlin fallback")
        except Exception as e2:  # noqa: BLE001
            _log(f"[prepare] SGLang fallback unavailable ({type(e2).__name__}: {str(e2)[:200]}); torch path")
    return state


def _validate_table(state, weights):
    """Every bucket's choice must capture into a CUDA graph and replay to the eager result; else fall back."""
    dev = weights["w13"].device
    for b, ch in list(state["table"].items()):
        d = _synth(b, 777 + b, "normal", dev)
        run = lambda c=ch: _fused(d["hidden_states"], d["topk_ids"], d["topk_weights"], state, c, 0, 32)
        try:
            ref = run().float()
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                run()
            torch.cuda.current_stream().wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                o = run()
            g.replay()
            g.replay()
            torch.cuda.synchronize()
            err = _rel(o, ref)
            if not err < 1e-3:
                raise RuntimeError(f"graph replay differs: {err:.2e}")
            del g
        except Exception as e:  # noqa: BLE001
            _log(f"[prepare] bucket {b} choice failed under graph capture ({type(e).__name__}: {str(e)[:150]}); "
                 f"using the 3-kernel fallback config")
            torch.cuda.synchronize()
            state["table"][b] = state["fallback3"]


def kernel_fn(data, state):
    cfg = data["config"]
    x = data["hidden_states"]
    lstart, lcount = cfg["local_start"], cfg["local_count"]
    ok = (state["mode"] == "fused" and lstart == LOCAL0 and 0 < lcount <= NLOCAL and x.shape[-1] == HD
          and cfg["d_expert"] == HD and data["topk_ids"].shape[-1] == 8)
    if not ok:
        if state["mode"] == "sgl" and lstart == LOCAL0 and lcount == NLOCAL:
            return _sgl_kernel(data, state["sgl"])
        return _torch_path(data, state["weights"])
    x = x.contiguous()
    ids = data["topk_ids"].to(torch.int32).contiguous()
    topw = data["topk_weights"].to(torch.float32).contiguous()
    bs = x.shape[0]
    if bs <= BS_CHUNK:
        return _fused(x, ids, topw, state, _pick(state, bs), lstart, lcount)
    outs = []
    for i in range(0, bs, BS_CHUNK):
        j = min(bs, i + BS_CHUNK)
        outs.append(_fused(x[i:j], ids[i:j], topw[i:j], state, _pick(state, j - i), lstart, lcount))
    return torch.cat(outs, 0)


EXP_BYTES = {"w13": 2 * HD * HD * (0.5 + 1 / 16), "w2": HD * HD * (0.5 + 1 / 16)}
TUNE_SEEDS = (11, 22, 33)
# per bs: top-4 distinct (variant (nw,ks,rb,nt8,dss,adapt,minb), ctas/SM) of C3's sweep (304f643c1aef4ac6), K1 and K2
C3_TOP = {
    1: ([((8, 4, 1, 1, 2, 0, 2), 2), ((8, 2, 1, 1, 2, 0, 2), 2), ((8, 4, 1, 1, 1, 0, 3), 2), ((8, 8, 1, 1, 1, 0, 3), 3)],
        [((8, 4, 1, 1, 2, 0, 2), 2), ((8, 4, 1, 1, 1, 0, 3), 3), ((8, 8, 1, 1, 2, 0, 2), 2), ((8, 8, 1, 1, 1, 0, 3), 3)]),
    8: ([((8, 4, 1, 1, 1, 0, 3), 3), ((8, 2, 1, 1, 2, 0, 2), 2), ((4, 2, 1, 1, 2, 0, 4), 4), ((4, 4, 1, 1, 1, 0, 6), 6)],
        [((8, 4, 1, 1, 2, 0, 2), 2), ((8, 4, 1, 1, 1, 0, 3), 3), ((8, 8, 1, 1, 1, 0, 3), 3)]),
    16: ([((8, 2, 1, 1, 2, 0, 2), 2), ((8, 4, 1, 1, 1, 0, 3), 3), ((8, 1, 1, 1, 2, 0, 2), 2), ((4, 2, 1, 1, 2, 0, 4), 4)],
         [((8, 1, 1, 1, 2, 0, 2), 2), ((8, 2, 1, 1, 2, 0, 2), 2), ((4, 2, 1, 1, 2, 0, 4), 4), ((8, 4, 1, 1, 2, 0, 2), 2)]),
    32: ([((8, 2, 1, 1, 1, 0, 3), 3), ((8, 1, 1, 1, 2, 0, 2), 2), ((8, 2, 1, 1, 2, 0, 2), 2), ((4, 2, 1, 1, 1, 0, 6), 6)],
         [((8, 1, 1, 1, 2, 0, 2), 2), ((8, 2, 1, 1, 2, 0, 2), 2), ((4, 2, 1, 1, 2, 0, 4), 4), ((8, 4, 1, 1, 1, 0, 3), 3)]),
    128: ([((8, 1, 1, 4, 1, 1, 2), 2), ((8, 2, 1, 4, 1, 1, 2), 2), ((8, 1, 2, 2, 1, 1, 2), 2), ((8, 1, 2, 4, 1, 1, 1), 1)],
          [((8, 2, 1, 4, 1, 1, 2), 2), ((8, 1, 1, 1, 2, 0, 2), 2), ((8, 1, 2, 2, 1, 1, 2), 2), ((8, 1, 1, 2, 2, 1, 2), 2)]),
    256: ([((8, 1, 2, 4, 1, 1, 1), 1), ((8, 2, 2, 2, 1, 0, 2), 2), ((8, 1, 2, 2, 1, 1, 2), 2), ((8, 1, 2, 2, 1, 0, 2), 2)],
          [((8, 1, 2, 4, 1, 1, 1), 1), ((8, 2, 2, 2, 1, 0, 2), 2), ((8, 2, 1, 4, 1, 1, 2), 2), ((8, 2, 1, 2, 2, 0, 2), 2)]),
}
# round 2b sweep (C7): per bs, the register-ring baselines (C3 winners) and compact cp.async-ring (CPA) candidates
R5_CANDS = {
    1: [((8, 4, 1, 1, 2, 0, 2), 2), ((8, 4, 1, 1, 1, 0, 3), 3), ((8, 4, 1, 1, 20, 0, 2), 2), ((8, 4, 1, 1, 18, 0, 3), 3),
        ((4, 4, 1, 1, 20, 0, 4), 5), ((4, 4, 1, 1, 20, 0, 4), 4), ((8, 8, 1, 1, 18, 0, 3), 3), ((8, 2, 1, 1, 20, 0, 2), 2)],
    8: [((8, 4, 1, 1, 1, 0, 3), 3), ((8, 4, 1, 1, 2, 0, 2), 2), ((8, 4, 1, 1, 20, 0, 2), 2), ((8, 4, 1, 1, 18, 0, 3), 3),
        ((4, 4, 1, 1, 20, 0, 4), 5), ((8, 2, 1, 1, 20, 0, 2), 2), ((4, 2, 1, 1, 24, 0, 4), 3)],
    16: [((8, 2, 1, 1, 2, 0, 2), 2), ((8, 1, 1, 1, 2, 0, 2), 2), ((8, 2, 1, 1, 20, 0, 2), 2), ((8, 1, 1, 1, 24, 0, 2), 1),
         ((4, 2, 1, 1, 24, 0, 4), 3), ((4, 2, 1, 1, 20, 0, 4), 5), ((8, 4, 1, 1, 20, 0, 2), 2)],
    32: [((8, 2, 1, 1, 1, 0, 3), 3), ((8, 1, 1, 1, 2, 0, 2), 2), ((8, 2, 1, 1, 20, 0, 2), 2), ((8, 1, 1, 1, 20, 0, 2), 2),
         ((8, 1, 1, 1, 24, 0, 2), 1), ((4, 2, 1, 1, 24, 0, 4), 3), ((4, 2, 1, 1, 20, 0, 4), 5), ((8, 2, 1, 1, 18, 0, 3), 3)],
    128: [((8, 2, 1, 4, 1, 1, 2), 2), ((8, 1, 1, 4, 1, 1, 2), 2), ((8, 2, 1, 4, 18, 1, 2), 2), ((8, 1, 1, 4, 20, 1, 2), 2),
          ((8, 2, 1, 2, 20, 1, 2), 2), ((8, 2, 2, 2, 20, 0, 2), 2), ((8, 2, 2, 2, 18, 0, 2), 2)],
    256: [((8, 1, 2, 4, 1, 1, 1), 1), ((8, 2, 2, 2, 1, 0, 2), 2), ((8, 1, 2, 4, 18, 1, 1), 1), ((8, 2, 2, 2, 20, 0, 2), 2),
          ((8, 2, 2, 2, 18, 0, 2), 2), ((8, 2, 1, 4, 18, 1, 2), 2), ((8, 1, 1, 4, 20, 1, 2), 2)],
}
for _b in R5_CANDS:
    C3_TOP[_b] = (R5_CANDS[_b], R5_CANDS[_b])
# knob sets (pfd, pm, ev): coarse screen of the variants, then the fine grid for the 2 best variants
KN_COARSE = ((0, 0, 0), (2, 1, 1), (4, 1, 1), (4, 0, 1))
KN_FINE = tuple((pf, pm, ev) for pf in (0, 1, 2, 4, 8, 16) for pm in ((0,) if pf == 0 else (0, 1)) for ev in (0, 1))
W2_OPTS = ((0, 0), (8192, 0), (16384, 0), (32768, 0), (49152, 0), (16384, 1), (32768, 1), (16384, 2), (32768, 2))


def _fmt_v(i):
    nw, ks, rb, nt8, dss, gt, minb, sfgen, ad = VARIANTS[i]
    xs = {1: "x2", 2: "x4", 3: "x1"}.get((dss // 64) % 4, "")   # r9: explicit x prefetch depth
    xs += {1: "cg", 2: "ca"}.get((dss // 256) % 4, "")        # r10: K2 inter-load flavor
    xs += {1: "xr", 2: "xs", 3: "xs3"}.get((dss // 1024) % 4, "")   # r11: x super-step ring (per warp / shared)
    xs += ("u2" if (dss // 8192) % 2 else "") + ("pw" if (dss // 16384) % 2 else "") + ("lh" if (dss // 32768) % 2 else "")   # r14
    d = dss % 64
    return f"{'w4' if nw == 4 else ''}k{ks}r{rb}{'a' if ad else 'n'}{nt8}{'d' if d < 16 else 's'}{d % 16}m{minb}{xs}"


def _fmt_k(vi, cps, kn):
    pf, pm, ev = kn
    return f"{_fmt_v(vi)}c{cps}" + (f"p{pf}{'b' if pm else 'l'}" if pf else "") + (f"e{ev}" if ev else "")


def _fmt_c(c):
    x1, x2, pf1, pf2, pm, ev1, ev2, w2kb, w2when, fz = _knobs(c)
    return (f"{_fmt_k(c[0], c[1], (pf1, pm, ev1))}+{_fmt_k(c[2], c[3], (pf2, pm, ev2))}"
            + (f"+w2:{w2kb // 1024}MB@{w2when}" if w2kb else "") + ("+F" if fz else ""))


def _tune(state, weights):
    t0 = time.time()
    dev = weights["w13"].device
    flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=dev)
    tiny = torch.zeros(1, device=dev)
    lines = [f"[cal] empty={_graph_time(lambda: tiny.add_(1), flush):.2f}"]
    table = dict(state["table"])
    for bs in BUCKETS:
        if time.time() - t0 > TUNE_BUDGET_S:
            lines.append(f"[tune] budget hit before bs{bs}")
            break
        datas = [_synth(bs, s * 1000 + bs, "normal", dev) for s in TUNE_SEEDS]
        nexp = []
        for d in datas:
            ids = d["topk_ids"]
            nexp.append(int(ids[(ids >= 0) & (ids < 32)].unique().numel()))
        bufs = []
        for d in datas:
            b = (torch.empty((bs * 8, HD), dtype=torch.bfloat16, device=dev),
                 torch.empty((bs * 8, HD), dtype=torch.float32, device=dev),
                 torch.empty((bs, HD), dtype=torch.bfloat16, device=dev))
            fb = state["fallback3"]
            _gemm1(state, fb[0], _grid(fb[0], bs, fb[1]), d["topk_ids"], d["hidden_states"], b[0], 0, 32, False,
                   0, 0, 0, 0, 0, 0)
            bufs.append(b)
        torch.cuda.synchronize()

        def t_k(gated, vi, cps, kn):
            pf, pm, ev = kn
            tsum = 0.0
            for d, b in zip(datas, bufs):
                if gated:
                    fn = lambda: _gemm1(state, vi, _grid(vi, bs, cps), d["topk_ids"], d["hidden_states"], b[0], 0, 32,
                                        False, 0, pf, pm, ev, 0, 0)
                else:
                    fn = lambda: _gemm2(state, vi, _grid(vi, bs, cps), d["topk_ids"], b[0], b[1], 0, 32, False, 0,
                                        pf, pm, ev)
                tsum += _graph_time(fn, flush, reps=9)
            return tsum / len(datas)

        res = {}
        for kname, gated, idx in (("K1", 1, 0), ("K2", 0, 1)):
            cands = []
            for k, cps in C3_TOP[bs][idx]:
                try:
                    vi = _vid(*k[:5], gated, 0, *k[5:])
                except KeyError:
                    continue   # not compiled for this kernel
                if not _smem_ok(vi, bs):
                    continue
                cands.append((vi, max(1, min(cps, _occ(vi, bs)))))
            coarse = []
            for vi, cps in cands:
                coarse.append((min(t_k(gated, vi, cps, kn) for kn in KN_COARSE), vi, cps))
            coarse.sort()
            lines.append(f"bs{bs} {kname} all | " + " ".join(f"{t:.1f}:{_fmt_v(vi)}c{c}" for t, vi, c in coarse))
            rows = []
            for _, vi, cps in coarse[:2]:
                for kn in KN_FINE:
                    rows.append((t_k(gated, vi, cps, kn), vi, cps, kn))
            rows.sort()
            res[kname] = rows
            mb = statistics.mean(nexp) * EXP_BYTES["w13" if gated else "w2"] / 1e6
            base = [r for r in rows if r[3] == (0, 0, 0)]
            cpa_c = [c for c in coarse if VARIANTS[c[1]][4] % 64 >= 16]
            reg_c = [c for c in coarse if VARIANTS[c[1]][4] % 64 < 16]
            cmp = (f"reg={reg_c[0][0]:.1f}:{_fmt_v(reg_c[0][1])}c{reg_c[0][2]} " if reg_c else "") + (
                f"cpa={cpa_c[0][0]:.1f}:{_fmt_v(cpa_c[0][1])}c{cpa_c[0][2]} " if cpa_c else "")
            lines.append(f"bs{bs} {kname} {mb:.0f}MB {cmp}base={base[0][0]:.1f}:{_fmt_v(base[0][1])} | " + " ".join(
                f"{t:.1f}:{_fmt_k(vi, c, kn)}({mb / t:.2f})" for t, vi, c, kn in rows[:6]))
        combos = []
        k1s = res["K1"][:3]
        k2s = res["K2"][:2]
        for _, v1, c1, kn1 in k1s:
            for _, v2, c2, kn2 in k2s:
                for w2kb, w2when in W2_OPTS:
                    pm = kn1[1] if kn1[0] else kn2[1]
                    if kn1[0] and kn2[0] and kn1[1] != kn2[1]:
                        continue   # one prefetch mode per choice
                    combos.append((v1, c1, v2, c2, 1, 0, 0, kn1[0], kn2[0], pm, kn1[2], kn2[2], w2kb, w2when))
        full = []

        def t_full(ch):
            tsum = 0.0
            for d in datas:
                tsum += _graph_time(lambda: _fused(d["hidden_states"], d["topk_ids"], d["topk_weights"], state, ch, 0, 32), flush, reps=11)
            return tsum / len(datas)

        for ch in combos:
            full.append((t_full(ch), ch))
        full.sort()
        dfull = t_full(table[bs])
        if state.get("fz_ok"):   # fused combine: re-time the 4 best and the default with the combine folded into K2
            fz_rows = []
            for t0c, c in full[:4] + [(dfull, table[bs])]:
                c1 = _with_fz(c, 1)
                t1c = t_full(c1)
                fz_rows.append((t0c, t1c))
                full.append((t1c, c1))
            full.sort()
            lines.append(f"bs{bs} FUSE sep->fused | " + " ".join(f"{a:.1f}->{b:.1f}" for a, b in fz_rows))
        lines.append(f"bs{bs} experts={nexp} FULL dflt={dfull:.1f} | " + " | ".join(
            f"{t:.1f}:{_fmt_c(c)}" for t, c in full[:4]))
        w2line = {}
        for t, c in full:
            key = (c[12], c[13])
            w2line.setdefault(key, t)
        lines.append(f"bs{bs} W2pf best-by-option | " + " ".join(f"{k[0] // 1024}@{k[1]}:{v:.1f}" for k, v in sorted(w2line.items())))
        if full and full[0][0] < dfull:
            table[bs] = full[0][1]
        del bufs
    del flush
    print(f"[tune] {time.time() - t0:.1f}s {torch.cuda.get_device_name()} torch {torch.__version__}", flush=True)
    print("\n".join(lines), flush=True)

    def _frz(c):
        return ((VARIANTS[c[0]][:5] + (VARIANTS[c[0]][8], VARIANTS[c[0]][6]), c[1],
                 VARIANTS[c[2]][:5] + (VARIANTS[c[2]][8], VARIANTS[c[2]][6]), c[3], c[4]) + _knobs(c))
    frozen = {b: _frz(c) for b, c in table.items()}
    print("[table] " + repr(frozen), flush=True)
    return table
