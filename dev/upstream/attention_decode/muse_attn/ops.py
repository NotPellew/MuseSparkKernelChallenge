"""One entry point per kernel family, and `MuseAttention`, which routes a step and runs it.

Every family takes the problem's `data` dict (the inputs SGLang's attention receives: fused qkv projection output, the step's
positions / cache rows / lengths, the paged FP8 cache) and returns the bf16 output [B, L, Hq * 64]; each one also stores the
step's new K / V rows into the cache (as the reference does) and applies q/k RMSNorm, RoPE (sliding layers), the 5.473 q scale
folded into the softmax scale, the attention itself and the final RMSNorm(o * v_scale) x sigmoid(gate).

  decode_c1(data, route)        full-layer decode (L = 1)                         csrc/c1_decode.cu
  sliding_sl(data, route)       sliding decode / verify, full-layer decode at B1  csrc/sl_sliding.cu
  verify_wv_b1(data, route)     sliding verify at B1 (r4 wgmma kernel)            csrc/wv_verify_b1.cu
  verify_wv9(data, route)       verify blocks: pre-kernel + wv9_kernel + merge    csrc/wv9.cu, wv9_merge.cuh, pre_kernel.py

Graph safety: nothing here syncs with the host or branches on tensor values; routing depends on the config dict and the
page-table SHAPE only. Build the object (and run one eager call per shape, or `warm(data)`) before capturing a CUDA graph:
the first call per shape sets kernel attributes and may query cluster occupancy.
"""
from __future__ import annotations

import torch

from . import build, routing
from .pre_kernel import RMS_EPS, inv_freq, pre_quantize

LOG2E = 1.4426950408889634
N_COUNTERS = 1 << 20  # C1's self-resetting merge counters (zero-initialised, persistent)


def _sm_log2(cfg):
    return cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E  # 1/8 x 5.473, base-2 softmax


def _qkv2(data):
    cfg = data["config"]
    return data["qkv"].view(cfg["batch"] * cfg["q_len"], -1)


class _DeviceState:
    """Per-device persistent state: C1's merge counters and the RoPE tables (config constants, never derived from data)."""

    def __init__(self, device):
        self.device = device
        self.cnt = torch.zeros(N_COUNTERS, dtype=torch.int32, device=device)
        self.sl_geom = {}
        inv_freq(500000.0, device)
        inv_freq(0.0, device)  # full layers: SL reads these zeros (rotation by 0 is exact)
        self.optin = torch.cuda.get_device_properties(device).shared_memory_per_block_optin


# ----------------------------------------------------------------------------------------------- C1
def decode_c1(ext, st, data, route):
    cfg = data["config"]
    return ext.c1_decode_forward(_qkv2(data), data["k_cache"], data["v_cache"], data["page_table"], data["seq_lens"],
                                 data["cache_loc"], data["k_scale"], data["v_scale"],
                                 inv_freq(cfg["rope_theta"], st.device), st.cnt, cfg["page_size"], cfg["window"],
                                 bool(cfg["rope_theta"]), route.chunk, route.gs, _sm_log2(cfg), RMS_EPS)


# ----------------------------------------------------------------------------------------------- SL
def sl_geometry(ext, st, cfg, max_tok, route):
    """(cluster size, dynamic smem, q offset, warps, clusters per request, push) for an SL route: the requested cluster size
    if its tiles fit in smem and the cluster can be co-scheduled, else the nearest larger one, else the nearest smaller one;
    None if nothing fits. Shape-derived only (cached per shape)."""
    length, window = cfg["q_len"], cfg["window"]
    ns, pad, nw, ncl, push = route
    nw = 16 if (nw == 16 and length > 1) else 8
    ncl, push = max(1, int(ncl)), int(bool(push))
    key = (length, window, max_tok, ns, pad, nw, ncl, push)
    if key in st.sl_geom:
        return st.sl_geom[key]
    gm = None
    if ncl <= 192:  # sl_merge holds up to 32 x 6 partials per row
        ver = length > 1
        r = 128 if ver else 16
        # keys per request: sliding <= window - 1 cached + the L new ones; full <= the page table's tokens
        ntile = -(-(min(window - 1, max_tok) + length) // 32) if window else -(-max_tok // 32)
        stg = 0 if push else (r + 16) * 65 * 4  # DSMEM staging: up to R + NS - 1 (row, rank) pairs; push has its own region
        part = r * 68 * 4 + r * 4 + (max(8 * 36 * 32 * 4, stg) if nw == 16 else (0 if ver else 8 * 8 * 66 * 4) + stg)
        for n in [ns] + [n for n in (1, 2, 4, 8, 16) if n > ns] + [n for n in (8, 4, 2, 1) if n < ns]:
            if ver and n < 4 or n > 16 or n < 1:
                continue
            maxt = -(-ntile // (n * ncl))
            qs_off = -(-max(maxt * 8192, part) // 1024) * 1024
            smem = max(qs_off + r * 128 + ((r + 16) * 65 * 4 + 16 if push else 0), pad)
            if smem <= st.optin and ext.sl_clusters(length, n, smem, nw) > 0:
                gm = (n, smem, qs_off, nw, ncl, push)
                break
    st.sl_geom[key] = gm
    return gm


def sliding_sl(ext, st, data, route):
    cfg = data["config"]
    pt = data["page_table"]
    ns, smem, qs_off, nw, ncl, push = sl_geometry(ext, st, cfg, pt.shape[1] * cfg["page_size"], route)
    return ext.sl_forward(_qkv2(data), data["k_cache"], data["v_cache"], pt, data["seq_lens"], data["cache_loc"],
                          data["k_scale"], data["v_scale"], inv_freq(cfg["rope_theta"], st.device), cfg["batch"],
                          cfg["q_len"], cfg["page_size"], cfg["window"], _sm_log2(cfg), RMS_EPS, ns, smem, qs_off, nw, ncl,
                          push)


# ----------------------------------------------------------------------------------------------- WV (r4)
def verify_wv_b1(ext, st, data, route):
    cfg = data["config"]
    theta = cfg["rope_theta"]
    return ext.wv_forward(data["k_cache"], data["v_cache"], data["page_table"], data["seq_lens"], data["cache_loc"],
                          _qkv2(data), data["k_scale"], data["v_scale"], inv_freq(theta, st.device) if theta else None,
                          cfg["batch"], cfg["q_len"], cfg["page_size"], route.nsplit, cfg["window"], _sm_log2(cfg), RMS_EPS)


# ----------------------------------------------------------------------------------------------- WV9
def verify_wv9(ext, st, data, route):
    """Pre-kernel (Triton: q -> E4M3, new K/V rows -> cache), then wv9_kernel + its merge (csrc/wv9.cu launches both with PDL)."""
    cfg = data["config"]
    q8 = pre_quantize(data)
    return ext.wv9_forward(q8, data["k_cache"], data["v_cache"], data["page_table"], data["seq_lens"], _qkv2(data),
                           data["k_scale"], data["v_scale"], cfg["batch"], cfg["q_len"], cfg["page_size"], route.nsplit,
                           cfg["window"], _sm_log2(cfg), RMS_EPS, route.cfg)


# ----------------------------------------------------------------------------------------------- router
def route_label(route):
    r = route
    if isinstance(r, routing.C1):
        return f"c1/c{r.chunk}/g{r.gs}"
    if isinstance(r, routing.SL):
        return f"sl/n{r.ns}" + (f"/w{r.nw}" if r.nw != 8 else "") + (f"/c{r.ncl}" if r.ncl > 1 else "") + ("/p" if r.push else "")
    if isinstance(r, routing.WV):
        return f"wv/s{r.nsplit}"
    if isinstance(r, routing.WV9):
        name = {0: "bn64-ovl", 1: "bn128-sync", 2: "bn128-ovl-tu"}[r.cfg]
        return f"wv9/s{r.nsplit}/{name}"
    return "fa3"


class MuseAttention:
    """Route a decode / verify step to the fastest kernel that supports it, else to `fallback` (SGLang's FA3 path).

    fallback(data) -> out [B, L, Hq * 64] bf16 must also store the step's new K / V rows (SGLang's path does, via store_cache).
    Default (None): muse_attn.fallback.sglang_fa3_path (needs sglang / sgl_kernel). fallback=False: unsupported steps raise.
    Build the object before capturing a CUDA graph (JIT build, per-device state).
    """

    def __init__(self, fallback=None, device=None):
        if fallback is None:
            from .fallback import sglang_fa3_path as fallback
        self.fallback = fallback or None
        self.device = torch.device(device) if device is not None else torch.device("cuda", torch.cuda.current_device())
        self.ext = build.extension()
        self.state = _DeviceState(self.device)
        major = torch.cuda.get_device_capability(self.device)[0]
        self.caps = routing.Caps(ext=self.ext is not None, sl=self.ext is not None and major >= 9,
                                 fa3=self.fallback is not None, sl_geometry=self._sl_ok)
        self._routes = {}

    def build_info(self):
        return build.info()

    def _sl_ok(self, cfg, max_tok, route):
        return sl_geometry(self.ext, self.state, cfg, max_tok, route)

    def route_for(self, data):
        cfg = data["config"]
        max_tok = data["page_table"].shape[1] * cfg["page_size"]
        key = (tuple(sorted(cfg.items())), max_tok)
        r = self._routes.get(key)
        if r is None:
            r = self._routes[key] = routing.choose_route(cfg, max_tok, self.caps)
        return r

    def __call__(self, data):
        route = self.route_for(data)
        if isinstance(route, routing.WV9):
            return verify_wv9(self.ext, self.state, data, route)
        if isinstance(route, routing.C1):
            return decode_c1(self.ext, self.state, data, route)
        if isinstance(route, routing.SL):
            return sliding_sl(self.ext, self.state, data, route)
        if isinstance(route, routing.WV):
            return verify_wv_b1(self.ext, self.state, data, route)
        if self.fallback is None:
            raise NotImplementedError(f"no kernel for this step and no fallback: {data['config']}")
        return self.fallback(data)
