"""The fall-back path: SGLang's existing FA3 pipeline for Muse Spark attention, for every step the routing table does not cover
(dp heads, B > 32 full-layer verify, B > 40 sliding verify, non-power-of-two pages, q_len > 8, builds that failed).

This is a port of problems/attention_decode/baseline.py (SGLang commit a55ab7d5ae1bba59ac351e55026fe7f7644ecc5f,
MuseSpark1xAttention.gated_attention): FusedQKNorm (Triton, RoPE fused on sliding layers) -> store_cache (E4M3 rows) ->
q.to(fp8) -> flash_attn_with_kvcache (sgl_kernel FA3) -> rms_norm_gate. It exists only so that the package is usable
stand-alone; inside SGLang the router should simply return to the existing code path instead of calling this function.

It could NOT be run where this package was developed (no SGLang / sgl_kernel in that image): it is a transcription of the
imports and calls of baseline.py and is therefore untested here. The package's own tests exercise the routing's `fa3`
branch with a stand-in (tests/test_correctness.py).
"""
from __future__ import annotations

import torch

RMS_EPS = 1e-5
FP8 = torch.float8_e4m3fn
_NORMS = {}
_ROPE = {}
ROPE_POSITIONS = 1 << 21


def _imports():
    # lazy: importing this package must not require SGLang
    from sgl_kernel.flash_attn import flash_attn_with_kvcache
    from sglang.kernels.ops.kvcache.kvcache import store_cache
    from sglang.kernels.ops.muse_spark_v12.fused_qk_norm import FusedQKNorm
    from sglang.kernels.ops.muse_spark_v12.norm_gate import rms_norm_gate

    return flash_attn_with_kvcache, store_cache, FusedQKNorm, rms_norm_gate


def _cos_sin(theta, d, device):
    cache = _ROPE.get(theta)
    if cache is None:
        inv_freq = 1.0 / (theta ** (torch.arange(0, d, 2, dtype=torch.float, device=device) / d))
        freqs = torch.einsum("i,j -> ij", torch.arange(ROPE_POSITIONS, dtype=torch.float, device=device), inv_freq)
        cache = _ROPE[theta] = torch.cat((freqs.cos(), freqs.sin()), dim=-1)
    return cache


def sglang_fa3_path(data):
    flash_attn_with_kvcache, store_cache, FusedQKNorm, rms_norm_gate = _imports()
    cfg = data["config"]
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    tokens = batch * length
    qkv = data["qkv"].view(tokens, -1)
    device = qkv.device
    key = (hq, hkv, d)
    if key not in _NORMS:
        _NORMS[key] = FusedQKNorm(head_dim=d, num_q_heads=hq, num_kv_heads=hkv, eps=RMS_EPS)
    if cfg["rope_theta"]:
        q, k = _NORMS[key](qkv, data["positions"], _cos_sin(cfg["rope_theta"], d, device))
    else:
        q, k = _NORMS[key](qkv)
    v = qkv[:, (hq + hkv) * d:(hq + 2 * hkv) * d]
    k_cache, v_cache = data["k_cache"], data["v_cache"]
    scaled = cfg["kv_scale"] != 1.0
    k = k.reshape(tokens, hkv * d)
    if scaled:
        k, v = k / data["k_scale"], v / data["v_scale"]
    store_cache(k.to(FP8).view(torch.uint8), v.to(FP8).view(torch.uint8),
                k_cache.view(-1, hkv * d).view(torch.uint8), v_cache.view(-1, hkv * d).view(torch.uint8),
                data["cache_loc"], reserved_skip_index=-1)
    window = cfg["window"]
    descale = {}
    if scaled:
        descale = dict(k_descale=data["k_scale"].reshape(1, 1).expand(batch, hkv),
                       v_descale=data["v_scale"].reshape(1, 1).expand(batch, hkv))
    out = flash_attn_with_kvcache(
        q=q.view(tokens, hq, d).to(FP8),
        k_cache=k_cache,
        v_cache=v_cache,
        page_table=data["page_table"],
        cache_seqlens=data["cache_seqlens"],
        cu_seqlens_q=data["cu_seqlens_q"],
        max_seqlen_q=length,
        softmax_scale=cfg["sm_scale"] * cfg["qk_scale_factor"],  # the 5.473 query factor rides in the softmax scale
        causal=True,
        window_size=(window - 1, 0) if window else (-1, -1),
        scheduler_metadata=data["scheduler_metadata"],
        **descale,
    )
    if isinstance(out, tuple):
        out = out[0]
    gate = qkv[:, (hq + 2 * hkv) * d:]
    o = rms_norm_gate(out.reshape(tokens, hq * d).to(torch.bfloat16), gate, None, head_dim=d, eps=RMS_EPS, has_norm=True)
    return o.view(batch, length, hq * d)
