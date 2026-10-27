

# ------------------------------------------------------------------- r10: _pre_kernel_r (WV9's pre-kernel, one DRAM trip)
# The board's _pre_kernel loads the token's q/k/v rows, then (RoPE) the position and inverse frequencies, then the
# cache row / scales: up to three dependent cold-L2 trips, plus a second (permuted, d ^ 1) load of the rows for the
# RoPE partner. In check c1916ceb's profile it takes 4.8 us at sliding verify B32 (RoPE) vs 1.9 us at full verify
# B32. Here every scalar input is loaded first, together with the rows (one trip), and the RoPE partner comes from the
# loaded rows by a reshape / split into (even, odd) pairs instead of a second load. Same math as _pre_kernel
# (RMSNorm, interleaved GPT-J RoPE pairs (2i, 2i+1) by pos * invf[i], q -> E4M3, k / v -> E4M3 cache rows / scale).
@triton.jit
def _pre_kernel_r(qkv_ptr, q8_ptr, kc_ptr, vc_ptr, loc_ptr, pos_ptr, ksc_ptr, vsc_ptr, invf_ptr, stride_tok, eps,
                  HQ: tl.constexpr, HKV: tl.constexpr, ROPE: tl.constexpr, HP2: tl.constexpr):
    t = tl.program_id(0)
    loc = tl.load(loc_ptr + t)
    ksc = tl.load(ksc_ptr)
    vsc = tl.load(vsc_ptr)
    h = tl.arange(0, HP2)[:, None]
    d = tl.arange(0, 64)[None, :]
    valid = (h < HQ + 2 * HKV) & (d < 64)
    is_q = h < HQ
    is_k = (h >= HQ) & (h < HQ + HKV)
    is_v = (h >= HQ + HKV) & valid
    base = t * stride_tok + h * 64
    if ROPE:
        pos = tl.load(pos_ptr + t).to(tl.float32)
        ang = pos * tl.load(invf_ptr + tl.arange(0, 32))  # [32]: pair i rotates by pos * invf[i]
    x = tl.load(qkv_ptr + base + d, mask=valid, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, 1) / 64 + eps)
    xn = x * rstd[:, None]
    if ROPE:
        cs = libdevice.cos(ang)[None, :]
        sn = libdevice.sin(ang)[None, :]
        xe, xo = tl.split(tl.reshape(xn, [HP2, 32, 2]))
        xn = tl.reshape(tl.join(xe * cs - xo * sn, xe * sn + xo * cs), [HP2, 64])
    tl.store(q8_ptr + t * (HQ * 64) + h * 64 + d, xn.to(tl.float8e4nv), mask=is_q & valid)
    tl.store(kc_ptr + loc * (HKV * 64) + (h - HQ) * 64 + d, (xn / ksc).to(tl.float8e4nv), mask=is_k & valid)
    tl.store(vc_ptr + loc * (HKV * 64) + (h - HQ - HKV) * 64 + d, (x / vsc).to(tl.float8e4nv), mask=is_v)


_PRE_R = {"on": True}


def _pre_r(data):
    """WV9's pre-kernel (q -> E4M3 [T][16][64], new K/V rows -> cache): _pre_kernel_r; _pre_kernel if switched off."""
    if not _PRE_R["on"]:
        return _pre(data)
    cfg = data["config"]
    hq, hkv = cfg["num_q_heads"], cfg["num_kv_heads"]
    qkv = data["qkv"]
    tokens = cfg["batch"] * cfg["q_len"]
    st = _dev_state(qkv.device)
    q8 = torch.empty((tokens, hq, 64), dtype=FP8, device=qkv.device)
    _pre_kernel_r[(tokens,)](qkv, q8, data["k_cache"], data["v_cache"], data["cache_loc"], data["positions"],
                             data["k_scale"], data["v_scale"], _inv_freq(st, cfg["rope_theta"], qkv.device),
                             qkv.stride(1), RMS_EPS, HQ=hq, HKV=hkv, ROPE=bool(cfg["rope_theta"]),
                             HP2=_next_p2(hq + 2 * hkv), num_warps=4)
    return q8
