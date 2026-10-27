"""r12 WV9 transform PW (VAR bit 16384): WV9 launched with programmatic dependent launch after the (blocked, triggering)
pre-kernel. Every existing config keeps its SASS (new VAR bit; the host launch changes only for PW configs).
  loader warps: the two page-table lookahead loads (inputs) are issued first, then griddepcontrol.wait, then the q tile
  (q8 = the pre-kernel's output; static split) and every K/V cp.async (the last tile holds the pre-kernel's new cache rows).
  These cp.async are the kernel's ONLY reads of pre-kernel outputs (consumers / transposers read smem only; TU's segment
  scan reads seq, an input), they are asm volatile after the asm volatile wait ("memory" clobber): not hoistable.
  griddepcontrol.wait returns at once when the kernel was not PDL-launched (no prerequisite grid in flight).
  host: PW configs launch through cudaLaunchKernelEx with programmaticStreamSerializationAllowed = 1.
usage (library): from mk_wv9pw import wv9pw ; cu = wv9pw(_WV9_CU)"""


def _rep(s, old, new, count=1):
    n = s.count(old)
    assert n == count, (n, old[:140])
    return s.replace(old, new)


def wv9pw(cu):
    s = cu
    s = _rep(s, "  constexpr bool TM = VAR & 8192;  // r11 tree max\n",
             "  constexpr bool TM = VAR & 8192;  // r11 tree max\n"
             "  constexpr bool PW = VAR & 16384;  // r12 PW: PDL after the pre-kernel (loaders wait before reading its outputs)\n")
    s = _rep(s, "      if (!FUSE && !TU) issue_q(b, 0);\n      int va[NE], vb[NE], vc[NE];\n      int ci = 0, ct = 0, ai = 0, at = 0;\n"
                "      ptload(ai, at, va);\n      advance(ai, at);\n      ptload(ai, at, vb);\n      advance(ai, at);\n",
             "      if (!FUSE && !TU && !PW) issue_q(b, 0);\n      int va[NE], vb[NE], vc[NE];\n      int ci = 0, ct = 0, ai = 0, at = 0;\n"
             "      ptload(ai, at, va);\n      advance(ai, at);\n      ptload(ai, at, vb);\n      advance(ai, at);\n"
             "      if constexpr (PW) {  // page-table lookahead (inputs) in flight; the pre-kernel's q8 / new cache rows from here on\n"
             "        asm volatile(\"griddepcontrol.wait;\\n\" ::: \"memory\");\n"
             "        if (!FUSE && !TU) issue_q(b, 0);\n"
             "      }\n")
    s = _rep(s, "  wv9::wv9_kernel<BN, ST, NLD, MODE, VAR><<<grid, 384, SM, stream>>>(p);\n}\n",
             "  if constexpr ((VAR & 16384) != 0) {  // r12 PW: programmatic dependent launch (overlaps the pre-kernel)\n"
             "    cudaLaunchConfig_t cfg = {};\n"
             "    cfg.gridDim = grid;\n    cfg.blockDim = dim3(384, 1, 1);\n    cfg.dynamicSmemBytes = (size_t)SM;\n    cfg.stream = stream;\n"
             "    cudaLaunchAttribute at_[1];\n"
             "    at_[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;\n"
             "    at_[0].val.programmaticStreamSerializationAllowed = 1;\n"
             "    cfg.attrs = at_;\n    cfg.numAttrs = 1;\n"
             "    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, wv9::wv9_kernel<BN, ST, NLD, MODE, VAR>, p));\n"
             "  } else {\n"
             "    wv9::wv9_kernel<BN, ST, NLD, MODE, VAR><<<grid, 384, SM, stream>>>(p);\n"
             "  }\n}\n")
    return s


# blocked + triggering pre-kernel (Python / Triton source, appended to a candidate after _pre_kernel_r)
PRE_RB = r'''
# r12 PW: _pre_kernel_r with TOK tokens per program ([TOK, HP2, 64] tiles, the same per-element math) and a PDL trigger at
# its start (the PDL-launched WV9 starts its prologue / page-table loads on the SMs this small grid leaves free)
@triton.jit
def _pre_kernel_rb(qkv_ptr, q8_ptr, kc_ptr, vc_ptr, loc_ptr, pos_ptr, ksc_ptr, vsc_ptr, invf_ptr, stride_tok, eps, T,
                   HQ: tl.constexpr, HKV: tl.constexpr, ROPE: tl.constexpr, HP2: tl.constexpr, TOK: tl.constexpr):
    tl.extra.cuda.gdc_launch_dependents()
    t = tl.program_id(0) * TOK + tl.arange(0, TOK)[:, None, None]
    tv = t < T
    loc = tl.load(loc_ptr + t, mask=tv, other=0)
    ksc = tl.load(ksc_ptr)
    vsc = tl.load(vsc_ptr)
    h = tl.arange(0, HP2)[None, :, None]
    d = tl.arange(0, 64)[None, None, :]
    valid = (h < HQ + 2 * HKV) & (d < 64) & tv
    is_q = h < HQ
    is_k = (h >= HQ) & (h < HQ + HKV)
    is_v = (h >= HQ + HKV) & valid
    base = t * stride_tok + h * 64
    if ROPE:
        pos = tl.load(pos_ptr + t, mask=tv, other=0).to(tl.float32)
        ang = pos * tl.load(invf_ptr + tl.arange(0, 32))[None, None, :]
    x = tl.load(qkv_ptr + base + d, mask=valid, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, 2) / 64 + eps)
    xn = x * rstd[:, :, None]
    if ROPE:
        cs = libdevice.cos(ang)
        sn = libdevice.sin(ang)
        xe, xo = tl.split(tl.reshape(xn, [TOK, HP2, 32, 2]))
        xn = tl.reshape(tl.join(xe * cs - xo * sn, xe * sn + xo * cs), [TOK, HP2, 64])
    tl.store(q8_ptr + t * (HQ * 64) + h * 64 + d, xn.to(tl.float8e4nv), mask=is_q & valid)
    tl.store(kc_ptr + loc * (HKV * 64) + (h - HQ) * 64 + d, (xn / ksc).to(tl.float8e4nv), mask=is_k & valid)
    tl.store(vc_ptr + loc * (HKV * 64) + (h - HQ - HKV) * 64 + d, (x / vsc).to(tl.float8e4nv), mask=is_v)


def _pre_rb(data, tok=8):
    """_pre_r through _pre_kernel_rb (TOK tokens per program, PDL trigger at the start)."""
    cfg = data["config"]
    hq, hkv = cfg["num_q_heads"], cfg["num_kv_heads"]
    qkv = data["qkv"]
    tokens = cfg["batch"] * cfg["q_len"]
    st = _dev_state(qkv.device)
    q8 = torch.empty((tokens, hq, 64), dtype=FP8, device=qkv.device)
    _pre_kernel_rb[(-(-tokens // tok),)](qkv, q8, data["k_cache"], data["v_cache"], data["cache_loc"], data["positions"],
                                         data["k_scale"], data["v_scale"], _inv_freq(st, cfg["rope_theta"], qkv.device),
                                         qkv.stride(1), RMS_EPS, tokens, HQ=hq, HKV=hkv, ROPE=bool(cfg["rope_theta"]),
                                         HP2=_next_p2(hq + 2 * hkv), TOK=tok, num_warps=min(32, 2 * tok))
    return q8
'''
