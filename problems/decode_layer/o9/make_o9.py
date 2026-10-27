"""Round o9 (decode stage 1, 2026-10-24 night): the attention track's newer kernels in the layer ("a9" routes).

Sources (pinned by md5): problems/attention_decode/cand_r8_frozen_a.py (md5 f465fa96..., checks 4f2b5307 1.8586x,
b0479874 1.8647x):
  * SL v2 (_SL_CU): cluster sizes 6/7 (any NS), push merge (st.async + mbarrier), 3-CTA decode, SL-full (ncl
    clusters per request + PDL-launched sl_merge). Built as a second module (dl_sl2_*) next to the layer's SL v1.
    Layer PDL patch re-applied (as r4/patch_slpdl.py did for v1): with p.pdl the K/V tiles (page table + cache rows
    below seq = inputs only) are issued before griddepcontrol.wait; q rows (cp.async), new k/v rows and gate rows
    (asm volatile ld.global.cg) only after it. pdl is refused with ncl > 1 (sl_merge reads gate rows before its own
    wait, which is safe only if sl_kernel itself was not PDL-launched).
  * WV8 (_WV8_CU): WGMMA verify, compiled for variants 25089 (full v1: DEFER|FP8PV|COAL|XWG, needs q8 = the layer's
    _qkv_post_kernel output, same E4M3 [T][16][64] layout as the attention track's _pre) and 3 (sliding v1:
    DEFER|FUSE = the attention board's WV s33/d/f route). Never PDL-launched in the layer (wv_kernel triggers its
    merge at its start; the merge reads gate rows before its wait).
Routes (plan keys a9_s / a9_f = (kind, cfg, pdl) or 0) apply ONLY to the bucket's scored shape (batch, q_len) at
page 1 within 0.8-1.25x of the tuned span (sliding 2048, full 83000); every other shape keeps the board routes.
usage: python make_o9.py <base.py> <out.py> tune|frozen [A9_PLANS repr for frozen]
"""
import hashlib
import sys

ATT = "/home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/attention_decode/cand_r8_frozen_a.py"
ATT_MD5 = "f465fa9689cd90825446d037fc57ab10"

base_path, out_path, mode = sys.argv[1:4]
assert mode in ("tune", "frozen")
att = open(ATT).read()
assert hashlib.md5(att.encode()).hexdigest() == ATT_MD5, "attention source changed"
src = open(base_path).read()


def blk(s, name):
    i = s.index(name + " = r")
    q = s[i + len(name) + 4:i + len(name) + 7]
    j = s.index(q, i + len(name) + 7)
    return s[i + len(name) + 7:j]


def rep(s, old, new, n=1):
    c = s.count(old)
    assert c == n, (c, old[:160])
    return s.replace(old, new)


# ------------------------------------------------------------------ SL v2 + layer PDL patch
sl2 = blk(att, "_SL_CU")
sl2 = rep(sl2, '''  int push;                  // decode: push partials to the row owners (st.async + mbarrier) instead of barrier + pull
''', '''  int push;                  // decode: push partials to the row owners (st.async + mbarrier) instead of barrier + pull
  int pdl;                   // layer chain, ncl == 1: K/V tiles issued before griddepcontrol.wait, qkv read after it
''')
old_pro = sl2[sl2.index("  const int seq = __ldg(p.seq + b);\n"):sl2.index("  STAMP(2);\n") + len("  STAMP(2);\n")]
assert old_pro.count("cp_async16(qsb") == 1 and old_pro.count("commit_group") == 2
new_pro = r'''  const int seq = __ldg(p.seq + b);
  const int c8 = tid & 7;
  const float4 iv = __ldg(reinterpret_cast<const float4*>(p.invf) + c8);
  const uint32_t sb = smem_u32(sm), qsb = sb + p.qs_off;
  const float ksc = __ldg(p.ksc), vsc = __ldg(p.vsc);
  // ---- key range: indices i in [0, ntot) are positions lo + i; [0, ncached) from the cache, then the L new ones
  const int lo = max(seq - (p.window - 1), 0);
  const int ncached = seq - lo;
  const int ntot = ncached + L;
  const int ntile = (ntot + 31) >> 5;
  const int NSP = NS * ncl, sp = cl * NS + s;  // split sp of NSP over the request's tiles
  const int t_lo = (sp * ntile) / NSP, nt = ((sp + 1) * ntile) / NSP - t_lo;
  const int* ptr = p.pt + (size_t)b * p.stride_pt;
  // K/V tiles; rows past the cached keys are zero-filled (the new-token rows are written after the wait). Inputs
  // only (page table, cache rows below seq): under PDL (layer chain) they go out before griddepcontrol.wait.
  // The page-table loads of a warp's first PTW tiles are all issued before any cp.async (one DRAM round trip, not
  // one per tile); tiles past NW * PTW (large CTAs) take the per-tile loop.
  auto issue_kv = [&]() {
    constexpr int PTW = 3;
    const int pmask = (1 << p.page_lg) - 1;
    int pg[PTW];
#pragma unroll
    for (int u = 0; u < PTW; u++) {
      const int k = warp + NW * u, i0 = (t_lo + k) * 32;
      pg[u] = 0;
      if (k < nt && i0 + lane < ncached) pg[u] = __ldg(ptr + ((lo + i0 + lane) >> p.page_lg));
    }
#pragma unroll 1
    for (int u = 0; warp + NW * u < nt; u++) {  // one copy of the issue code (small SASS)
      const int k = warp + NW * u, i0 = (t_lo + k) * 32;
      int pgv = u == 0 ? pg[0] : (u == 1 ? pg[1] : pg[2]);
      if (u >= PTW) pgv = i0 + lane < ncached ? __ldg(ptr + ((lo + i0 + lane) >> p.page_lg)) : 0;
      const int row = (pgv << p.page_lg) + ((lo + i0 + lane) & pmask);
      const int nval = ncached - i0;
#pragma unroll
      for (int jj = 0; jj < 8; jj++) {
        const int tk = 4 * jj + (lane >> 3);
        const int r = __shfl_sync(0xffffffffu, row, tk);
        const bool ok = tk < nval;
        const size_t src = (size_t)(ok ? r : 0) * 128 + c8 * 16;
        cp_async16(sb + k * 8192 + swz(tk, c8), p.kc + src, ok);
        cp_async16(sb + k * 8192 + 4096 + swz(tk, c8), p.vc + src, ok);
      }
    }
    asm volatile("cp.async.commit_group;\n" ::);
  };
  if (p.pdl) {
    issue_kv();  // group 0 = K/V
    asm volatile("griddepcontrol.wait;" ::: "memory");  // the qkv GEMM's output is complete and visible
  }
  // raw bf16 q rows (row j * 16 + h, 128 B) -> qs by cp.async (group 0, or group 1 under PDL); thread (row, chunk c8)
  constexpr int NQ = VER ? R * 8 / NT : 1;
#pragma unroll
  for (int k = 0; k < NQ; k++) {
    const int pr = (tid >> 3) + (NT / 8) * k;
    const bool ok = (pr >> 4) < L;
    if (pr < R)
      cp_async16(qsb + pr * 128 + 16 * c8,
                 p.qkv + (ok ? (size_t)(b * L + (pr >> 4)) * p.stride_tok + (pr & 15) * 64 + 8 * c8 : 0), ok);
  }
  asm volatile("cp.async.commit_group;\n" ::);
  // new keys/values: warp j = token, lane = (which = k0, k1, v0, v1) x 8 lanes
  const int nj = warp, which = lane >> 3;
  uint4 nraw = make_uint4(0, 0, 0, 0);
  long long nloc = 0;
  if (nj < L) {
    const void* np_ = p.qkv + (size_t)(b * L + nj) * p.stride_tok + 16 * 64 + (which >> 1) * 128 + (which & 1) * 64 + 8 * c8;
    asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(nraw.x), "=r"(nraw.y), "=r"(nraw.z), "=r"(nraw.w)
                 : "l"(np_) : "memory");  // the qkv GEMM's output: ordered after griddepcontrol.wait
    nloc = p.loc[b * L + nj];
  }
  // this CTA's merge rows: thread (row mr, dims md0..md0+7)
  const int r_lo = (s * R) / NS, rpc = ((s + 1) * R) / NS - r_lo;  // this CTA's merge rows
  const int mr = tid >> 3, md0 = 8 * c8;
  const int grow = r_lo + mr;
  const bool mlive = mr < rpc && (grow >> 4) < L;
  uint2 graw0 = make_uint2(0u, 0u), graw1 = make_uint2(0u, 0u);
  if (mlive && ncl == 1) {
    const __nv_bfloat16* gp = p.qkv + (size_t)(b * L + (grow >> 4)) * p.stride_tok + 20 * 64 + (grow & 15) * 64 + 4 * c8;
    asm volatile("ld.global.cg.v2.u32 {%0,%1}, [%2];" : "=r"(graw0.x), "=r"(graw0.y) : "l"(gp) : "memory");
    asm volatile("ld.global.cg.v2.u32 {%0,%1}, [%2];" : "=r"(graw1.x), "=r"(graw1.y) : "l"(gp + 32) : "memory");
  }
  STAMP(1);
  if (!p.pdl) issue_kv();  // group 1 = K/V
  STAMP(2);
'''
sl2 = sl2.replace(old_pro, new_pro)
sl2 = rep(sl2, '''  asm volatile("cp.async.wait_group 1;\\n" ::);''', '''  if (p.pdl)
    asm volatile("cp.async.wait_group 0;\\n" ::);  // q is the newest group under PDL (K/V went out first)
  else
    asm volatile("cp.async.wait_group 1;\\n" ::);''')
sl2 = rep(sl2, '''static cudaLaunchConfig_t sl_cfg(int ns, int B, int smem, int nw, cudaStream_t stream, cudaLaunchAttribute* attr) {''',
          '''static cudaLaunchConfig_t sl_cfg(int ns, int B, int smem, int nw, cudaStream_t stream, cudaLaunchAttribute* attr,
                                 int pdl = 0) {''')
sl2 = rep(sl2, '''  cfg.attrs = attr;
  cfg.numAttrs = 1;
  return cfg;
}''', '''  cfg.attrs = attr;
  cfg.numAttrs = 1;
  if (pdl) {
    attr[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[1].val.programmaticStreamSerializationAllowed = 1;
    cfg.numAttrs = 2;
  }
  return cfg;
}''')
sl2 = rep(sl2, '''  C10_CUDA_CHECK((sl_attr<VER, NW, MB>(smem, ns)));
  cudaLaunchAttribute attr[1];
  cudaLaunchConfig_t cfg = sl_cfg(ns, B, smem, NW, stream, attr);''', '''  C10_CUDA_CHECK((sl_attr<VER, NW, MB>(smem, ns)));
  cudaLaunchAttribute attr[2];
  cudaLaunchConfig_t cfg = sl_cfg(ns, B, smem, NW, stream, attr, p.pdl);''')
sl2 = rep(sl2, '''               int64_t qs_off, double sm_log2, double eps, int64_t nw, at::Tensor ws, at::Tensor wsl, int64_t ncl,
               int64_t push) {
  sl::Params p;''', '''               int64_t qs_off, double sm_log2, double eps, int64_t nw, at::Tensor ws, at::Tensor wsl, int64_t ncl,
               int64_t push, int64_t pdl) {
  TORCH_CHECK(!(pdl && ncl > 1), "SL2: PDL launch only with one cluster per request (sl_merge reads gate rows early)");
  sl::Params p;
  p.pdl = pdl ? 1 : 0;''')
assert "__restrict__" not in sl2[sl2.index("struct Params"):sl2.index("};", sl2.index("struct Params"))]

# ------------------------------------------------------------------ WV8 (variants 25089 full v1, 3 sliding v1)
wv8 = blk(att, "_WV8_CU")
wv8 = rep(wv8, '''    WV8_CASE(25089)
''', '''    WV8_CASE(25089)
    WV8_CASE(3)
''')

PY = r'''

# ============================================================================ round o9: attention track r8 kernels
# (problems/attention_decode/cand_r8_frozen_a.py, md5 f465fa96; o9/make_o9.py). SL v2 (clusters 6/7, push merge,
# SL-full) with the layer PDL patch, and WV8 (WGMMA verify) variants 25089 (full v1) / 3 (sliding v1, fused prologue).
# Plan keys a9_s / a9_f = (kind, config, pdl) or 0: applied only to the bucket's scored shape (SWEEP_SHAPES) at page 1
# within 0.8-1.25x of the tuned span; any other shape keeps the routes above.
_SL2_CU = r"""@@SL2@@"""
_SL2_DECL = ("void sl_launch(at::Tensor qkv, at::Tensor kc, at::Tensor vc, at::Tensor pt, at::Tensor seq, "
             "at::Tensor loc, at::Tensor ksc, at::Tensor vsc, at::Tensor invf, at::Tensor out, int64_t B, int64_t L, "
             "int64_t stride_tok, int64_t stride_pt, int64_t page, int64_t window, int64_t ns, int64_t smem, "
             "int64_t qs_off, double sm_log2, double eps, int64_t nw, at::Tensor ws, at::Tensor wsl, int64_t ncl, "
             "int64_t push, int64_t pdl);\n"
             "int64_t sl_clusters(int64_t L, int64_t ns, int64_t smem, int64_t nw);")
_SL2 = {"mod": None, "err": None}
_WV8_CU = r"""@@WV8@@"""
_WV8_DECL = ("void wv_launch(at::Tensor q8, at::Tensor kc, at::Tensor vc, at::Tensor pt, at::Tensor seq, at::Tensor loc, "
             "at::Tensor qkv, at::Tensor ksc, at::Tensor vsc, at::Tensor out, at::Tensor ws, at::Tensor wsl, int64_t B, "
             "int64_t L, int64_t stride_pt, int64_t page, int64_t nsplit, int64_t stride_tok, double sm_log2, double eps, "
             "int64_t variant, int64_t window, at::Tensor invf, int64_t rope, at::Tensor prof);")
_WV8 = {"mod": None, "err": None}
WV8_VARIANTS = (25089, 3)
A9_TUNED_SPAN = {True: 2048, False: 83000}


def _a9_arch():
    if _ms_os.environ.get("MOE_ARCH"):  # compile-only checks
        major, minor = (int(c) for c in _ms_os.environ["MOE_ARCH"].split("."))
    else:
        major, minor = torch.cuda.get_device_capability()
    return major, minor


def _sl2_module():
    if _SL2["mod"] is None and _SL2["err"] is None:
        try:
            from torch.utils.cpp_extension import load_inline

            major, minor = _a9_arch()
            if major < 9:
                raise RuntimeError("SL2 needs thread-block clusters (sm_90+)")
            arch = f"{major}{minor}" + ("a" if major == 9 else "")
            tag = _ms_hashlib.sha1((_SL2_CU + arch).encode()).hexdigest()[:12]
            t0 = time.time()
            _SL2["mod"] = load_inline(
                name=f"dl_sl2_{tag}", cpp_sources=_SL2_DECL, cuda_sources=_SL2_CU, functions=["sl_launch", "sl_clusters"],
                extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}"], verbose=False)
            print(f"[sl2] built in {time.time() - t0:.1f}s", flush=True)
        except Exception as e:  # noqa: BLE001
            _SL2["err"] = f"{type(e).__name__}: {str(e)[-300:]}"
            print(f"[sl2] build failed: {_SL2['err']}", flush=True)
    return _SL2["mod"]


def _wv8_module():
    if _WV8["mod"] is None and _WV8["err"] is None:
        try:
            from torch.utils.cpp_extension import load_inline

            major, minor = _a9_arch()
            if (major, minor) < (8, 9):
                raise RuntimeError("WV8 needs sm_89+")
            arch = f"{major}{minor}" + ("a" if major == 9 else "")
            flags = ["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}"] + (
                [] if major == 9 else ["-DWV_EMU", "-DWV_STAGES=3"])
            tag = _ms_hashlib.sha1((_WV8_CU + arch).encode()).hexdigest()[:12]
            t0 = time.time()
            _WV8["mod"] = load_inline(name=f"dl_wv8_{tag}", cpp_sources=_WV8_DECL, cuda_sources=_WV8_CU,
                                      functions=["wv_launch"], extra_cuda_cflags=flags, verbose=False)
            print(f"[wv8] built in {time.time() - t0:.1f}s ({'wgmma' if major == 9 else 'emulation'})", flush=True)
        except Exception as e:  # noqa: BLE001
            _WV8["err"] = f"{type(e).__name__}: {str(e)[-300:]}"
            print(f"[wv8] build failed: {_WV8['err']}", flush=True)
    return _WV8["mod"]


_SL2_GEOM: dict = {}


def _sl2_geom(state, length, window, max_tok, ns, pad, nw=8, ncl=1, push=0):
    """The attention track's _sl_geom (r8 frozen): (cluster size, smem, q offset, warps, ncl, push) or None."""
    nw = nw if (nw == 16 and length > 1) or (nw == 3 and length == 1) else 8
    ncl = max(1, int(ncl))
    push = int(bool(push))
    key = (length, window, max_tok, ns, pad, nw, ncl, push)
    if ncl > 192:
        return None
    if key in _SL2_GEOM:
        return _SL2_GEOM[key]
    mod = state.get("sl2")
    gm = None
    if mod is not None:
        ver = length > 1
        r = 128 if ver else 16
        ntile = -(-(min(window - 1, max_tok) + length) // 32) if window else -(-max_tok // 32)
        optin = state["smem_optin"]
        stg = (r + 16) * 65 * 4
        if push:
            stg = 0
        part = r * 68 * 4 + r * 4 + (max(8 * 36 * 32 * 4, stg) if nw == 16 else (0 if ver else 8 * 8 * 66 * 4) + stg)
        order = [ns] + [n for n in (1, 2, 4, 8, 16) if n > ns] + [n for n in (8, 4, 2, 1) if n < ns]
        for n in order:
            if ver and n < 4 or n > 16 or n < 1:
                continue
            maxt = -(-ntile // (n * ncl))
            qs_off = -(-max(maxt * 8192, part) // 1024) * 1024
            smem = max(qs_off + r * 128 + ((r + 16) * 65 * 4 + 16 if push else 0), pad)
            if smem <= optin and mod.sl_clusters(length, n, smem, nw) > 0:
                gm = (n, smem, qs_off, nw, ncl, push)
                break
    _SL2_GEOM[key] = gm
    return gm


def _a9_choice(state, cfg, pt_shape, plan):
    """("sl2" | "wv8", config, pdl) for the bucket's scored shape when the plan sets a9_s / a9_f, else None."""
    a9 = plan.get("a9_s" if cfg["window"] else "a9_f", 0)
    if not a9:
        return None
    batch, length, page, window = cfg["batch"], cfg["q_len"], cfg["page_size"], cfg["window"]
    if (batch, length) != SWEEP_SHAPES.get(_bucket(batch * length)) or page != 1:
        return None
    if not (cfg["num_q_heads"] == 16 and cfg["num_kv_heads"] == 2 and cfg["head_dim"] == 64):
        return None
    if window > 4096 or bool(cfg["rope_theta"]) != bool(window):
        return None
    max_tok = pt_shape[1] * page
    span = min(max_tok, window) if window else max_tok
    if not 0.8 <= span / A9_TUNED_SPAN[window > 0] <= 1.25:
        return None
    kind, c = a9[0], a9[1]
    if kind == "sl2":
        if state.get("sl2") is None or (c[3] if len(c) > 3 else 1) > 1 and window:
            return None
        if _sl2_geom(state, length, window, max_tok, c[0], c[1], c[2] if len(c) > 2 else 8, c[3] if len(c) > 3 else 1,
                     c[4] if len(c) > 4 else 0) is None:
            return None
        return a9
    if kind == "wv8":
        if state.get("wv8") is None or not 2 <= length <= 8 or c[1] not in WV8_VARIANTS or c[0] > 192:
            return None
        if bool(c[1] & 2) != bool(window) and window:  # sliding: fused prologue (RoPE in-kernel)
            return None
        return a9
    return None


def _run_sl2(data, qkv3, sc, state, pdl=False):
    cfg = data["config"]
    batch, length, page, window = cfg["batch"], cfg["q_len"], cfg["page_size"], cfg["window"]
    pt = data["page_table"]
    ns, smem, qs_off, nw, ncl, push = _sl2_geom(state, length, window, pt.shape[1] * page, sc[0], sc[1],
                                                sc[2] if len(sc) > 2 else 8, sc[3] if len(sc) > 3 else 1,
                                                sc[4] if len(sc) > 4 else 0)
    dev = qkv3.device
    out = torch.empty((batch, length, 1024), dtype=torch.bfloat16, device=dev)
    if ncl > 1:
        rows = 16 if length == 1 else 128
        ws = torch.empty((batch * ncl * rows * 64,), dtype=torch.float32, device=dev)
        wsl = torch.empty((batch * ncl * rows,), dtype=torch.float32, device=dev)
    else:
        ws = wsl = out
    invf = state["inv_freq"] if cfg["rope_theta"] else state["zero_freq"]
    state["sl2"].sl_launch(qkv3, data["k_cache"], data["v_cache"], pt, data["seq_lens"], data["cache_loc"],
                           data["k_scale"], data["v_scale"], invf, out, batch, length, qkv3.stride(1), pt.stride(0),
                           page, window if window else 1 << 30, ns, smem, qs_off,
                           cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E, RMS_EPS, nw, ws, wsl, ncl, push,
                           int(bool(pdl) and ncl == 1))
    return out


def _run_wv8(data, qkv, wc, state, pdl):
    """WV8 on the plain qkv GEMM output [T, 2304]. Variant bit 2 (fused prologue) reads raw q/k/v rows; otherwise the
    layer's _qkv_post_kernel writes q8 (E4M3 [T][16][64]) and the new cache rows first. Never PDL-launched."""
    nsplit, variant = wc
    cfg = data["config"]
    batch, length, page = cfg["batch"], cfg["q_len"], cfg["page_size"]
    T = batch * length
    dev = qkv.device
    if variant & 2:
        q8 = qkv
    else:
        q8 = torch.empty((T, HQ, HD), dtype=FP8, device=dev)
        bm = 16 if T <= 16 else 32
        _qkv_post_kernel[(HQ + 2 * HKV, triton.cdiv(T, bm))](
            qkv, qkv.stride(0), q8, data["k_cache"], data["v_cache"], data["cache_loc"], data["positions"],
            state["inv_freq"], data["k_scale"], data["v_scale"], T, RMS_EPS, BLOCK_M=bm,
            ROPE=bool(cfg["rope_theta"]), SCALED=cfg["kv_scale"] != 1.0, USE_PDL=pdl, Q128=False,
            num_warps=4, launch_pdl=pdl)
    out = torch.empty((batch, length, 1024), dtype=torch.bfloat16, device=dev)
    ws = torch.empty((batch * nsplit * 128 * 64,), dtype=torch.float32, device=dev)
    wsl = torch.empty((batch * nsplit * 128,), dtype=torch.float32, device=dev)
    pt = data["page_table"]
    invf = state["inv_freq"] if cfg["rope_theta"] else state["zero_freq"]
    state["wv8"].wv_launch(q8, data["k_cache"], data["v_cache"], pt, data["seq_lens"], data["cache_loc"], qkv,
                           data["k_scale"], data["v_scale"], out, ws, wsl, batch, length, pt.stride(0), page, nsplit,
                           qkv.stride(0), cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E, RMS_EPS, variant,
                           cfg["window"], invf, int(bool(cfg["rope_theta"])), ws)
    return out


def _a9_gate(state):
    """Self-check of every adopted a9 route on its scored shape (synthetic, judge-shaped, tuned span): the layer with
    the route must agree with the same plan without it (h, cache rows, outputs on same-expert tokens); else the route
    is dropped for that bucket. Shape-derived only; nothing is kept but the plans."""
    dev = state["qkv_gate"].device
    lines = []
    for b, plan in state["plans"].items():
        for key, layer in (("a9_s", "sliding"), ("a9_f", "full")):
            if not plan.get(key):
                continue
            if _over_guard():
                plan[key] = 0
                lines.append(f"[a9] T{b}{layer[0]}: guard hit, route dropped")
                continue
            batch, q_len = SWEEP_SHAPES[b]
            ok, msg = False, "no run"
            try:
                data = _synthetic_input(batch, q_len, 80000 if layer == "full" else 4096, layer, dev,
                                        seed=9100 + b + (layer == "full"))
                if _attn_choice(state, data["config"], data["page_table"].shape, plan)[0] not in ("sl2", "wv8"):
                    raise RuntimeError("route not taken on the scored shape")
                ref = _snapshot(data, state, dict(plan, **{key: 0}))
                _, ok, msg = _run_checked(data, state, plan, ref)
                del data, ref
            except Exception as e:  # noqa: BLE001
                ok, msg = False, f"ERR {type(e).__name__}: {str(e)[:80]}"
            lines.append(f"[a9] T{b}{layer[0]} {plan[key][0]}{plan[key][1]}: {'ok' if ok else 'DROPPED'} {msg}")
            if not ok:
                plan[key] = 0
    torch.cuda.empty_cache()
    if lines:
        print("\n".join(lines), flush=True)

'''
PY = PY.replace("@@SL2@@", sl2).replace("@@WV8@@", wv8)
assert '"""' not in sl2 and '"""' not in wv8

anchor = "# ============================================================================ plans\n"
src = rep(src, anchor, PY + "\n" + anchor)

# ------------------------------------------------------------------ routing + layer
src = rep(src, '''    mode = plan["attn_sliding"] if cfg["window"] else plan["attn_full"]
    if mode == "fa3":
        return ("fa3",)''', '''    mode = plan["attn_sliding"] if cfg["window"] else plan["attn_full"]
    if mode == "fa3":
        return ("fa3",)
    a9 = _a9_choice(state, cfg, pt_shape, plan)
    if a9 is not None:
        return a9''')
src = rep(src, '''    if attn_c[0] in ("k1", "c1", "sl"):''', '''    if attn_c[0] in ("k1", "c1", "sl", "sl2", "wv8"):''')
src = rep(src, '''        if attn_c[0] == "sl":
            attn = _run_sl(data, qkv3, attn_c[1], state, pdl and bool(plan.get("sl_pdl", 0))).view(T, Q_SIZE)''',
          '''        if attn_c[0] == "sl":
            attn = _run_sl(data, qkv3, attn_c[1], state, pdl and bool(plan.get("sl_pdl", 0))).view(T, Q_SIZE)
        elif attn_c[0] == "sl2":
            attn = _run_sl2(data, qkv3, attn_c[1], state, pdl and bool(attn_c[2])).view(T, Q_SIZE)
        elif attn_c[0] == "wv8":
            attn = _run_wv8(data, qkv, attn_c[1], state, pdl).view(T, Q_SIZE)''')
src = rep(src, '''    a = dict(plan, sl=0, align="sglang",''', '''    a = dict(plan, sl=0, a9_s=0, a9_f=0, align="sglang",''')
src = rep(src, '''    state["sl"] = _sl_module() if SL_ENABLE and torch.cuda.get_device_capability(dev) >= (9, 0) else None''',
          '''    state["sl"] = _sl_module() if SL_ENABLE and torch.cuda.get_device_capability(dev) >= (9, 0) else None
    _a9_any = TUNE11 or any(p.get("a9_s") or p.get("a9_f") for p in DEFAULT_PLANS.values())
    _a9_kinds = {p.get(k)[0] for p in DEFAULT_PLANS.values() for k in ("a9_s", "a9_f") if p.get(k)}
    state["sl2"] = (_sl2_module() if _a9_any and (TUNE11 or "sl2" in _a9_kinds)
                    and torch.cuda.get_device_capability(dev) >= (9, 0) else None)
    state["wv8"] = (_wv8_module() if _a9_any and (TUNE11 or "wv8" in _a9_kinds)
                    and torch.cuda.get_device_capability(dev) >= (8, 9) else None)''')
# the a9 gate runs after the tuning blocks (frozen: on the frozen plans), before the warm-up
src = rep(src, '''    _warm_plans(state)
    torch.cuda.synchronize()
    if not TUNE:''', '''    if TUNE11 and (torch.cuda.get_device_capability(dev)[0] == 9 or TUNE11_FORCE_LOCAL):
        plans0o11 = {b: dict(p) for b, p in state["plans"].items()}
        try:
            _tune11(state)
        except Exception as e:  # noqa: BLE001
            print(f"[tune11] failed: {type(e).__name__}: {e}", flush=True)
            state["plans"] = plans0o11
        if not TUNE11_ADOPT:
            state["plans"] = plans0o11
    if any(p.get("a9_s") or p.get("a9_f") for p in state["plans"].values()):
        _a9_gate(state)
    _warm_plans(state)
    torch.cuda.synchronize()
    if not TUNE:''')

if mode == "frozen":
    a9p = sys.argv[4]
    plans = eval(a9p)  # noqa: S307 (our own [plans_o9] dict)
    blkp = ("\n# Round o9 FROZEN: attention-track r8 routes adopted in-layer (o9 tune check [plans_o9] line).\n"
            f"O9_PLANS = {plans!r}\n"
            "for _b, _u in O9_PLANS.items():\n    DEFAULT_PLANS[_b].update(_u)\n")
    src = rep(src, "\n\ndef _shrink_stages(plan, ns_max=2):", blkp + "\n\ndef _shrink_stages(plan, ns_max=2):")
    src = rep(src, "PREP_GUARD_S = 235.0", "PREP_GUARD_S = 360.0  # o9: + sl2 / wv8 builds (~65 s); the a9 gate respects it")
    src = rep(src, "# ============================================================================ API\n",
              "TUNE11 = False\nTUNE11_ADOPT = False\nTUNE11_FORCE_LOCAL = False\n\n\ndef _tune11(state):\n"
              "    raise RuntimeError(\"tuning code removed (frozen file)\")\n\n\n"
              "# ============================================================================ API\n")
else:
    # LAB12 router modes in _layer (tune file only; _rt 0 = kernel_fn's path, unchanged)
    i0 = src.index("    fork(side)\n    with torch.cuda.stream(side):\n        rch = plan[\"router\"]\n")
    i1 = src.index("    p = _gemm(a if fb else h, state[\"pooler\"], plan[\"pooler\"]")
    body = src[i0 + len("    fork(side)\n    with torch.cuda.stream(side):\n"):i1]
    assert body.count("            _lsk_run(rch[1], h, lst[\"router\"], N_EXPERTS, True, False, out=logits)") == 1
    body = body.replace(
        "        if (rch[0] == \"lsk\" and not fb and lst is not None and _lsk_x_ok(h)",
        "        if skip_gemm:\n            logits.copy_(state[\"_lab_logits\"][:T])\n"
        "        elif (rch[0] == \"lsk\" and not fb and lst is not None and _lsk_x_ok(h)")
    new = ("    rt = plan.get(\"_rt\", 0)  # LAB12 only (tune file): see _lab12\n"
           "    if rt == 4:\n        ids, tw, lids = (t_[:T] for t_ in state[\"_lab_rt\"])\n\n"
           "    def _rt_launch(skip_gemm):\n" + body.replace("\n        ", "\n        ") +
           "    if rt in (0, 1):\n        fork(side)\n        with torch.cuda.stream(side):\n            _rt_launch(rt == 1)\n"
           "    elif rt == 2:\n        _rt_launch(False)\n")
    src = src[:i0] + new + src[i1:]
    src = rep(src, '''    p = _gemm(a if fb else h, state["pooler"], plan["pooler"], state, pdl, plan["pf"], bnd=bnd + (s1,) if fb else None)
''', '''    p = _gemm(a if fb else h, state["pooler"], plan["pooler"], state, pdl, plan["pf"], bnd=bnd + (s1,) if fb else None)
    if rt == 3:
        _rt_launch(False)
''')
    src = rep(src, '''    if k1pdl:
        main.wait_stream(side)''', '''    if k1pdl and side in forked:
        main.wait_stream(side)''')
    src = rep(src, '''    if not k1pdl:
        main.wait_stream(side)''', '''    if not k1pdl and side in forked:
        main.wait_stream(side)''')
    tail = open(__file__.replace("make_o9.py", "tune11_tail.py")).read()
    src = rep(src, "# ============================================================================ API\n",
              tail + "\n# ============================================================================ API\n")
    src = rep(src, "PREP_GUARD_S = 235.0", "PREP_GUARD_S = 420.0  # o9 tune: sl2 + wv8 builds (~80 s) + TUNE11 + LAB12")
open(out_path, "w").write(src)
print("ok", out_path, len(src))
