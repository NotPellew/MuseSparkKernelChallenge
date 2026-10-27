"""o10b: port of the attention track's r10 merge_t (problems/attention_decode/r10/merge_t.cu, verbatim) into the decode
layer's WV9 routes at T128f / T256f (static splits s8 / s4).

merge_t = WV9 split merge with ONE WARP per row (B*L*2 CTAs = one wave) instead of wv9::wv_merge's one 256-thread CTA
per row (B*L*16 CTAs = 2-4 waves after wv9_kernel; ~12 / ~22 us of tail at full v16 / v32 in the attention profile
c94d30f8). Same math and the same PDL contract: only inputs before griddepcontrol.wait (the gate row of the qkv GEMM
output, complete before wv9_kernel starts in the layer, and v_scale); ws / wsl by ld.global.cg asm volatile after it.

Changes (no existing kernel source changed):
  1. _MT_CU / _MT_DECL (verbatim merge_t.cu) appended to the o9i combined SL + WV8 + WV9 build (_swv_module): no extra
     load_inline build, no prepare-time cost beyond one small kernel. If the combined build fails, the separate builds
     run as before and merge_t is unavailable (routes then use wv_merge, i.e. o10a's path).
  2. _wv9_usable / _run_wv9 accept a 3-element wv9 config (ns, cfg, "t"); "t" + ns <= 16 + static split + merge_t
     built -> wv9_launch(..., nomerge=1) then wv9m_launch(ws, wsl, qkv, v_scale, out, B, L, ns, qkv.stride(0), eps).
  3. O9H_PLANS: T128 a9_f / T256 a9_f wv9 entries get "t" (T8f s132 > 16 keeps wv_merge).
usage: python make_o10b.py <base frozen.py (o10a)> <merge_t.cu> <out.py>"""
import sys

base_path, mt_path, out_path = sys.argv[1:4]
s = open(base_path).read()
mt = open(mt_path).read()
assert "'''" not in mt and "wv9m_launch" in mt


def rep(s, old, new, n=1):
    c = s.count(old)
    assert c == n, (c, old[:160])
    return s.replace(old, new)


# 1. merge_t source + declaration, placed right before the o9i combined-build block
block = ("# ---- o10b: WV9 merge_t (attention r10/merge_t.cu, verbatim): one warp per row, one wave; built into _swv_module\n"
         "_MT_CU = r'''" + mt + "'''\n"
         "_MT_DECL = (\"void wv9m_launch(at::Tensor ws, at::Tensor wsl, at::Tensor qkv, at::Tensor vsc, at::Tensor out, \"\n"
         "            \"int64_t B, int64_t L, int64_t nsplit, int64_t stride_tok, double eps);\")\n\n\n")
s = rep(s, "# ---- o9i: SL v1 + WV8 + WV9 as one extension (prepare time; no kernel change)\n",
        block + "# ---- o9i: SL v1 + WV8 + WV9 as one extension (prepare time; no kernel change)\n")

s = rep(s, '''            cu = _SL_CU + "\\n" + _WV8_CU + "\\n" + _WV9_CU
            tag = _ms_hashlib.sha1((cu + arch).encode()).hexdigest()[:12]
            t0 = time.time()
            mod = load_inline(name=f"dl_swv_{tag}", cpp_sources=_SL_DECL + "\\n" + _WV8_DECL + "\\n" + _WV9_DECL,
                              cuda_sources=cu, functions=["sl_launch", "sl_clusters", "wv_launch", "wv9_launch",
                                                          "wv9_cfgs"], extra_cuda_cflags=flags, verbose=False)''',
        '''            cu = _SL_CU + "\\n" + _WV8_CU + "\\n" + _WV9_CU + "\\n" + _MT_CU  # o10b: + merge_t
            tag = _ms_hashlib.sha1((cu + arch).encode()).hexdigest()[:12]
            t0 = time.time()
            mod = load_inline(name=f"dl_swv_{tag}",
                              cpp_sources=_SL_DECL + "\\n" + _WV8_DECL + "\\n" + _WV9_DECL + "\\n" + _MT_DECL,
                              cuda_sources=cu, functions=["sl_launch", "sl_clusters", "wv_launch", "wv9_launch",
                                                          "wv9_cfgs", "wv9m_launch"], extra_cuda_cflags=flags,
                              verbose=False)''')
s = rep(s, '''            print(f"[swv] SL + WV8 + WV9 built as one module in {time.time() - t0:.1f}s "''',
        '''            print(f"[swv] SL + WV8 + WV9 + merge_t built as one module in {time.time() - t0:.1f}s "''')

# 2. 3-element wv9 configs
s = rep(s, '''    """WV9 bounds as the attention track's _wv9_ok (+ full layers only, no FUSE/TU variants in the layer)."""
    ns, c = wc
''', '''    """WV9 bounds as the attention track's _wv9_ok (+ full layers only, no FUSE/TU variants in the layer)."""
    ns, c = wc[0], wc[1]
''')
s = rep(s, '''    """WV9 on the plain qkv GEMM output [T, 2304]; the layer's _qkv_post_kernel writes q8 and the new cache rows."""
    ns, c = wc
''', '''    """WV9 on the plain qkv GEMM output [T, 2304]; the layer's _qkv_post_kernel writes q8 and the new cache rows."""
    ns, c = wc[0], wc[1]
    # o10b: "t" = merge_t (warp per row, one wave) after the main kernel instead of wv_merge (needs the combined build)
    mt = (len(wc) > 2 and wc[2] == "t" and ns <= 16 and not (c[4] & 32) and _SWV["mod"] is not None
          and _WV9["mod"] is _SWV["mod"])
''')
s = rep(s, '''                            cfg["window"], invf, int(bool(cfg["rope_theta"])), ws, 0)
    return out
''', '''                            cfg["window"], invf, int(bool(cfg["rope_theta"])), ws, int(mt))
    if mt:
        _SWV["mod"].wv9m_launch(ws, wsl, qkv, data["v_scale"], out, batch, length, ns, qkv.stride(0), RMS_EPS)
    return out
''')

# 3. routes
s = rep(s, "128: {'a9_f': ('wv9', (8, (128, 4, 2, 0, 0)), 0)}, 256: {'a9_f': ('wv9', (4, (128, 4, 2, 0, 0)), 0)}}",
        "128: {'a9_f': ('wv9', (8, (128, 4, 2, 0, 0), 't'), 0)}, 256: {'a9_f': ('wv9', (4, (128, 4, 2, 0, 0), 't'), 0)}}"
        "  # o10b: merge_t at T128f / T256f")
open(out_path, "w").write(s)
print("wrote", out_path)
