"""o10d: o10c + the attention track's F-d full-verify TU routes (problems/attention_decode/cand_r10_frozen_d.py,
md5 614f41d1; their lab R10-4 67d1cefb: TU OVL s132 + merge_tu vs static + merge_t x1.021 at full v16 / x1.046 at
full v32, and 1.9-2.8x faster than the static split at MIXED spreads, where static WV9 lost to FA3 h128).

Changes (no existing kernel changed; one WV9 instantiation and one merge kernel added):
  1. _MT_CU / _MT_DECL = F-d's (merge_t + merge_tu; wv9m_launch(..., seq, window, tu_bn)), byte-identical to its
     _MT_CU (md5 318b9589; snapshot o10/merge_t_r10fd.cu).
  2. WV9_CFGS += X(128, 4, 2, 1, 32) (TU OVL, BN128) for sm_90a, emulation twin X(64, 3, 2, 1, 32) locally (as F-d).
  3. _wv9_usable: TU (VAR 32) only with batch <= 32, "t" and merge_t built (combined module); FUSE never.
  4. _run_wv9: TU partial slots ns + batch; merge condition as F-d (TU: batch <= 32; static: ns <= 16);
     wv9m_launch(..., seq_lens, window, tu_bn) with tu_bn = the BN actually compiled (_cid9(c) & 255: 128 on the H200
     = F-d's c[0]; locally the emulation twin's 64, so the TU merge recomputes the same split as the kernel).
  5. Routes: T128f / T256f a9_f = WV9 TU OVL s132 + merge_tu; a9_f_fb = o10b's static s8 / s4 + merge_t (which itself
     falls back to wv_merge if merge_t is missing).
usage: python make_o10d.py <cand_o10c_frozen.py> <merge_t_r10fd.cu> <out.py>"""
import sys

base_path, mt_path, out_path = sys.argv[1:4]
s = open(base_path).read()
mt_new = open(mt_path).read()
assert "'''" not in mt_new and "merge_tu" in mt_new


def rep(s, old, new, n=1):
    c = s.count(old)
    assert c == n, (c, old[:160])
    return s.replace(old, new)


# 1. merge source + declaration
i = s.index("_MT_CU = r'''") + len("_MT_CU = r'''")
j = s.index("'''", i)
s = s[:i] + mt_new + s[j:]
s = rep(s, '''_MT_DECL = ("void wv9m_launch(at::Tensor ws, at::Tensor wsl, at::Tensor qkv, at::Tensor vsc, at::Tensor out, "
            "int64_t B, int64_t L, int64_t nsplit, int64_t stride_tok, double eps);")''',
        '''_MT_DECL = ("void wv9m_launch(at::Tensor ws, at::Tensor wsl, at::Tensor qkv, at::Tensor vsc, at::Tensor out, "
            "int64_t B, int64_t L, int64_t nsplit, int64_t stride_tok, double eps, at::Tensor seq, int64_t window, "
            "int64_t tu_bn);")  # o10d: + merge_tu (attention F-d)''')
s = s.replace("# ---- o10b: WV9 merge_t (attention r10/merge_t.cu, verbatim)",
              "# ---- o10b/o10d: WV9 merge_t + merge_tu (attention F-d cand_r10_frozen_d.py's _MT_CU, verbatim)", 1)

# 2. TU OVL config
s = rep(s, '''#define WV9_CFGS(X) \\
  X(64, 6, 2, 1, 0) \\
  X(128, 4, 2, 0, 0)
''', '''#define WV9_CFGS(X) \\
  X(64, 6, 2, 1, 0) \\
  X(128, 4, 2, 0, 0) \\
  X(128, 4, 2, 1, 32)
''')
s = rep(s, '''#define WV9_CFGS(X) \\
  X(64, 3, 2, 1, 0) \\
  X(128, 1, 2, 0, 0)
''', '''#define WV9_CFGS(X) \\
  X(64, 3, 2, 1, 0) \\
  X(128, 1, 2, 0, 0) \\
  X(64, 3, 2, 1, 32)
''')

# 3. bounds
s = rep(s, '''            and page >= 1 and (page & (page - 1)) == 0 and not (c[4] & (16 | 32))''',
        '''            and page >= 1 and (page & (page - 1)) == 0 and not (c[4] & 16)
            and (not (c[4] & 32) or (cfg["batch"] <= 32 and len(wc) > 2 and wc[2] == "t" and _SWV["mod"] is not None
                                     and _WV9["mod"] is _SWV["mod"]))  # o10d: TU only with merge_tu''')

# 4. launch
s = rep(s, '''    mt = (len(wc) > 2 and wc[2] == "t" and ns <= 16 and not (c[4] & 32) and _SWV["mod"] is not None
          and _WV9["mod"] is _SWV["mod"])
''', '''    tu = bool(c[4] & 32)  # o10d: TU (token-uniform split): ns CTAs in total share the batch's tiles
    mt = (len(wc) > 2 and wc[2] == "t" and _SWV["mod"] is not None and _WV9["mod"] is _SWV["mod"]
          and ((tu and data["config"]["batch"] <= 32) or (not tu and ns <= 16)))
''')
s = rep(s, '''    ws = torch.empty((batch * ns * 128 * 64,), dtype=torch.float32, device=dev)
    wsl = torch.empty((batch * ns * 128,), dtype=torch.float32, device=dev)
    pt = data["page_table"]
    invf = state["inv_freq"] if cfg["rope_theta"] else state["zero_freq"]''',
        '''    nslot = ns + batch if tu else batch * ns  # o10d: TU has at most ns + batch partials
    ws = torch.empty((nslot * 128 * 64,), dtype=torch.float32, device=dev)
    wsl = torch.empty((nslot * 128,), dtype=torch.float32, device=dev)
    pt = data["page_table"]
    invf = state["inv_freq"] if cfg["rope_theta"] else state["zero_freq"]''')
s = rep(s, '''        _SWV["mod"].wv9m_launch(ws, wsl, qkv, data["v_scale"], out, batch, length, ns, qkv.stride(0), RMS_EPS)''',
        '''        _SWV["mod"].wv9m_launch(ws, wsl, qkv, data["v_scale"], out, batch, length, ns, qkv.stride(0), RMS_EPS,
                                data["seq_lens"], cfg["window"], (_cid9(c) & 255) if tu else 0)''')

# 5. routes
old = ("128: {'a9_f': ('wv9', (8, (128, 4, 2, 0, 0), 't'), 0)}, 256: {'a9_f': ('wv9', (4, (128, 4, 2, 0, 0), 't'), 0), ")
new = ("128: {'a9_f': ('wv9', (132, (128, 4, 2, 1, 32), 't'), 0), 'a9_f_fb': ('wv9', (8, (128, 4, 2, 0, 0), 't'), 0)}, "
       "256: {'a9_f': ('wv9', (132, (128, 4, 2, 1, 32), 't'), 0), 'a9_f_fb': ('wv9', (4, (128, 4, 2, 0, 0), 't'), 0), ")
s = rep(s, old, new)
s = rep(s, "o10c: T256s WV9 BN64 OVL s4 + merge_t\n", "o10c: T256s WV9 BN64 OVL s4 + merge_t; o10d: T128f/T256f TU OVL s132 + merge_tu\n")
open(out_path, "w").write(s)
print("wrote", out_path)
