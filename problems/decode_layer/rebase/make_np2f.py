"""Generate cand_vj_np2f.py = cand_vj_np2d.py (read only, md5-checked) + F1: boundary1 folded into the o-projection's sk2
epilogue at T <= 32 (fusion round; removing _boundary1 is worth up to +2.74 %, MEASURED 0253).

F1 reuses np2d's FUSE2 epilogue (B2Args, sk2b): _boundary1 is _boundary2's math with fg = f (no post-norm weight:
B2Args.gpost = null), the residual input `stream` (FP32) in place of s1, gate1 for the residual gate, g_preffn for the
next norm, and s1 (FP32) / h (BF16) as outputs. The o configs (o8h_r88 at TOKR 8 / 16, o32h_r100 at TOKR 32) run 256
CTAs, two per SM (288 threads x ~82 registers, ~65–85 KB shared memory each): cooperative launch, 32 epilogue columns
per CTA.

Per-call buffers: with F1 the _boundary1 kernel is gone, so F1's and F2's sums and barrier counters come from ONE
zero-filled buffer allocated at the start of kernel_fn (one memset node, before the qkv projection: the PDL edges of
the chain stay intact). Paths without that buffer (prepare's warm-up, the FA3 path) allocate it locally.
Prepare self-check (fused o + boundary1 vs dense o + _boundary1 at T 1, 3, 8, 12, 16, 24, 32): F1 off on any
mismatch or exception (F2 keeps its own check).
Extension names np2d_ -> np2f_.
usage: python3 problems/decode_layer/rebase/make_np2f.py
"""
import hashlib
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
SRC = HERE / "cand_vj_np2d.py"
OUT = HERE / "cand_vj_np2f.py"
NP2D_MD5 = "6fd09beacba98ebab481fe0a6301f4d4"
s = SRC.read_text()
if hashlib.md5(s.encode()).hexdigest() != NP2D_MD5:
    sys.exit("cand_vj_np2d.py is not the np2d this generator was written for")


def sub(old, new, count=1):
    global s
    c = s.count(old)
    if c != count:
        sys.exit(f"{c}x (want {count}): {old[:110]!r}")
    s = s.replace(old, new)


sub("# Changes by team NotPellew (cand_vj_np2d = cand_vj_np2c + F2 boundary2 in the unpooler epilogue, rebase/make_np2d.py;\n",
    "# Changes by team NotPellew (cand_vj_np2f = np2d + F1 boundary1 in the o-projection epilogue, rebase/make_np2f.py;\n"
    "# np2d = cand_vj_np2c + F2 boundary2 in the unpooler epilogue, rebase/make_np2d.py;\n")
# (np2d's F2 epilogue already treats a null gpost as 1)
# dispatch: the o configs too
sub('NP2D_F2_CFG = {"slice8_r192": (8,), "unpooler32_r144": (16, 32)}\n',
    'NP2D_F2_CFG = {"slice8_r192": (8,), "unpooler32_r144": (16, 32)}\n'
    '# NotPellew np2f F1: the o projection with _boundary1 in its epilogue (256 CTAs, two per SM)\n'
    'NP2F_F1 = True\n'
    'NP2F_F1_CFG = {"o8h_r88": (8, 16), "o32h_r100": (32,)}\n')
sub("        for tokr in NP2D_F2_CFG.get(name, ()):\n",
    "        for tokr in NP2D_F2_CFG.get(name, ()) + NP2F_F1_CFG.get(name, ()):\n")
# Python launcher
sub('''def bfp_fused_pooler_router(x, state):''', '''def bfp_fused_o_b1(o_in, state, stream, gate1, gpre, sums, cnt):
    """NotPellew np2f F1: the o projection (bf16_proj sk2, m <= 32) with _boundary1 in its epilogue. o_in [T, 1024] bf16
    -> (s1 [T, 8192] fp32, h [T, 8192] bf16); sums [T, 4] fp32 and cnt [1] int32 zero-filled earlier in the call."""
    T = o_in.shape[0]
    name = bfp__sk2_name("o", T)
    ci, wstream, tab, pmax, b4, n_rows = state["sk2"][name]
    f = torch.empty((T, 8192), dtype=torch.bfloat16, device=o_in.device)
    s1 = torch.empty((T, 8192), dtype=torch.float32, device=o_in.device)
    h = torch.empty((T, 8192), dtype=torch.bfloat16, device=o_in.device)
    none = torch.empty(0, dtype=torch.bfloat16, device=o_in.device)
    ext = bfp__get_ext()
    ext.sk2_set_pdl(bfp_SK2_PDL)
    ext.sk2b(wstream, o_in, f, tab, pmax, b4, T, 8192, 1024, ci, bfp__sk2_tokr(T), stream, gate1, none, gpre, sums, cnt, s1, h)
    return s1, h


def bfp_fused_pooler_router(x, state):''')
# use rule, zero buffer, self-check
sub('''def _np2d_f2_check(st):''', '''def _np2f_f1_use(state, T):
    """NotPellew np2f F1 applies where the o projection runs bf16_proj (as dense() would pick it) and prepare's check passed."""
    if not NP2F_F1 or T > BFP_MAX_T or state.get("bfp") is None or not state.get("np2f_f1_ok"):
        return False
    mmp_ = state.get("mm_pick", {})
    return mmp_.get((T, "o"), mmp_.get((_bucket(T), "o"), False)) == "bfp"


def _np2f_zero_buf(state, T, dev):
    """NotPellew np2f: one zero-filled buffer for F1's and F2's per-call sums and barrier counters (one memset node)."""
    if _np2f_f1_use(state, T) or _np2d_f2_use(state, T):
        return torch.zeros((8 * T + 2,), device=dev, dtype=torch.float32)
    return None


def _np2f_f1_check(st):
    """NotPellew np2f F1: fused o + boundary1 against the dense o + _boundary1 on random inputs; off on mismatch."""
    st["np2f_f1_ok"] = False
    if not NP2F_F1 or st.get("bfp") is None:
        return
    dev = st["gate1"].device
    g = torch.Generator(device=dev).manual_seed(4723)
    worst = 0.0
    try:
        for T in (1, 3, 8, 12, 16, 24, 32):
            o_in = (torch.randn((T, 1024), generator=g, device=dev) * 0.1).to(torch.bfloat16)
            stream = torch.randn((T, HIDDEN), generator=g, device=dev) * 2.0
            P = _bfp_gemm(st, "o", o_in, T, HIDDEN, 1024).view(1, T, HIDDEN)
            s1r = torch.empty((T, HIDDEN), device=dev, dtype=torch.float32)
            hr = torch.empty((T, HIDDEN), device=dev, dtype=torch.bfloat16)
            _boundary1[(T,)](P, 1, T, stream, st["gate1"], st["gate1"], st["g_preffn"], s1r, hr, num_warps=16)
            zb = torch.zeros((4 * T + 1,), device=dev, dtype=torch.float32)
            s1f, hf = bfp_fused_o_b1(o_in, st["bfp"], stream, st["gate1"], st["g_preffn"], zb[:4 * T].view(T, 4),
                                     zb[4 * T:].view(torch.int32))
            torch.cuda.synchronize()
            e1 = float((s1f - s1r).norm() / s1r.norm())
            e2 = float((hf.float() - hr.float()).norm() / hr.float().norm())
            worst = max(worst, e1, e2)
            if not (e1 < 1e-3 and e2 < 2e-2):
                print(f"[np2f] F1 check T={T}: rel s1 {e1:.2e}, h {e2:.2e}: F1 off", flush=True)
                return
        st["np2f_f1_ok"] = True
        _np_warm(st)
    except Exception as ex:  # noqa: BLE001
        st["np2f_f1_ok"] = False
        print("[np2f] F1 check failed, F1 off:", repr(ex)[:200], flush=True)
        return
    finally:
        _bfp_pdl(1)
    print(f"[np2f] F1 on (fused o projection + boundary1, T <= 32), worst rel {worst:.1e}", flush=True)


def _np2d_f2_check(st):''')
sub("    _np2d_f2_check(st)   # NotPellew np2d F2 (before v18's warm-up re-runs the post-attention path)\n",
    "    _np2d_f2_check(st)   # NotPellew np2d F2 (before v18's warm-up re-runs the post-attention path)\n"
    "    _np2f_f1_check(st)   # NotPellew np2f F1\n")
# _after_attention: zero buffer, F1 at the o projection, F2 sums from the buffer
sub('''def _after_attention(data, state, o_in, gate, T):''', '''def _after_attention(data, state, o_in, gate, T, zb=None):''')
sub('''    f2 = _np2d_f2_use(state, T) and not v2   # NotPellew np2d F2: the unpooler + boundary2 in one kernel
    b2s = torch.empty((T, 4), **f32) if f2 else None
    b2c = torch.empty((1,), device=dev, dtype=torch.int32) if f2 else None
    if v2:''', '''    f2 = _np2d_f2_use(state, T) and not v2   # NotPellew np2d F2: the unpooler + boundary2 in one kernel
    f1 = _np2f_f1_use(state, T) and not v2 and gate is None   # NotPellew np2f F1: the o projection + boundary1
    if (f1 or f2) and zb is None:
        zb = torch.zeros((8 * T + 2,), **f32)   # (warm-up / FA3 paths; kernel_fn allocates it before the qkv projection)
    b1s = zb[:4 * T].view(T, 4) if f1 else None
    b1c = zb[8 * T:8 * T + 1].view(torch.int32) if f1 else None
    b2s = zb[4 * T:8 * T].view(T, 4) if f2 else None
    b2c = zb[8 * T + 1:8 * T + 2].view(torch.int32) if f2 else None
    if f1:   # NotPellew np2f F1: one launch, _boundary1 in the o projection's epilogue
        _bfp_pdl(T)
        s1, h = bfp_fused_o_b1(o_in, state["bfp"], data["stream"], state["gate1"], state["g_preffn"], b1s, b1c)
    elif v2:''')
sub('''                         num_warps=16, USE_PDL=_pdl(T), launch_pdl=_pdl(T), B2S=b2s, B2C=b2c, ZB2=f2)''',
    '''                         num_warps=16, USE_PDL=_pdl(T), launch_pdl=_pdl(T))   # (np2f: the F2 sums are zero-filled already)''')
# kernel_fn: the buffer before the qkv projection (agent attention path)
sub('''    if agent_attn:
        # fused decode attention (QK-norm, RoPE, cache write, split-KV, merge, rmsnorm * sigmoid(gate))''', '''    if agent_attn:
        zb = _np2f_zero_buf(state, T, data["attn_input"].device)   # NotPellew np2f: F1 / F2 sums (one memset, first node)
        # fused decode attention (QK-norm, RoPE, cache write, split-KV, merge, rmsnorm * sigmoid(gate))''')
sub('''        return _after_attention(data, state, o_in, None, T)
    dev = data["attn_input"].device''', '''        return _after_attention(data, state, o_in, None, T, zb)
    dev = data["attn_input"].device''')
sub('name=f"np2d_', 'name=f"np2f_', 3)
OUT.write_text(s)
print(f"wrote {OUT} {len(s.encode())} bytes md5 {hashlib.md5(s.encode()).hexdigest()}")
