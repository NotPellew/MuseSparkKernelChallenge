"""Round 12 lab CHECK file 4 = R12-3 (never submit): <base> (cand_r12_frozen_b.py, unchanged) + an appended import-time lab of
the r13 swap-AB decode tile SW (r12/mk_sl13.py over the PIPE source; config element 7, push bit 2), judge-like and paired
vs the base's routes (each variant captured ONCE as a CUDA graph; every replay: fresh inputs, 512 MB flush, rotated
order, reference-checked against an FP32 reference with bf16 queries (SL keeps q in f16) and bitwise vs the route).
One extra build: the PIPE source (namespace sl12) + the same source with -DSL_PROF (namespace sl12p: 12 globaltimer
stamps per CTA). ctl = the route's config on the sl12 module (identical SASS to the board's, so ctl ~ 1.000).
usage: python r12/mk_r12lab2.py <base.py> <out.py>
"""
import hashlib
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mk_sl12 import sl12  # noqa: E402
from mk_sl13 import sl13  # noqa: E402
from mk_wv9pw import wv9pw, PRE_RB  # noqa: E402

base_p, out_p = sys.argv[1:3]
base = open(base_p).read()
assert "_LAB12" not in base and "_R11_UP" in base and "SL_PROF" in base
i = base.index('_SL_CU = r"""') + len('_SL_CU = r"""')
j = base.index('"""', i)
cu12 = base[i:j]
cu12 = sl13(cu12 if "r12 PIPE" in cu12 else sl12(cu12))
assert '"""' not in cu12 and "'''" not in cu12

i9 = base.index("_WV9_CU = r'''") + len("_WV9_CU = r'''")
j9 = base.index("'''", i9)
w9 = wv9pw(base[i9:j9])
o9 = w9[w9.index("#define WV9_CFGS(X)"):w9.index("void wv9_launch(")]
w9 = w9.replace(o9, "#define WV9_CFGS(X) \\\n  X(64, 6, 2, 1, 31232) \\\n  X(128, 4, 2, 1, 31520) \\\n  X(128, 4, 2, 0, 21248)\n\n#ifdef WV_EMU\n"
                "#undef WV9_CFGS\n#define WV9_CFGS(X) \\\n  X(64, 3, 2, 1, 31232) \\\n  X(64, 3, 2, 1, 31520) \\\n  X(128, 1, 2, 0, 21248)\n#endif\n\n")
w9 = (w9.replace("namespace wv9 {", "namespace wv9x {").replace("}  // namespace wv9", "}  // namespace wv9x")
      .replace("wv9::", "wv9x::").replace("wv9_launch", "wv9x_launch").replace("wv9_cfgs", "wv9x_cfgs").replace("wv9_go", "wv9x_go"))
assert "'''" not in w9 and '"""' not in w9
lab1 = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "mk_r12lab1.py")).read()
t1 = lab1[lab1.index("tail = r'''") + len("tail = r'''"):lab1.index("\n'''\nsrc = ")]


def grab(name):
    m = re.search(r"\ndef " + name + r"\(.*?(?=\n\n\n)", t1, re.S)
    assert m, name
    return m.group(0).lstrip("\n")


helpers = "\n\n\n".join(grab(n) for n in ["_l12_lengths", "_l12_meta", "_l12_data", "_l12_refresh", "_l12_ref",
                                          "_l12_err", "_l12_capture", "_l12_slp_read", "_l12_med"])
# SL keeps q in f16: reference with the bf16 queries the judge's reference uses (not E4M3-rounded)
assert helpers.count("        q = q.to(FP8).float() * cfg[\"qk_scale_factor\"]\n") == 1
helpers = helpers.replace("        q = q.to(FP8).float() * cfg[\"qk_scale_factor\"]\n",
                          "        q = (q.to(FP8).float() if qf8 else q.float()) * cfg[\"qk_scale_factor\"]  # SL keeps q in f16, WV9 E4M3\n")
assert helpers.count("def _l12_ref(data, bs):") == 1
helpers = helpers.replace("def _l12_ref(data, bs):", "def _l12_ref(data, bs, qf8=False):")

tail = r'''

# ======== appended (CHECK ONLY, never submit): round-12 attention lab 4 (R12-3) -- swap-AB decode tile (SW) + PDL pre -> WV9 (PW)
# Everything above is cand_r12_frozen_b.py, unchanged. Nothing here is used by kernel_fn. Inert on other GPUs.
import hashlib  # noqa: E402

_SL12_CU = r"""@@CU12@@"""
_WV9PW_CU = r"""@@W9@@"""


def _l12b_sources():
    a = _SL12_CU
    a = (a.replace("namespace sl {", "namespace sl12 {").replace("}  // namespace sl\n", "}  // namespace sl12\n")
         .replace("sl::", "sl12::").replace("void sl_launch(", "void sl12_launch(")
         .replace("int64_t sl_clusters(", "int64_t sl12_clusters(").replace("void sl_prof_set(", "void sl12_prof_set(")
         .replace("g_sl_prof", "g_sl12_prof").replace("sl_attr", "sl12_attr").replace("sl_cfg", "sl12_cfg")
         .replace("sl_go", "sl12_go").replace("sl_occ", "sl12_occ"))
    b = "#define SL_PROF 1\n" + _SL12_CU
    # r12 lab 3: fine stamps 12-15 inside the final merge / epilogue (PROF copy only)
    for o_, n_ in (("    const float mu = M == NEG_INF ? 0.f : M;\n    float den = 0.f;\n",
                    "    const float mu = M == NEG_INF ? 0.f : M;\n    STAMP(12);\n    float den = 0.f;\n"),
                   ("    const float inv = den > 0.f ? (ncl == 1 ? vsc : 1.f) * __frcp_rn(den) : 0.f;\n",
                    "    STAMP(13);\n    const float inv = den > 0.f ? (ncl == 1 ? vsc : 1.f) * __frcp_rn(den) : 0.f;\n"),
                   ("  ss += __shfl_xor_sync(0xffffffffu, ss, 4);\n  if (mlive) {\n",
                    "  ss += __shfl_xor_sync(0xffffffffu, ss, 4);\n  STAMP(14);\n  if (mlive) {\n")):
        assert b.count(o_) == 1, o_
        b = b.replace(o_, n_)
    b = (b.replace("namespace sl {", "namespace sl12p {").replace("}  // namespace sl\n", "}  // namespace sl12p\n")
         .replace("sl::", "sl12p::").replace("void sl_launch(", "void sl12p_launch(")
         .replace("int64_t sl_clusters(", "int64_t sl12p_clusters(").replace("void sl_prof_set(", "void sl12p_prof_set(")
         .replace("g_sl_prof", "g_sl12p_prof").replace("sl_attr", "sl12p_attr").replace("sl_cfg", "sl12p_cfg")
         .replace("sl_go", "sl12p_go").replace("sl_occ", "sl12p_occ"))
    # the second copy redefines the macros of the first (same values): undefine them in between
    b = "#undef DEVI\n#undef NEG_INF\n#undef STAMP\n" + b
    decl = _WV9_DECL.replace("wv9_launch", "wv9x_launch").replace("wv9_cfgs", "wv9x_cfgs") + "\n"
    for pre in ("sl12", "sl12p"):
        decl += (_SL_DECL.replace("void sl_launch(", f"void {pre}_launch(").replace("int64_t sl_clusters(", f"int64_t {pre}_clusters(")
                 + f"\nvoid {pre}_prof_set(at::Tensor buf);\n")
    return _WV9PW_CU + "\n" + a + "\n" + b, decl


_L12B = {"mod": None, "err": None}


def _l12b_module():
    if _L12B["mod"] is None and _L12B["err"] is None:
        try:
            from torch.utils.cpp_extension import load_inline

            cu, decl = _l12b_sources()
            arch, flags = _m_flags()
            tag = hashlib.sha1((cu + arch).encode()).hexdigest()[:12]
            t0 = time.time()
            _L12B["mod"] = load_inline(name=f"ad_l12b_{tag}", cpp_sources=decl, cuda_sources=cu,
                                       functions=["sl12_launch", "sl12_clusters", "sl12_prof_set", "sl12p_launch",
                                                  "sl12p_clusters", "sl12p_prof_set", "wv9x_launch", "wv9x_cfgs"],
                                       extra_cuda_cflags=flags, verbose=False)
            _L12B["cfgs"] = set(int(x) for x in _L12B["mod"].wv9x_cfgs())
            print(f"LAB12B module built in {time.time() - t0:.1f}s (SL SW/PIPE + PROF, WV9 PW x{len(_L12B['cfgs'])})", flush=True)
        except Exception as e:  # noqa: BLE001
            _L12B["err"] = f"{type(e).__name__}: {str(e)[-600:]}"
            print(f"LAB12B module build failed: {_L12B['err']}", flush=True)
    return _L12B["mod"]


def _sl12_geom(dev, length, window, max_tok, ns, pad, nw=8, ncl=1, push=0, pipe=0, sw=0, pre="sl12"):
    """_sl_geom of the base with the PIPE barrier region (8 * (maxt + 1) bytes after q / the push staging)."""
    nw = nw if (nw == 16 and length > 1) or (nw == 3 and length == 1) else 8
    ncl = max(1, int(ncl))
    push = int(bool(push))
    pipe = int(bool(pipe)) and length == 1 and nw == 8
    sw = int(bool(sw)) and length == 1 and nw == 8
    mod = _L12B["mod"]
    if mod is None or ncl > 192:
        return None
    clusters = getattr(mod, f"{pre}_clusters")
    ver = length > 1
    r = 128 if ver else 16
    ntile = -(-(min(window - 1, max_tok) + length) // 32) if window else -(-max_tok // 32)
    optin = _dev_state(dev).setdefault("optin", torch.cuda.get_device_properties(dev).shared_memory_per_block_optin)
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
        smem = qs_off + r * 128 + ((r + 16) * 65 * 4 + 16 if push else 0) + (8 * (maxt + 1) if pipe else 0)
        smem = max(smem, pad)
        if smem <= optin and clusters(length, n, smem, nw) > 0:
            return (n, smem, qs_off, nw, ncl, push, pipe, sw)
    return None


def _run_sl12(data, sc, pre="sl12", prof=None):
    """_run_sl on the lab module; sc = (ns, pad, nw, ncl, push, pipe, sw)."""
    cfg = data["config"]
    batch, length, page, window = cfg["batch"], cfg["q_len"], cfg["page_size"], cfg["window"]
    qkv = data["qkv"]
    dev = qkv.device
    pt = data["page_table"]
    g = _sl12_geom(dev, length, window, pt.shape[1] * page, sc[0], sc[1], sc[2] if len(sc) > 2 else 8,
                   sc[3] if len(sc) > 3 else 1, sc[4] if len(sc) > 4 else 0, sc[5] if len(sc) > 5 else 0,
                   sc[6] if len(sc) > 6 else 0, pre)
    ns, smem, qs_off, nw, ncl, push, pipe, sw = g
    invf = _inv_freq(_dev_state(dev), cfg["rope_theta"], dev)
    out = torch.empty((batch, length, 1024), dtype=torch.bfloat16, device=dev)
    if ncl > 1:
        rows = 16 if length == 1 else 128
        ws = torch.empty((batch * ncl * rows * 64,), dtype=torch.float32, device=dev)
        wsl = torch.empty((batch * ncl * rows,), dtype=torch.float32, device=dev)
    else:
        ws = wsl = out
    m = _L12B["mod"]
    if prof is not None:
        getattr(m, f"{pre}_prof_set")(prof)
    getattr(m, f"{pre}_launch")(qkv, data["k_cache"], data["v_cache"], pt, data["seq_lens"], data["cache_loc"],
                                data["k_scale"], data["v_scale"], invf, out, batch, length, qkv.stride(1), pt.stride(0),
                                page, window if window else 1 << 30, ns, smem, qs_off,
                                cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E, RMS_EPS, nw, ws, wsl, ncl,
                                push | (pipe << 1) | (sw << 2))
    if prof is not None:
        getattr(m, f"{pre}_prof_set")(torch.empty(0, dtype=torch.int64, device=dev))
    return out


def _run_pw(data, wc, tok):
    """_run_wv9 with the blocked + triggering pre-kernel and a WV9 config of the lab module (PW: PDL-launched)."""
    ns, c = wc[0], wc[1]
    cfg = data["config"]
    batch, length, page = cfg["batch"], cfg["q_len"], cfg["page_size"]
    mt = (len(wc) > 2 and wc[2] == "t" and _mt_ok()
          and ((c[4] & 32 and batch <= 32) or (not (c[4] & 32) and ns <= 16)))
    qkv = data["qkv"]
    dev = qkv.device
    q8 = _pre_rb(data, tok)
    out = torch.empty((batch, length, 1024), dtype=torch.bfloat16, device=dev)
    nslot = ns + batch if c[4] & 32 else batch * ns
    ws = torch.empty((nslot * 128 * 64,), dtype=torch.float32, device=dev)
    wsl = torch.empty((nslot * 128,), dtype=torch.float32, device=dev)
    pt = data["page_table"]
    _L12B["mod"].wv9x_launch(q8, data["k_cache"], data["v_cache"], pt, data["seq_lens"], data["cache_loc"], qkv,
                             data["k_scale"], data["v_scale"], out, ws, wsl, batch, length, pt.stride(0), page, ns,
                             qkv.stride(1), cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E, RMS_EPS, _cid9(c),
                             cfg["window"], _inv_freq(_dev_state(dev), cfg["rope_theta"], dev), int(bool(cfg["rope_theta"])),
                             ws, int(mt))
    if mt:
        _M2["mod"].wv9m_launch(ws, wsl, qkv, data["v_scale"], out, batch, length, ns, qkv.stride(1), RMS_EPS,
                               data["seq_lens"], cfg["window"], (_cid9(c) & 255) if c[4] & 32 else 0)
    return out


def _run_rb(data, wc, tok):
    """the board's WV9 route with the blocked pre-kernel only (no PDL): isolates the pre-kernel change."""
    ns, c = wc[0], _r11_up(wc[1], data)
    cfg = data["config"]
    batch, length, page = cfg["batch"], cfg["q_len"], cfg["page_size"]
    mt = (len(wc) > 2 and wc[2] == "t" and _mt_ok()
          and ((c[4] & 32 and batch <= 32) or (not (c[4] & 32) and ns <= 16)))
    qkv = data["qkv"]
    dev = qkv.device
    q8 = _pre_rb(data, tok)
    out = torch.empty((batch, length, 1024), dtype=torch.bfloat16, device=dev)
    nslot = ns + batch if c[4] & 32 else batch * ns
    ws = torch.empty((nslot * 128 * 64,), dtype=torch.float32, device=dev)
    wsl = torch.empty((nslot * 128,), dtype=torch.float32, device=dev)
    pt = data["page_table"]
    _WV9["mod"].wv9_launch(q8, data["k_cache"], data["v_cache"], pt, data["seq_lens"], data["cache_loc"], qkv,
                           data["k_scale"], data["v_scale"], out, ws, wsl, batch, length, pt.stride(0), page, ns,
                           qkv.stride(1), cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E, RMS_EPS, _cid9(c),
                           cfg["window"], _inv_freq(_dev_state(dev), cfg["rope_theta"], dev), int(bool(cfg["rope_theta"])),
                           ws, int(mt))
    if mt:
        _M2["mod"].wv9m_launch(ws, wsl, qkv, data["v_scale"], out, batch, length, ns, qkv.stride(1), RMS_EPS,
                               data["seq_lens"], cfg["window"], (_cid9(c) & 255) if c[4] & 32 else 0)
    return out


@@HELPERS@@


def _l12_slp_read16(pb, ncta):
    """min / max over CTAs of stamps 0-14 (us from the earliest start); 12-14 = the fine epilogue stamps (0 = not reached)."""
    v = pb.view(-1, 16)[:ncta, :15].cpu()
    if bool((v[:, 0] == 0).any()) or bool((v[:, 11] == 0).any()):
        return None
    t0 = int(v[:, 0].min())
    d = (v - t0).double() / 1e3
    out = []
    for i in range(15):
        col = d[:, i][v[:, i] != 0]
        out.append((float(col.min()), float(col.max())) if col.numel() else (float("nan"), float("nan")))
    return out


# (tag, batch, ctx, q_len, spread, sliding, reps, variants (name, sc = (ns, pad, nw, ncl, push, pipe), prof?))
_L12B_SHAPES = [
    ("sd1", 1, 80000, 1, "fixed", True, 120,
     [("ctl", (16, 0, 8, 1, 1, 0, 0), False), ("SW", (16, 0, 8, 1, 1, 0, 1), False), ("SWn8", (8, 0, 8, 1, 1, 0, 1), False),
      ("SWQn8", (8, 0, 8, 1, 1, 1, 1), False), ("SWn12", (12, 0, 8, 1, 1, 0, 1), False), ("SWPROF", (16, 0, 8, 1, 1, 0, 1), True),
      ("PROF", (16, 0, 8, 1, 1, 0, 0), True)]),
    ("sv16", 16, 80000, 8, "agentic", True, 100,
     [("RB8", ("rb", 8), False), ("PW8", ("pw", 8), False), ("PW4", ("pw", 4), False)]),
    ("fd1", 1, 80000, 1, "fixed", False, 100,
     [("ctl", (2, 0, 8, 66, 1, 1, 0), False), ("SWQ", (2, 0, 8, 66, 1, 1, 1), False), ("SWQn1c132", (1, 0, 8, 132, 1, 1, 1), False),
      ("SWQn2c132", (2, 0, 8, 132, 1, 1, 1), False), ("SWn2c132", (2, 0, 8, 132, 1, 0, 1), False), ("SWQn2c44", (2, 0, 8, 44, 1, 1, 1), False),
      ("SWQPROF", (2, 0, 8, 66, 1, 1, 1), True)]),
    ("sv32", 32, 80000, 8, "agentic", True, 100,
     [("RB8", ("rb", 8), False), ("PW8", ("pw", 8), False), ("PW4", ("pw", 4), False)]),
    ("sd16", 16, 80000, 1, "agentic", True, 100,
     [("ctl", (6, 0, 8, 1, 1, 0, 0), False), ("SW", (6, 0, 8, 1, 1, 0, 1), False), ("SWQ", (6, 0, 8, 1, 1, 1, 1), False),
      ("SWn4", (4, 0, 8, 1, 1, 0, 1), False), ("SWn8", (8, 0, 8, 1, 1, 0, 1), False), ("SWPROF", (6, 0, 8, 1, 1, 0, 1), True)]),
    ("fv1", 1, 80000, 8, "fixed", False, 80, [("RB8", ("rb", 8), False), ("PW8", ("pw", 8), False)]),
    ("sd32", 32, 80000, 1, "agentic", True, 100,
     [("ctl", (7, 0, 8, 1, 1, 0, 0), False), ("SW", (7, 0, 8, 1, 1, 0, 1), False), ("SWQ", (7, 0, 8, 1, 1, 1, 1), False),
      ("SWn6", (6, 0, 8, 1, 1, 0, 1), False), ("SWn8", (8, 0, 8, 1, 1, 0, 1), False), ("SWPROF", (7, 0, 8, 1, 1, 0, 1), True)]),
    ("fv16", 16, 80000, 8, "agentic", False, 40, [("RB8", ("rb", 8), False), ("PW8", ("pw", 8), False), ("PW4", ("pw", 4), False)]),
    ("fv32", 32, 80000, 8, "agentic", False, 30, [("PW8", ("pw", 8), False), ("PW4", ("pw", 4), False)]),
    ("sd2", 2, 80000, 1, "agentic", True, 50, [("SW", (16, 0, 8, 1, 0, 0, 1), False), ("SWp", (16, 0, 8, 1, 1, 0, 1), False)]),
    ("fd2", 2, 80000, 1, "agentic", False, 40, [("SWQn2c66", (2, 0, 8, 66, 1, 1, 1), False), ("Qn2c132", (2, 0, 8, 132, 1, 1, 0), False)]),
]
_L12B_DEADLINE = 262.0
_L12_SLP = ["start", "seq", "kvissue", "newkv", "qnorm", "kvland", "tiles", "part", "cbar1", "merge", "store", "exit",
            "e_max", "e_sum", "e_rms"]


def _lab12b(only=None, deadline=_L12B_DEADLINE, reps_scale=1.0):
    t0 = time.time()
    dev = torch.device("cuda", torch.cuda.current_device())
    if _l12b_module() is None:
        return
    flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=dev)
    nbad_all = 0
    for si, (tag, batch, ctx, length, spread, sliding, reps, var) in enumerate(_L12B_SHAPES):
        if only is not None and tag not in only:
            continue
        reps = max(4, int(reps * reps_scale))
        if time.time() - _IMPORT_T0 > deadline - 20:
            print(f"LAB12B skip {tag}: prepare budget", flush=True)
            continue
        try:
            data, gen, mp = _l12_data(batch, ctx, length, spread, 1, 1.0, dev, 12700 + si, sliding)
            cfg = data["config"]
            route = _choice(cfg, data["page_table"].shape)
            fns = [("route", lambda: kernel_fn(data), None, None)]
            for name, sc, pf in var:
                if sc[0] in ("pw", "rb"):
                    if route[0] != "wv9":
                        continue
                    wc = (route[1][0], _r11_up(route[1][1], data)) + tuple(route[1][2:])
                    if sc[0] == "pw":
                        c = wc[1][:4] + (wc[1][4] | 16384,)
                        if _cid9(c) not in _L12B["cfgs"]:
                            print(f"LAB12B {tag} {name}: config {c} not compiled", flush=True)
                            continue
                        fns.append((name, (lambda c=c, wc=wc, tk=sc[1]: _run_pw(data, (wc[0], c) + tuple(wc[2:]), tk)), None, None))
                    else:
                        fns.append((name, (lambda wc=route[1], tk=sc[1]: _run_rb(data, wc, tk)), None, None))
                    continue
                g = _sl12_geom(dev, length, cfg["window"] if cfg["window"] else 0, data["page_table"].shape[1], *sc,
                               pre="sl12p" if pf else "sl12")
                if g is None:
                    print(f"LAB12B {tag} {name}: no geometry", flush=True)
                    continue
                pb = torch.zeros((g[0] * batch * g[4] * 16,), dtype=torch.int64, device=dev) if pf else None
                fns.append((name, (lambda sc=sc, pf=pf, pb=pb: _run_sl12(data, sc, "sl12p" if pf else "sl12", pb)), pb, g))
            gs, outs = [], []
            for f in fns:
                g_, o = _l12_capture(f[1])
                gs.append(g_)
                outs.append(o)
            nv = len(fns)
            ts = [[] for _ in range(nv)]
            bad, errs, diff = [0] * nv, [0.0] * nv, [0.0] * nv
            stamps = {i: [] for i in range(nv) if fns[i][2] is not None}
            done = 0
            for r in range(reps):
                if time.time() - _IMPORT_T0 > deadline:
                    break
                if r > 0:
                    _l12_refresh(data, gen, ctx, spread, mp)
                torch.cuda.synchronize()
                ev = []
                for k in range(nv):
                    i = (k + r) % nv
                    a, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    flush.sum()
                    a.record()
                    gs[i].replay()
                    e.record()
                    torch.cuda.synchronize()
                    ev.append((i, a, e))
                    if i in stamps:
                        stamps[i].append(fns[i][2].clone())
                for i, a, e in ev:
                    ts[i].append(a.elapsed_time(e) * 1e3)
                sl_ = data["seq_lens"]
                bs = list(range(batch)) if r == 0 else sorted({int(sl_.argmax()), r % batch})
                refs, kerr = _l12_ref(data, bs, route[0] == "wv9")
                for i in range(nv):
                    err = _l12_err(outs[i], refs)
                    errs[i] = max(errs[i], err if err == err else float("inf"))
                    d = float((outs[i].float() - outs[0].float()).abs().max())
                    diff[i] = max(diff[i], d if d == d else float("inf"))
                    if not (err <= 0.03 and kerr <= 0.08) or not bool(torch.isfinite(outs[i]).all()):
                        bad[i] += 1
                done += 1
            med = [_l12_med(t) for t in ts]
            parts = []
            for i in range(nv):
                rat = sorted(ts[0][r] / ts[i][r] for r in range(done))
                geo = "" if fns[i][3] is None else f" [n{fns[i][3][0]} smem{fns[i][3][1] // 1024}k]"
                parts.append(f"{fns[i][0]}{geo} {med[i]:.2f} x{rat[len(rat) // 2]:.3f} b{bad[i]} e{errs[i]:.4f} d{diff[i]:.1e}")
                nbad_all += bad[i]
            print(f"LAB12B {tag} [{_fmt(route)}] n{done} | " + " | ".join(parts), flush=True)
            for i, bufs in stamps.items():
                g = fns[i][3]
                rows = [x for x in (_l12_slp_read16(b, g[0] * batch * g[4]) for b in bufs) if x is not None]
                if rows:
                    s = " ".join(f"{_L12_SLP[k]}={_l12_med([x[k][0] for x in rows]):.2f}/"
                                 f"{_l12_med([x[k][1] for x in rows]):.2f}" for k in (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 13, 14, 10, 11))
                    print(f"LAB12B {tag} slprof {fns[i][0]} n{len(rows)} | {s}", flush=True)
            del gs, outs, data, fns
            torch.cuda.empty_cache()
        except Exception as e:  # noqa: BLE001
            import traceback

            print(f"LAB12B {tag} failed: {type(e).__name__}: {str(e)[:300]} | "
                  f"{traceback.format_exc().splitlines()[-3:]}", flush=True)
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
    del flush
    torch.cuda.empty_cache()
    print(f"LAB12B done {time.time() - t0:.1f}s (import +{time.time() - _IMPORT_T0:.0f}s), bad replays {nbad_all}",
          flush=True)


if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9:
    try:
        _lab12b()
    except Exception as _e:  # noqa: BLE001
        print(f"LAB12B failed: {type(_e).__name__}: {str(_e)[:300]}", flush=True)
'''
tail = tail.replace("@@CU12@@", cu12).replace("@@W9@@", w9).replace("@@HELPERS@@", helpers + "\n" + PRE_RB)
src = base.rstrip("\n") + "\n" + tail
src = src.replace("# okc: problem=muse_attention_decode\n",
                  "# okc: problem=muse_attention_decode\n# r12 LAB-4 (R12-3) CHECK FILE (never submit): cand_r12_frozen_b.py + "
                  "import-time SW (swap-AB decode tile) + PW (PDL pre -> WV9) lab\n", 1)
open(out_p, "w").write(src)
print(f"wrote {out_p}: {len(src.splitlines())} lines, md5 {hashlib.md5(src.encode()).hexdigest()}")
