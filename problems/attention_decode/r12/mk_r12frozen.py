"""Round 12 frozen candidate: <base> (cand_r11_frozen_b.py) + route edits as ONE extra _TABLE.update line after the
r10 entries (fallback snapshots _TABLE_OLD / _TABLE_R8 are taken before it and stay as in the base).
  --push-b1 : sliding decode B1 -> SL n16 push merge (16, 0, 8, 1, 1); full decode B1 -> SL n2/c132 push (2, 0, 8, 132, 1)
              (lab R12-1 b713e7fa: x1.056 / x1.024 paired over 120 / 100 judge-like replays, outputs bitwise identical
              to the base's pull merge; the push path = the board's sliding d16 / d32 route code)
  --pipe "<key>=<sc>;..." : SL decode PIPE (r12/mk_sl12.py: per-tile cp.async mbarriers) -- _SL_CU := sl12(_SL_CU) (the
              existing kernels keep identical SASS), the host glue takes a 6th SL config element (pipe), and the listed
              table entries, e.g. "f1=2,0,8,132,1,1;s16=6,0,8,1,1,1" (f/s = full / sliding decode, batch); if a PIPE
              geometry cannot be scheduled the same config runs without PIPE (the base's route)
  --sw      : (with --pipe) r13 swap-AB decode tile: _SL_CU := sl13(sl12(...)) (existing kernels keep their SASS), a 7th SL
              config element (sw -> push bit 2); SPEC entries may then carry 7 elements
  --pw "<var>=<tok>;..." : r12 PW (r12/mk_wv9pw.py): WV9 launched with PDL after a blocked, triggering pre-kernel
              (_pre_kernel_rb, TOK tokens per program, bitwise = _pre_kernel_r); for each listed r11 WV9 VAR (e.g. 14848 =
              BN64 OVL, 15136 = TU OVL, 4864 = SYNC) the config VAR | 16384 is compiled and used with that TOK, else the
              r11 config runs as before (existing configs keep their SASS)
  --unr     : (with --sw) r13 UNR unrolled final merge (r12/mk_sl14.py; config element 8 -> push bit 3)
  --wvmt N  : sliding verify B1 = r4 WV s<N> (variant 3) with the warp-per-row merge: WV host gains variant bit 8 = skip
              wv_merge (kernel dispatch on variant & 3; kernels unchanged), M2 gains merge_tw<40 / 64> (a copy of merge_t
              with __launch_bounds__(256, 1); merge_t keeps its SASS) and wv9mw_launch; route ('wv', (N, 11)); without M2
              (merge_t unavailable) the route falls back to ('wv', (33, 3)) with wv_merge
  --pf      : compact RoPE in WV9's Triton pre-kernel _pre_kernel_r (sliding layers only: ROPE constexpr): the angle reduced to
              [-pi, pi] in fp64 (fma(-rint(a / 2pi), 2pi, a)) + libdevice fast_cosf / fast_sinf, as SL's norm_rope8 (H200 lab
              8: the accurate libdevice cos / sin made it instruction-fetch bound; sliding v16 x1.070, v32 x1.049; q8 / cache
              bytes ~identical: 0-2 of 131K-262K differ)
  --ptf     : r13 W2 page-table hoist on WV r4 (r13/mk_w2.py). Sliding verify B1 launches variant 19
              (wv_kernel_ptf<true, true>: prologue page-table loads before the FUSE q block). The original
              wv_kernel is unchanged. Alone, --ptf patches <base> in place (base is a frozen candidate).
              With the other flags, it patches the candidate those flags just built.
usage: python r12/mk_r12frozen.py <base.py> <out.py> [--push-b1] [--pipe SPEC] [--sw [--unr]] [--pw SPEC] [--wvmt N] [--pf] [--ptf]"""
import hashlib
import sys

import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mk_sl12 import sl12  # noqa: E402
from mk_sl13 import sl13  # noqa: E402
from mk_wv9pw import wv9pw, PRE_RB  # noqa: E402
from mk_sl14 import sl14  # noqa: E402

base_p, out_p = sys.argv[1:3]
args = sys.argv[3:]
PTF = "--ptf" in args
if PTF:
    args = [a for a in args if a != "--ptf"]
wvmt = None
if "--wvmt" in args:
    k = args.index("--wvmt")
    wvmt = int(args[k + 1])
    args = args[:k] + args[k + 2:]
pw_spec = None
if "--pw" in args:
    k = args.index("--pw")
    pw_spec = args[k + 1]
    args = args[:k] + args[k + 2:]
pipe_spec = None
if "--pipe" in args:
    k = args.index("--pipe")
    pipe_spec = args[k + 1]
    args = args[:k] + args[k + 2:]
flags = set(args)
SWF = "--sw" in flags
UNRF = "--unr" in flags
assert not UNRF or SWF, "--unr needs --sw"
s = open(base_p).read()


def rep(s, old, new):
    assert s.count(old) == 1, old[:100]
    return s.replace(old, new)


if pipe_spec:
    i = s.index('_SL_CU = r"""') + len('_SL_CU = r"""')
    j = s.index('"""', i)
    s = s[:i] + (sl14(sl13(sl12(s[i:j]))) if UNRF else sl13(sl12(s[i:j])) if SWF else sl12(s[i:j])) + s[j:]
    s = rep(s, "def _sl_geom(dev, length, window, max_tok, ns, pad, nw=8, ncl=1, push=0):\n",
            "def _sl_geom(dev, length, window, max_tok, ns, pad, nw=8, ncl=1, push=0, pipe=0" + (", sw=0" if SWF else "")
            + (", unr=0" if UNRF else "") + "):\n")
    s = rep(s, "    push = int(bool(push))\n    key = (str(dev), length, window, max_tok, ns, pad, nw, ncl, push)\n",
            "    push = int(bool(push))\n"
            "    pipe = int(bool(pipe) and length == 1 and nw == 8)  # r12 PIPE: decode, 8 warps (per-tile barriers)\n"
            + ("    sw = int(bool(sw) and length == 1 and nw == 8)  # r13 SW: swap-AB decode tile, 8 warps\n" if SWF else "")
            + ("    unr = int(bool(unr) and length == 1 and nw == 8)  # r13 UNR: unrolled final merge, decode\n" if UNRF else "")
            + "    key = (str(dev), length, window, max_tok, ns, pad, nw, ncl, push, pipe" + (", sw" if SWF else "")
            + (", unr" if UNRF else "") + ")\n")
    s = rep(s, "            smem = max(qs_off + r * 128 + ((r + 16) * 65 * 4 + 16 if push else 0), pad)\n"
               "            if smem <= optin and mod.sl_clusters(length, n, smem, nw) > 0:\n"
               "                gm = (n, smem, qs_off, nw, ncl, push)\n",
            "            smem = max(qs_off + r * 128 + ((r + 16) * 65 * 4 + 16 if push else 0) + (8 * (maxt + 1) if pipe else 0), pad)\n"
            "            if smem <= optin and mod.sl_clusters(length, n, smem, nw) > 0:\n"
            + ("                gm = (n, smem, qs_off, nw, ncl, push | (pipe << 1) | (sw << 2) | (unr << 3))  # push bits: 0 push, 1 PIPE, 2 SW, 3 UNR\n"
               if UNRF else
               "                gm = (n, smem, qs_off, nw, ncl, push | (pipe << 1) | (sw << 2))  # sl_launch's push: bit 0 push, 1 PIPE, 2 SW\n"
               if SWF else "                gm = (n, smem, qs_off, nw, ncl, push | (pipe << 1))  # sl_launch's push: bit 0 push, bit 1 PIPE\n"))
    s = rep(s, "    ns, smem, qs_off, nw, ncl, push = _sl_geom(dev, length, window, pt.shape[1] * page, sc[0], sc[1],\n"
               "                                               sc[2] if len(sc) > 2 else 8, sc[3] if len(sc) > 3 else 1,\n"
               "                                               sc[4] if len(sc) > 4 else 0)\n",
            "    ns, smem, qs_off, nw, ncl, push = _sl_geom(dev, length, window, pt.shape[1] * page, sc[0], sc[1],\n"
            "                                               sc[2] if len(sc) > 2 else 8, sc[3] if len(sc) > 3 else 1,\n"
            + ("                                               sc[4] if len(sc) > 4 else 0, sc[5] if len(sc) > 5 else 0,\n"
               "                                               sc[6] if len(sc) > 6 else 0, sc[7] if len(sc) > 7 else 0)\n" if UNRF else
               "                                               sc[4] if len(sc) > 4 else 0, sc[5] if len(sc) > 5 else 0,\n"
               "                                               sc[6] if len(sc) > 6 else 0)\n" if SWF else
               "                                               sc[4] if len(sc) > 4 else 0, sc[5] if len(sc) > 5 else 0)\n"))
    s = rep(s, "                         sc[3] if len(sc) > 3 else 1, sc[4] if len(sc) > 4 else 0) is not None)\n",
            ("                         sc[3] if len(sc) > 3 else 1, sc[4] if len(sc) > 4 else 0, sc[5] if len(sc) > 5 else 0,\n"
               "                         sc[6] if len(sc) > 6 else 0, sc[7] if len(sc) > 7 else 0) is not None)\n" if UNRF else
               "                         sc[3] if len(sc) > 3 else 1, sc[4] if len(sc) > 4 else 0, sc[5] if len(sc) > 5 else 0,\n"
               "                         sc[6] if len(sc) > 6 else 0) is not None)\n" if SWF else
               "                         sc[3] if len(sc) > 3 else 1, sc[4] if len(sc) > 4 else 0, sc[5] if len(sc) > 5 else 0)\n"
               "            is not None)\n"))
    s = rep(s, "def _choice(cfg, pt_shape):\n    c = _choice0(cfg, pt_shape)\n",
            "def _choice(cfg, pt_shape):\n    c = _choice0(cfg, pt_shape)\n"
            + ("    if c[0] == \"sl\" and len(c[1]) > 5 and any(c[1][5:]) and not _sl_usable(cfg, pt_shape, c[1]):\n" if SWF else
               "    if c[0] == \"sl\" and len(c[1]) > 5 and c[1][5] and not _sl_usable(cfg, pt_shape, c[1]):\n")
            + "        # r12: PIPE geometry not schedulable -> the F-a12 route of this shape (else the same config without PIPE)\n"
            + "        c = _table_choice(cfg, pt_shape, _TABLE_R12A) or (\"sl\", c[1][:5])\n")
    s = rep(s, "                + (\"/p\" if len(c[1]) > 4 and c[1][4] else \"\"))\n",
            ("                + (\"/p\" if len(c[1]) > 4 and c[1][4] else \"\") + (\"/q\" if len(c[1]) > 5 and c[1][5] else \"\")\n"
               "                + (\"/w\" if len(c[1]) > 6 and c[1][6] else \"\") + (\"/u\" if len(c[1]) > 7 and c[1][7] else \"\"))\n" if UNRF else
               "                + (\"/p\" if len(c[1]) > 4 and c[1][4] else \"\") + (\"/q\" if len(c[1]) > 5 and c[1][5] else \"\")\n"
               "                + (\"/w\" if len(c[1]) > 6 and c[1][6] else \"\"))\n" if SWF else
               "                + (\"/p\" if len(c[1]) > 4 and c[1][4] else \"\") + (\"/q\" if len(c[1]) > 5 and c[1][5] else \"\"))\n"))
if pw_spec:
    pw = {}
    for it in pw_spec.split(";"):  # "<var>=<tok>[:full|:sliding]"
        a, b = it.split("=")
        tok, _, scope = b.partition(":")
        pw[int(a)] = (int(tok), scope or "all")
    i = s.index("_WV9_CU = r'''") + len("_WV9_CU = r'''")
    j = s.index("'''", i)
    w = wv9pw(s[i:j])
    full = {14848: (64, 6, 2, 1), 15136: (128, 4, 2, 1), 4864: (128, 4, 2, 0)}
    emu = {14848: (64, 3, 2, 1), 15136: (64, 3, 2, 1), 4864: (128, 1, 2, 0)}
    add = "".join(f"  X({', '.join(map(str, full[v]))}, {v | 16384}) \\\n" for v in pw)
    adde = "".join(f"  X({', '.join(map(str, emu[v]))}, {v | 16384}) \\\n" for v in pw)
    w = rep(w, "#define WV9_CFGS(X) \\\n  X(64, 6, 2, 1, 0) \\\n", "#define WV9_CFGS(X) \\\n" + add + "  X(64, 6, 2, 1, 0) \\\n")
    w = rep(w, "#define WV9_CFGS(X) \\\n  X(64, 3, 2, 1, 0) \\\n", "#define WV9_CFGS(X) \\\n" + adde + "  X(64, 3, 2, 1, 0) \\\n")
    s = s[:i] + w + s[j:]
    s = rep(s, "_PRE_R = {\"on\": True}\n", PRE_RB.lstrip("\n") + "\n\n_PRE_R = {\"on\": True}\n"
            + "_R12_PW = " + repr(pw) + "  # r12 PW: r11 WV9 VAR -> (pre-kernel tokens per program, scope all / full / sliding)\n")
    s = rep(s, "    ns, c = wc[0], _r11_up(wc[1], data)\n",
            "    ns, c = wc[0], _r11_up(wc[1], data)\n"
            "    tok, scope = _R12_PW.get(c[4], (None, \"all\"))  # r12 PW: PDL after the blocked pre-kernel, if compiled and in scope\n"
            "    if scope != \"all\" and (scope == \"full\") != (not data[\"config\"][\"window\"]):\n        tok = None\n"
            "    if tok is not None and _cid9(c[:4] + (c[4] | 16384,)) in _WV9.setdefault(\"cfgs\", set(int(x) for x in _WV9[\"mod\"].wv9_cfgs())):\n"
            "        c = c[:4] + (c[4] | 16384,)\n"
            "    else:\n"
            "        tok = None\n")
    s = rep(s, "    q8 = qkv if c[4] & 16 else _pre_r(data)\n",
            "    q8 = qkv if c[4] & 16 else (_pre_rb(data, tok) if tok is not None else _pre_r(data))\n")
if SWF or pw_spec or wvmt:  # r12: the extra instantiations (SW: 2 sl_kernels in M1 / SL; PW: 1 wv9_kernel per config in M2 / WV9), ~3 s each
    old_est = '_BUILD_EST = {"m1": 49.0, "c1": 46.0, "sl": 40.0, "wv": 38.0, "m2": 40.0, "wv8": 38.0, "wv9": 40.0}'
    d_sw = (12.0 if UNRF else 6.0) if SWF else 0.0
    d_pw = (3.0 * len(pw_spec.split(";")) if pw_spec else 0.0) + (6.0 if wvmt else 0.0)
    s = rep(s, old_est, '_BUILD_EST = {"m1": %.1f, "c1": 46.0, "sl": %.1f, "wv": 38.0, "m2": %.1f, "wv8": 38.0, "wv9": %.1f}'
            % (49.0 + d_sw, 40.0 + d_sw, 40.0 + d_pw, 40.0 + d_pw))
if wvmt:
    i = s.index("_WV_CU = r'''") + len("_WV_CU = r'''")
    j = s.index("'''", i)
    w = s[i:j]
    w = rep(w, "  if (variant == 1)\n    wv::wv_kernel<true, false>", "  if (vi == 1)\n    wv::wv_kernel<true, false>")
    w = rep(w, "  else if (variant == 2)\n    wv::wv_kernel<false, true>", "  else if (vi == 2)\n    wv::wv_kernel<false, true>")
    w = rep(w, "  else if (variant == 3)\n    wv::wv_kernel<true, true>", "  else if (vi == 3)\n    wv::wv_kernel<true, true>")
    w = rep(w, "  C10_CUDA_CHECK(cudaGetLastError());\n  cudaLaunchConfig_t cfg = {};\n",
            "  C10_CUDA_CHECK(cudaGetLastError());\n  if (variant & 8) return;  // r12: the caller merges (warp-per-row merge_tw)\n"
            "  cudaLaunchConfig_t cfg = {};\n")
    s = s[:i] + w + s[j:]
    i = s.index("_MT_CU = r'''") + len("_MT_CU = r'''")
    j = s.index("'''", i)
    m = s[i:j]
    k0 = m.index("template <int MAXP>\n__global__ void __launch_bounds__(256, 2) merge_t(const MParams p) {")
    k1 = m.index("\n}\n", k0) + 3
    body = m[k0:k1].replace("__launch_bounds__(256, 2) merge_t(", "__launch_bounds__(256, 1) merge_tw(")
    m = m[:k1] + "\n// r12: merge_t with __launch_bounds__(256, 1) for 17..64 static splits (the loads stay in registers)\n" + body + m[k1:]
    host = """
// r12: static-split merge for 17..64 splits (r4 WV's sliding verify B1 partials: the same ws / wsl layout)
void wv9mw_launch(at::Tensor ws, at::Tensor wsl, at::Tensor qkv, at::Tensor vsc, at::Tensor out, int64_t B, int64_t L,
                  int64_t nsplit, int64_t stride_tok, double eps) {
  TORCH_CHECK(nsplit >= 1 && nsplit <= 64 && L >= 1 && L <= 8 && B >= 1, "merge_tw: nsplit 1..64, q_len 1..8");
  wv9t::MParams p;
  p.ws = reinterpret_cast<const float*>(ws.data_ptr());
  p.wsl = reinterpret_cast<const float*>(wsl.data_ptr());
  p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  p.vsc = reinterpret_cast<const float*>(vsc.data_ptr());
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.B = (int)B;
  p.L = (int)L;
  p.nsplit = (int)nsplit;
  p.stride_tok = (int)stride_tok;
  p.eps = (float)eps;
  p.seq = nullptr;
  p.window = 0;
  p.tu_bn = 0;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)(B * L * 2), 1, 1);
  cfg.blockDim = dim3(256, 1, 1);
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at_[1];
  at_[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at_[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at_;
  cfg.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, nsplit <= 40 ? wv9t::merge_tw<40> : wv9t::merge_tw<64>, p));
}
"""
    m = m.rstrip("\n") + "\n" + host
    s = s[:i] + m + s[j:]
    s = rep(s, '_MT_DECL = ("void wv9m_launch(', '_MT_DECL = ("void wv9mw_launch(at::Tensor ws, at::Tensor wsl, at::Tensor qkv, at::Tensor vsc, '
            'at::Tensor out, int64_t B, int64_t L, int64_t nsplit, int64_t stride_tok, double eps);\\n"\n            "void wv9m_launch(')
    s = rep(s, 'functions=["wv_launch", "wv9_launch", "wv9_cfgs", "wv9m_launch"],',
            'functions=["wv_launch", "wv9_launch", "wv9_cfgs", "wv9m_launch", "wv9mw_launch"],')
    s = rep(s, "    _wv_module().wv_launch(q8, data[\"k_cache\"], data[\"v_cache\"], pt, data[\"seq_lens\"], data[\"cache_loc\"], qkv,\n",
            "    own = bool(variant & 8) and _mt_ok() and hasattr(_M2[\"mod\"], \"wv9mw_launch\")  # r12: warp-per-row merge\n"
            "    if variant & 8 and not own:\n        nsplit, variant = 33, 3  # without M2: the base route (wv_merge)\n"
            "        ws = torch.empty((batch * nsplit * 128 * 64,), dtype=torch.float32, device=dev)\n"
            "        wsl = torch.empty((batch * nsplit * 128,), dtype=torch.float32, device=dev)\n"
            "    _wv_module().wv_launch(q8, data[\"k_cache\"], data[\"v_cache\"], pt, data[\"seq_lens\"], data[\"cache_loc\"], qkv,\n")
    s = rep(s, "                           _inv_freq(_dev_state(dev), cfg[\"rope_theta\"], dev), int(bool(cfg[\"rope_theta\"])))\n    return out\n",
            "                           _inv_freq(_dev_state(dev), cfg[\"rope_theta\"], dev), int(bool(cfg[\"rope_theta\"])))\n"
            "    if own:\n        _M2[\"mod\"].wv9mw_launch(ws, wsl, qkv, data[\"v_scale\"], out, batch, length, nsplit, qkv.stride(1), RMS_EPS)\n"
            "    return out\n")
if "--pf" in flags:
    i = s.index("@triton.jit\ndef _pre_kernel_r(")
    j = s.index("\n\n\n", i)
    pk = s[i:j]
    old_t = "        cs = libdevice.cos(ang)[None, :]\n        sn = libdevice.sin(ang)[None, :]\n"
    assert pk.count(old_t) == 1
    pk = pk.replace(old_t, (
        "        # r12 --pf: reduce to [-pi, pi] in fp64, then the fast (MUFU) cos / sin, as SL's norm_rope8 (the accurate libdevice\n"
        "        # cos / sin made this kernel instruction-fetch bound: 1,608 SASS instr, H200 ncu no_inst 36 %)\n"
        "        a64 = ang.to(tl.float64)\n"
        "        inv2pi = tl.full([32], 0.15915494309189535, tl.float64)\n"
        "        twopi = tl.full([32], 6.283185307179586, tl.float64)\n"
        "        red = libdevice.fma(-libdevice.rint(a64 * inv2pi), twopi, a64).to(tl.float32)\n"
        "        cs = libdevice.fast_cosf(red)[None, :]\n        sn = libdevice.fast_sinf(red)[None, :]\n"))
    s = s[:i] + pk + s[j:]
if PTF and not flags and pipe_spec is None and pw_spec is None and wvmt is None and not SWF:
    # second stage: <base> is already a frozen candidate. Do not re-apply the r11/r12 table edits.
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "r13"))
    from mk_w2 import apply_ptf  # noqa: E402

    s = apply_ptf(s)
    open(out_p, "w").write(s)
    print(f"wrote {out_p}: md5 {hashlib.md5(s.encode()).hexdigest()}")
    raise SystemExit(0)
anchor = "_TABLE.update({(True, 16, 8, 16, 2, 1): ('wv9', (8, (64, 6, 2, 1, 0), 't'))})  # r10 stage B: sliding verify B16 on WV9\n"
assert s.count(anchor) == 1
upd = {}
if "--push-b1" in flags:
    upd[(True, 1, 1, 16, 2, 1)] = ('sl', (16, 0, 8, 1, 1))
    upd[(False, 1, 1, 16, 2, 1)] = ('sl', (2, 0, 8, 132, 1))
line = ("_TABLE.update(" + repr(upd) + ")  # r12 (r12/mk_r12frozen.py " + " ".join(sorted(flags))
        + "): push merge at sliding / full decode B1 (lab R12-1 b713e7fa: x1.056 / x1.024 paired, bitwise identical)\n")
if wvmt:
    line += ("_TABLE.update({(True, 1, 8, 16, 2, 1): ('wv', (" + str(wvmt) + ", 11))})  # r12 --wvmt: sliding verify B1 = WV s"
             + str(wvmt) + " /d/f + the warp-per-row merge (lab R12-4)\n")
if pipe_spec:
    upd2 = {}
    for it in pipe_spec.split(";"):
        k, v = it.split("=")
        upd2[(k[0] == "s", int(k[1:]), 1, 16, 2, 1)] = ('sl', tuple(int(x) for x in v.split(",")))
    line += ("_TABLE_R12A = dict(_TABLE)  # r12: the F-a12 routes (fallback if a PIPE geometry cannot be scheduled)\n"
             "_TABLE.update(" + repr(upd2) + ")  # r12 --pipe " + pipe_spec
             + ": SL decode PIPE (per-tile cp.async mbarriers)" + (" / SW (swap-AB tile)" if "--sw" in flags else "")
             + (" entries (labs R12-2 c063e953, R12-3)\n" if SWF else " entries (lab R12-2 c063e953)\n"))
s = s.replace(anchor, anchor + line, 1)
s = s.replace("# okc: problem=muse_attention_decode\n", "# okc: problem=muse_attention_decode\n# r12 frozen (r12/mk_r12frozen.py "
              + " ".join(sorted(flags)) + (f" --pipe {pipe_spec}" if pipe_spec else "") + (f" --pw {pw_spec}" if pw_spec else "")
              + (f" --wvmt {wvmt}" if wvmt else "") + " over cand_r11_frozen_b.py md5 bdb24acd)\n", 1)
if PTF:
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "r13"))
    from mk_w2 import apply_ptf  # noqa: E402

    s = apply_ptf(s)
open(out_p, "w").write(s)
print(f"wrote {out_p}: md5 {hashlib.md5(s.encode()).hexdigest()}")
