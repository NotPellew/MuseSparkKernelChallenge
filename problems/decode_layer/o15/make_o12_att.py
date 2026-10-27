"""o12 attention port: attention_decode F-c12 (cand_r12_frozen_c.py) routes into the decode layer.

Applied last in the o12 chain (`o12 = att(moe(o11b(o11a)))`) to whatever decode file it is given. It patches by
exact-string anchors only (each asserted to occur once; no line numbers):

  1. `_SL2_CU` (inside `round o9`): the attention SL transforms r12/mk_sl12.py (PIPE: per-tile cp.async mbarriers),
     mk_sl13.py (SW: swap-AB decode tile) and mk_sl14.py (UNR: unrolled final merge), imported from
     problems/attention_decode/r12 and md5-pinned. Two PIPE anchors sit inside SL2's `issue_kv` lambda (the decode
     PDL entry): decode overrides below. The host dispatch is trimmed to three new instantiations (UNR, SW,
     SW + PIPE); every old instantiation keeps its code. Push bits in the route's 5th field: 1 push, 2 PIPE (only
     with SW), 4 SW, 8 UNR (decode, 8 warps; clears SW / PIPE).
  2. `_sl2_geom` / `_run_sl2`: bit-field push, PIPE barrier smem, no cluster size 1 with push (DSMEM to self is
     invalid, attention H200 memcheck 0024/0043), PIPE never PDL-launched (the q cp.async group would wait for the
     K/V group).
  3. `_qkv_head_epilogue` / `_qkv_post_kernel` (under `Triton kernels`, agreed with the coordinator and noted in
     NOTES "o12 region map"): `PF: tl.constexpr = False` = compact RoPE (fp64 reduction of the fp32 angle, then
     fast_cosf / fast_sinf; attention lab 8 / F-c12 --pf). Default False: unchanged kernels. `_run_wv9` passes PF for
     an a9 wv9 route whose tuple carries a 4th field 'pf'.
  4. Appended banner `o12 attention`: the rows, the in-prepare paired A/B (--lab) or the baked adopt list (--freeze),
     wrapping the outermost `prepare`.

Rows (priority = decode value): t1f T1f SL2 n2/c132 push+PIPE+SW; t32s T32s SL2 n7 push+PIPE+SW; t1s T1s SL2 n16
push+UNR (PDL) instead of the r3 SL fork; t16s T16s SL2 n6 push+SW (PDL) instead of the r3 SL fork; t256s T256s WV9
pre-kernel with compact RoPE.

Adopt rule (coordinator 2026-10-27): attention-only paired ratio <= 0.97 (graph of the attention call alone,
256 MB flush, rotated) AND whole-layer paired ratio <= 1.000 (as _o11_pair), numerics as _o11_pair, rdy 0. Both
ratios are medians of per-pair ratios with a 95 % order-statistic CI, logged.

usage (repo root):
  python3 problems/decode_layer/o15/make_o12_att.py <in.py> <out.py> --lab
  python3 problems/decode_layer/o15/make_o12_att.py <in.py> <out.py> --freeze [--adopt t1f,t32s,...]
"""
import hashlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
R12 = os.path.join(REPO, "problems", "attention_decode", "r12")
PIN = {"mk_sl12.py": "57b924dbf5c804fd219f48918609825f", "mk_sl13.py": "bb62ea3d8815838e525901230c501cc0",
       "mk_sl14.py": "e270b56453ae1c7beb7a3445f4f1963f"}
SL2_MD5 = "f2393e85c4bfe1aeb085c3ba288bc322"  # decode _SL2_CU of o9 .. o11a (attention r11_b SL + the PDL entry)
ROWS = ("t1f", "t32s", "t1s", "t16s", "t256s")
BANNER = "# ============================================================================ o12 attention"


def rep(s, old, new, n=1):
    c = s.count(old)
    assert c == n, (c, old[:200])
    return s.replace(old, new)


def load_transforms():
    for f, h in PIN.items():
        got = hashlib.md5(open(os.path.join(R12, f), "rb").read()).hexdigest()
        assert got == h, f"{f} changed ({got}): re-validate the decode port before regenerating"
    sys.path.insert(0, R12)
    import mk_sl12
    import mk_sl13
    import mk_sl14
    return mk_sl12, mk_sl13, mk_sl14


# PIPE anchors that differ in SL2: the K/V issue lives in the `issue_kv` lambda (2 more spaces of indent), called
# before griddepcontrol.wait under PDL. The tile barriers are declared before the lambda (the consumers use them);
# their init (thread 0 + __syncthreads, every thread calls issue_kv) runs inside it, after the page-table loads.
_PIPE_ATT_PG = "    if (k < nt && i0 + lane < ncached) pg[u] = __ldg(ptr + ((lo + i0 + lane) >> p.page_lg));\n  }\n"
_PIPE_ATT_CP = ("      const bool ok = tk < nval;\n      const size_t src = (size_t)(ok ? r : 0) * 128 + c8 * 16;\n"
                "      cp_async16(sb + k * 8192 + swz(tk, c8), p.kc + src, ok);\n"
                "      cp_async16(sb + k * 8192 + 4096 + swz(tk, c8), p.vc + src, ok);\n    }\n")
_DEC_LAMBDA = "  auto issue_kv = [&]() {\n"
_DEC_PG = "      if (k < nt && i0 + lane < ncached) pg[u] = __ldg(ptr + ((lo + i0 + lane) >> p.page_lg));\n    }\n"
_DEC_CP = ("        const bool ok = tk < nval;\n        const size_t src = (size_t)(ok ? r : 0) * 128 + c8 * 16;\n"
           "        cp_async16(sb + k * 8192 + swz(tk, c8), p.kc + src, ok);\n"
           "        cp_async16(sb + k * 8192 + 4096 + swz(tk, c8), p.vc + src, ok);\n      }\n")


def sl12_dec(m12, cu):
    """mk_sl12.sl12 with its two issue-loop anchors replaced by the SL2 (lambda) forms."""
    cu = rep(cu, _DEC_LAMBDA,
             "  // r12 PIPE (o12 decode port): tile barriers [nt] + the new-token barrier, after q (and the push staging +\n"
             "  // its mbarrier); initialized inside issue_kv after the page-table loads (before any arrive)\n"
             "  const uint32_t tbar = sb + (uint32_t)(p.qs_off + R * 128 + (push ? (R + 16) * 65 * 4 + 16 : 0));\n"
             "  const uint32_t ntbar = tbar + 8u * (uint32_t)nt;\n" + _DEC_LAMBDA)
    cu = rep(cu, _DEC_PG, _DEC_PG +
             "    if (PIPE) {\n"
             "      if (tid == 0) {\n"
             "        for (int k = 0; k < nt; k++) mbar_init(tbar + 8u * k, 32);\n"
             "        mbar_init(ntbar, 32);\n"
             "      }\n"
             "      __syncthreads();  // initialized before any arrive (the page-table loads are already in flight)\n"
             "    }\n")
    cu = rep(cu, _DEC_CP,
             "        const bool ok = tk < nval;\n        const size_t src = (size_t)(ok ? r : 0) * 128 + c8 * 16;\n"
             "        if (!PIPE || tk != nval) {  // PIPE: the new-token row is stored by warp 0 (no zero-fill to race with)\n"
             "          cp_async16(sb + k * 8192 + swz(tk, c8), p.kc + src, ok);\n"
             "          cp_async16(sb + k * 8192 + 4096 + swz(tk, c8), p.vc + src, ok);\n        }\n      }\n"
             "      if (PIPE) cp_async_mbar_arrive(tbar + 8u * k);  // tile k: this thread's copies landed\n")
    orig = m12._rep
    done = []

    def rep12(s, old, new, count=1):
        if old in (_PIPE_ATT_PG, _PIPE_ATT_CP):
            assert s.count(old) == 0, "SL2 unexpectedly holds the attention issue loop"
            done.append(old)
            return s
        return orig(s, old, new, count)

    m12._rep = rep12
    try:
        cu = m12.sl12(cu)
    finally:
        m12._rep = orig
    assert len(done) == 2, done
    return cu


_GO_ARGS = "(p, (int)ns, gy, (int)smem, stream);\n"
_DISPATCH_R13 = (
    "  if (L == 1 && unr && sw && pipe)  // r13: UNR variants\n    sl_go<false, 8, 0, true, true, true>" + _GO_ARGS +
    "  else if (L == 1 && unr && sw)\n    sl_go<false, 8, 0, false, true, true>" + _GO_ARGS +
    "  else if (L == 1 && unr && pipe)\n    sl_go<false, 8, 0, true, false, true>" + _GO_ARGS +
    "  else if (L == 1 && unr)\n    sl_go<false, 8, 0, false, false, true>" + _GO_ARGS +
    "  else if (L == 1 && sw && pipe)  // r13: SW + PIPE\n    sl_go<false, 8, 0, true, true>" + _GO_ARGS +
    "  else if (L == 1 && sw)  // r13: SW\n    sl_go<false, 8, 0, false, true>" + _GO_ARGS +
    "  else if (L == 1 && pipe)  // r12: decode PIPE (per-tile barriers)\n    sl_go<false, 8, 0, true>" + _GO_ARGS)
_DISPATCH_O12 = (
    "  // o12 decode port: three new instantiations only (UNR; SW; SW + PIPE). _sl2_geom normalizes the bits: UNR clears\n"
    "  // SW / PIPE, PIPE needs SW; a PIPE bit without SW (never routed) falls to the plain decode kernel, whose smem\n"
    "  // need is a subset of PIPE's.\n"
    "  if (L == 1 && unr)  // r13 UNR (unrolled final merge)\n    sl_go<false, 8, 0, false, false, true>" + _GO_ARGS +
    "  else if (L == 1 && sw && pipe)  // r13 SW + r12 PIPE\n    sl_go<false, 8, 0, true, true>" + _GO_ARGS +
    "  else if (L == 1 && sw)  // r13 SW\n    sl_go<false, 8, 0, false, true>" + _GO_ARGS)


def patch_sl2(src, mods):
    m12, m13, m14 = mods
    mark = '_SL2_CU = r"""'
    a = src.index(mark) + len(mark)
    b = src.index('"""', a)
    cu = src[a:b]
    assert hashlib.md5(cu.encode()).hexdigest() == SL2_MD5, "unexpected _SL2_CU (base drifted)"
    cu = sl12_dec(m12, cu)
    cu = m13.sl13(cu)
    cu = m14.sl14(cu)
    cu = rep(cu, _DISPATCH_R13, _DISPATCH_O12)
    cu = rep(cu, "// SL: compact sliding-window gated attention", "// o12: + attention r12 PIPE / r13 SW / UNR (problems/"
             "decode_layer/o15/make_o12_att.py)\n// SL: compact sliding-window gated attention")
    assert '"""' not in cu
    return src[:a] + cu + src[b:]


def patch_geom(src):
    src = rep(src, "    push = int(bool(push))\n    key = (length, window, max_tok, ns, pad, nw, ncl, push)\n",
              "    # o12: push bits 1 push, 2 PIPE (with SW only), 4 SW, 8 UNR (UNR clears SW / PIPE); decode, 8 warps\n"
              "    bits, dec8 = int(push), length == 1 and nw == 8\n"
              "    unr = int(bool(bits & 8) and dec8)\n"
              "    sw = int(bool(bits & 4) and dec8 and not unr)\n"
              "    pipe = int(bool(bits & 2) and sw)\n"
              "    push = (bits & 1) | (pipe << 1) | (sw << 2) | (unr << 3)\n"
              "    key = (length, window, max_tok, ns, pad, nw, ncl, push)\n")
    src = rep(src, "        if push:\n            stg = 0\n", "        if push & 1:\n            stg = 0\n")
    src = rep(src, "            if ver and n < 4 or n > 16 or n < 1:\n                continue\n",
              "            if ver and n < 4 or n > 16 or n < 1 or (push & 1 and n < 2):  # o12: push needs a real cluster\n"
              "                continue\n")
    src = rep(src, "            smem = max(qs_off + r * 128 + ((r + 16) * 65 * 4 + 16 if push else 0), pad)\n",
              "            smem = max(qs_off + r * 128 + ((r + 16) * 65 * 4 + 16 if push & 1 else 0)\n"
              "                       + (8 * (maxt + 1) if pipe else 0), pad)  # o12: PIPE tile + new-token barriers\n")
    src = rep(src, "                           int(bool(pdl) and ncl == 1))\n",
              "                           int(bool(pdl) and ncl == 1 and not (push & 2)))  # o12: PIPE is never PDL-launched\n")
    return src


def patch_rope(src):
    src = rep(src, "                       pos_ptr, invf_ptr, ksc_ptr, vsc_ptr, eps,\n"
                   "                       ROPE: tl.constexpr, SCALED: tl.constexpr, WRITE_GATE: tl.constexpr,\n"
                   "                       Q128: tl.constexpr = False):\n",
              "                       pos_ptr, invf_ptr, ksc_ptr, vsc_ptr, eps,\n"
              "                       ROPE: tl.constexpr, SCALED: tl.constexpr, WRITE_GATE: tl.constexpr,\n"
              "                       Q128: tl.constexpr = False, PF: tl.constexpr = False):\n")
    src = rep(src, "            c = libdevice.cos(ang)\n            s = libdevice.sin(ang)\n",
              "            if PF:  # o12 compact RoPE (attention F-c12 --pf): exact fp64 reduction of the fp32 angle to\n"
              "                # [-pi, pi], then the MUFU cos / sin (the accurate libdevice ones made the attention pre-kernel\n"
              "                # instruction-fetch bound: H200 ncu 0045)\n"
              "                a64 = ang.to(tl.float64)\n"
              "                twopi = tl.zeros_like(a64) + 6.283185307179586\n"
              "                red = libdevice.fma(-libdevice.rint(a64 * 0.15915494309189535), twopi, a64).to(tl.float32)\n"
              "                c = libdevice.fast_cosf(red)\n"
              "                s = libdevice.fast_sinf(red)\n"
              "            else:\n"
              "                c = libdevice.cos(ang)\n"
              "                s = libdevice.sin(ang)\n")
    src = rep(src, "                     USE_PDL: tl.constexpr, Q128: tl.constexpr = False):\n"
                   "    \"\"\"The same epilogue over a bf16 qkv tensor (cuBLAS path). Grid (20 q/k/v heads, m tiles).\"\"\"\n",
              "                     USE_PDL: tl.constexpr, Q128: tl.constexpr = False, PF: tl.constexpr = False):\n"
              "    \"\"\"The same epilogue over a bf16 qkv tensor (cuBLAS path). Grid (20 q/k/v heads, m tiles).\"\"\"\n")
    src = rep(src, "                       pos_ptr, invf_ptr, ksc_ptr, vsc_ptr, eps, ROPE, SCALED, False, Q128)\n",
              "                       pos_ptr, invf_ptr, ksc_ptr, vsc_ptr, eps, ROPE, SCALED, False, Q128, PF)\n")
    old = ("        ROPE=bool(cfg[\"rope_theta\"]), SCALED=cfg[\"kv_scale\"] != 1.0, USE_PDL=pdl, Q128=False,\n"
           "        num_warps=4, launch_pdl=pdl)\n    out = torch.empty((batch, length, 1024), dtype=torch.bfloat16, device=dev)\n"
           "    nslot = ns + batch if tu")
    src = rep(src, old, old.replace("Q128=False,\n", "Q128=False,\n        PF=len(wc) > 3 and wc[3] == \"pf\",  # o12: compact RoPE row\n"))
    return src


def patch_budget(src):
    """csl2 (C1 + SL2) and the separate SL2 build: +3 SL2 instantiations. Local sm_90a CPU builds (o15/build_time_csl2.py,
    2 rounds, min): csl2 23.1 -> 24.1 s (x1.045), SL2 alone 20.4 -> 20.5 s; charged x1.08 here (slow nodes, fewer cores)."""
    src = rep(src, '"csl2": 45.5,', '"csl2": 49.0,')
    src = rep(src, '"sl2": 39.5,', '"sl2": 42.5,')
    return src


def main():
    args = sys.argv[1:]
    adopt = []
    if "--adopt" in args:
        i = args.index("--adopt")
        assert i + 1 < len(args) and not args[i + 1].startswith("--"), "--adopt needs a comma list"
        adopt = [t for t in args[i + 1].split(",") if t]
        del args[i:i + 2]
    flags = {a for a in args if a.startswith("--")}
    pos = [a for a in args if not a.startswith("--")]
    assert len(pos) == 2 and flags <= {"--lab", "--freeze"}, __doc__
    lab, freeze = "--lab" in flags, "--freeze" in flags
    assert lab ^ freeze, "pass exactly one of --lab / --freeze"
    assert set(adopt) <= set(ROWS), adopt
    assert not adopt or freeze, "--adopt is a freeze-mode bake of the lab's [o12a] ADOPT line"
    src = open(pos[0]).read()
    assert src.startswith("# okc: problem=muse_decode_layer\n")
    assert BANNER not in src, "already has the o12 attention port"
    for need in ("# ============================================================================ Triton kernels",
                 "# ============================================================================ round o9: attention track r8 kernels",
                 "# ============================================================================ round o9h: WV9",
                 "def _sl2_geom(", "def _run_sl2(", "def _run_wv9(", "def _qkv_head_epilogue(", "def _qkv_post_kernel(",
                 "def _snapshot(", "def _agree(", "def _synthetic_input(", "def _attn_choice("):
        assert src.count(need) == 1, need
    src = patch_sl2(src, load_transforms())
    src = patch_geom(src)
    src = patch_rope(src)
    src = patch_budget(src)
    tail = open(os.path.join(HERE, "o12_att_tail.py")).read()
    tail = rep(tail, "O12A_LAB = False  # o12a-mode", f"O12A_LAB = {lab}  # o12a-mode")
    tail = rep(tail, "O12A_ADOPT = frozenset()  # o12a-adopt",
               "O12A_ADOPT = frozenset({" + ", ".join(repr(t) for t in adopt) + "})  # o12a-adopt")
    src = src.rstrip("\n") + "\n\n\n" + tail
    if lab:
        src = rep(src, "# okc: problem=muse_decode_layer\n\"\"\"",
                  "# okc: problem=muse_decode_layer\n\"\"\"O12 ATTENTION LAB (o15/make_o12_att.py --lab): in-prepare paired A/B of "
                  "the attention rows. Not a submit candidate.\n", 1)
    open(pos[1], "w").write(src)
    print("wrote", pos[1], "lab" if lab else "freeze", hashlib.md5(src.encode()).hexdigest(), "adopt",
          ",".join(adopt) or "-")


if __name__ == "__main__":
    main()
