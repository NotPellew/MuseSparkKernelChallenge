"""o12 MoE stage: o11b plus r20's fused warp-specialized kernel at T128 and T256.

Replaces mkw256 (does not stack it). ws_min is {128: 91, 256: 182}. Deadline stays 265,
failsafe stays 290. Attention spans are copied through unchanged so make_o12_att.py can
apply onto this output.

usage:
  python3 o15/make_o12_moe.py                 # lab: FA CUDA, O12_LAB, writes cand_o12_moe_lab_cz.py
  python3 o15/make_o12_moe.py --freeze <out>  # frozen stage: FB CUDA (WSK_PFENCE=1), no lab A/B
"""
import hashlib
import os
import py_compile
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
LAYER = os.path.dirname(HERE)
REPO = os.path.dirname(os.path.dirname(LAYER))
BASE = os.path.join(LAYER, "o14", "cand_o11b_lab_cz.py")
R20_FA = os.path.join(REPO, "problems", "moe_w4a16", "r20", "cand_r20_fa.py")
R20_FB = os.path.join(REPO, "problems", "moe_w4a16", "r20", "cand_r20_fb.py")
OUT = os.path.join(HERE, "cand_o12_moe_lab_cz.py")
BASE_MD5 = "da2904a5f4b5c9d7a66bdccaa81146e6"
R20_FA_MD5_PREFIX = "82ac212a"
R20_FB_MD5_PREFIX = "a507374d"

SPANS = (
    ("# ============================================================================ fused attention (K1)",
     "# ============================================================================ fused MoE experts (MS)"),
    ("# ============================================================================ C1 attention (round 2)",
     "# ============================================================================ SL attention (round 4)"),
    ("# ============================================================================ SL attention (round 4)",
     "# ============================================================================ round o9: attention track r8 kernels"),
    ("# ============================================================================ round o9: attention track r8 kernels",
     "# ============================================================================ round o9h: WV9 (attention track r9)"),
    ("# ============================================================================ round o9h: WV9 (attention track r9)",
     "# ---- o9j: one prepare deadline"),
)

DISPATCH_OLD = '''def _ms_moe_dispatch(xm, lids, tw, st, after_k1, choice, k1pdl, plan):
    """Hybrid only when the plan asks and this token count's MS bucket has a kw entry that accepted the bs."""
    kw = st.get("kw")
    if kw and plan.get("mkw"):
        b = _ms_ms_bucket(xm.shape[0])
        e = kw.get(b)
        if e is not None and st["kw_min"].get(b, 0) <= xm.shape[0] <= st["kw_mx"].get(b, 0):
            return _ms_kw_fused(xm, lids, tw, st, e, 0, LOCAL_EXPERTS, after_k1, k1pdl)
    return _ms_moe(xm, lids, tw, st, after_k1, choice, k1pdl)
'''

DISPATCH_NEW = '''def _ms_moe_dispatch(xm, lids, tw, st, after_k1, choice, k1pdl, plan):
    """wsk first (plain launch; refused when k1pdl is set), then the mkw hybrid, then the board path."""
    ws = st.get("ws")
    if ws and plan.get("wsk") and not k1pdl:
        b = _ms_ms_bucket(xm.shape[0])
        ent = ws.get(b)
        if ent is not None and st["ws_min"].get(b, 0) <= xm.shape[0] <= st["ws_mx"].get(b, 0):
            return _wsk_run(xm, lids, tw, st, ent, after_k1)
    kw = st.get("kw")
    if kw and plan.get("mkw"):
        b = _ms_ms_bucket(xm.shape[0])
        e = kw.get(b)
        if e is not None and st["kw_min"].get(b, 0) <= xm.shape[0] <= st["kw_mx"].get(b, 0):
            return _ms_kw_fused(xm, lids, tw, st, e, 0, LOCAL_EXPERTS, after_k1, k1pdl)
    return _ms_moe(xm, lids, tw, st, after_k1, choice, k1pdl)
'''

DISPATCH_FREEZE = '''def _ms_moe_dispatch(xm, lids, tw, st, after_k1, choice, k1pdl, plan):
    """wsk first. A refused cooperative launch ran nothing (rdy untouched); then mkw, then the board path."""
    ws = st.get("ws")
    if ws and plan.get("wsk") and not k1pdl:
        b = _ms_ms_bucket(xm.shape[0])
        ent = ws.get(b)
        if ent is not None and st["ws_min"].get(b, 0) <= xm.shape[0] <= st["ws_mx"].get(b, 0):
            try:
                return _wsk_run(xm, lids, tw, st, ent, after_k1)
            except _WskRefused:
                pass
    kw = st.get("kw")
    if kw and plan.get("mkw"):
        b = _ms_ms_bucket(xm.shape[0])
        e = kw.get(b)
        if e is not None and st["kw_min"].get(b, 0) <= xm.shape[0] <= st["kw_mx"].get(b, 0):
            return _ms_kw_fused(xm, lids, tw, st, e, 0, LOCAL_EXPERTS, after_k1, k1pdl)
    return _ms_moe(xm, lids, tw, st, after_k1, choice, k1pdl)
'''

# Judge 941431ab skipped the o11b A/B (budget). d4dff970 ran it and printed [o11b] ADOPT none.
# Shipped 1/8/16 rows stay. The new o rows and bucket 32 are not baked, and CZ_O11B is empty so the A/B does not re-run.
CZ_LAB = '''# o11b rows (CZ_O11B) are checked here and adopted only by _o11b_lab. Shipped rows stay unconditional.
CZ_O11B = {(1, "o"), (8, "o"), (16, "o"), (32, "o"), (32, "qkv"), (32, "pooler"), (32, "unpooler")}
CZ_PLAN = {
    1: {"pooler": (132, 2, 1, 0, 0), "qkv": (132, 3, 0, 0, 2), "o": (132, 1, 1, 0, 2)},
    8: {"pooler": (102, 2, 1, 0, 0), "qkv": (132, 3, 0, 0, 2), "o": (102, 1, 1, 0, 2)},
    16: {"pooler": (138, 2, 1, 0, 0), "unpooler": (104, 1, 1, 0, 0), "qkv": (138, 4, 0, 0, 2),
        "o": (104, 1, 1, 0, 2)},
    32: {"o": (108, 1, 0, 0, 2), "qkv": (108, 3, 1, 0, 2), "pooler": (108, 2, 0, 0, 0),
         "unpooler": (108, 1, 0, 0, 0)},
}'''

CZ_FROZEN = '''# Shipped rows only. o11b judge rows were not adopted (941431ab skipped the A/B; d4dff970: [o11b] ADOPT none).
CZ_O11B = set()
CZ_PLAN = {
    1: {"pooler": (132, 2, 1, 0, 0), "qkv": (132, 3, 0, 0, 2)},
    8: {"pooler": (102, 2, 1, 0, 0), "qkv": (132, 3, 0, 0, 2)},
    16: {"pooler": (138, 2, 1, 0, 0), "unpooler": (104, 1, 1, 0, 0), "qkv": (138, 4, 0, 0, 2)},
}'''

# Dormant moe::LoadRing consume paths (PT and BK are uncompiled). Fence after the generic LDS reads,
# before the empty release, matching cand_r20_fb.py consume_cpa. Not the wsk CUDA body.
PT_ARRIVE = "      mbar_arrive(mbar + ((uint32_t)DSS + sl) * 8u);   // release semantics: the reads above are performed first"
PT_FENCE = "      fence_proxy_async();   // generic LDS reads above -> the producer's async-proxy refill of this slot"
BK_SYNC = "    __syncwarp();   // every lane has read the stage before it is refilled"
BK_FENCE = "    if constexpr (BK) fence_proxy_async();   // every lane: generic LDS reads -> lane 0's async-proxy refill"

CORE_LAB = '''def _ws_fused1_core(x, ids, state, key, inter, y, lstart, lcount):
    vi = _wsk_vid(key)
    _WSK["ext"].wsk_fused(vi, _wsk_grid(state, vi, x.shape[0]), ids, state["ws_w13"], state["w13_gs"], x, inter,
                          state["ws_w2"], state["w2_gs"], y, lstart, lcount, state["ws_w13_ntile"],
                          state["ws_w2_ntile"], state["rdy"], int(WSK_SLOW), int(_WSK_TEST.get("k2nrbg", 0)))
'''

CORE_FREEZE = '''class _WskRefused(RuntimeError):
    """The fused cooperative launch was refused (nothing ran, rdy untouched): the caller takes the board path."""


def _ws_fused1_core(x, ids, state, key, inter, y, lstart, lcount):
    vi = _wsk_vid(key)
    rc = _WSK["ext"].wsk_fused(vi, _wsk_grid(state, vi, x.shape[0]), ids, state["ws_w13"], state["w13_gs"], x, inter,
                               state["ws_w2"], state["w2_gs"], y, lstart, lcount, state["ws_w13_ntile"],
                               state["ws_w2_ntile"], state["rdy"], int(WSK_SLOW), int(_WSK_TEST.get("k2nrbg", 0)),
                               int(WSK_COOP))
    if rc:
        raise _WskRefused(f"wsk fused launch refused: cudaError {rc}")
'''

RUN_EXCEPT_LAB = '''        _ms_EXT.combine(lids, tw, y, st["norm_w"], out, 0, LOCAL_EXPERTS, True, st["rdy"], 32)
        return out
    except Exception:
'''

RUN_EXCEPT_FREEZE = '''        _ms_EXT.combine(lids, tw, y, st["norm_w"], out, 0, LOCAL_EXPERTS, True, st["rdy"], 32)
        return out
    except _WskRefused:
        raise
    except Exception:
'''


def rep(s, old, new, n=1):
    c = s.count(old)
    assert c == n, (c, old[:180])
    return s.replace(old, new)


def span(text, start, end):
    i = text.index(start)
    j = text.index(end)
    assert j > i, (start, end)
    return text[i:j]


def raw_body(text, mark, closer):
    a = text.index(mark) + len(mark)
    b = text.index(closer, a)
    body = text[a:b + 1]  # include the newline that precedes the closing quotes
    assert body.startswith("\n") and '"""' not in body and not body.endswith("\\")
    return body


def extract_cuda(text):
    body = raw_body(text, '_WSK_CUDA = r"""', '\n"""\n_WSK_PYBIND')
    assert "@@WGRS@@" in body and "@@WSK_VARIANTS@@" in body
    return body


def extract_pybind(text):
    return raw_body(text, '_WSK_PYBIND = r"""', '\n"""\n')


def fence_loadring(src):
    """PT and BK releases in the decode file's moe::LoadRing. Counted before the wsk body is inserted."""
    assert src.count(PT_ARRIVE) == 1 and src.count(BK_SYNC) == 1, (src.count(PT_ARRIVE), src.count(BK_SYNC))
    assert src.count(PT_FENCE) == 0 and src.count(BK_FENCE) == 0
    src = rep(src, PT_ARRIVE, PT_FENCE + "\n" + PT_ARRIVE)
    src = rep(src, BK_SYNC, BK_FENCE + "\n" + BK_SYNC)
    return src


# cand_r20_fc.py's prepare sweep, decode side. The CUDA body is unchanged (fb == fc). A cooperative
# launch that is refused inside a later judge capture invalidates that capture, so every T this
# bucket can dispatch is launched once eagerly, before the bucket is published. T128 is swept only
# when "wsk128" is adopted; o12b leaves it off. Deadlines stay 265 / 290.
SWEEP_FN = '''def _wsk_sweep_bucket(state, b, ent, mx):
    """Every T _ms_ms_bucket routes to this bucket, from WS_MIN through the occupancy cap.
    Each size is launched once, eagerly, on the current stream, with its exact cooperative grid,
    and compared to the board path. A refusal or a mismatch raises. The caller has not enabled
    the bucket, so a refused launch never reaches a graph capture."""
    lo = int(WS_MIN[b])
    sizes = [bb for bb in range(lo, int(mx) + 1) if _ms_ms_bucket(bb) == b]
    if not sizes:
        return 0.0
    dev = state["norm_w"].device
    key = ent[1]
    x, lids, tw = _wsk_synth(sizes[-1], 991 + b, dev, "normal")
    worst = 0.0
    t0 = time.time()
    for i, bb in enumerate(sizes):
        xb, ib, wb = x[:bb], lids[:bb].contiguous(), tw[:bb].contiguous()
        state["rdy"].zero_()
        ref = _ms_fused2(xb, ib, wb, state, _ms_pick(state, bb), 0, LOCAL_EXPERTS)
        got = _ws_fused1(xb, ib, wb, state, key, 0, LOCAL_EXPERTS)
        err = _rel(got, ref)
        rdy = int(state["rdy"].abs().sum())
        if rdy != 0 or not (err < 1e-2) or not bool(torch.isfinite(got).all()):
            raise RuntimeError(f"sweep bs {bb}: rel {err:.3e} rdy {rdy}")
        worst = max(worst, err)
        del got, ref, xb, ib, wb
        if (i + 1) % 200 == 0:
            print(f"[wsk] bucket {b}: sweep {i + 1}/{len(sizes)} ({time.time() - t0:.1f}s)", flush=True)
    torch.cuda.synchronize()
    if int(state["rdy"].abs().sum()) != 0:
        raise RuntimeError(f"sweep bs {sizes[-1]}: rdy not reset")
    print(f"[wsk] bucket {b}: sweep bs {sizes[0]}-{sizes[-1]} ({len(sizes)} sizes) "
          f"launched in {time.time() - t0:.1f}s, worst vs board {worst:.1e}", flush=True)
    return worst


'''


def freeze_wsk(src):
    """FB caller, T-guard aligned with WS_MIN, T128 A/B off. The CUDA string itself is already the FB body."""
    src = rep(src,
              "# ============================================================================ o12 MoE: wsk Fh (MoE r20 cand_r20_fa.py, layer driver)\n"
              "# One persistent plain-launch kernel (gated 2) at MS buckets 128 and 256. CUDA is cand_r20_fa.py's\n"
              "# _WSK_CUDA / _WSK_PYBIND, verbatim, so sm_90a builds module moe_wsk_04d59db9224f. This replaces mkw256.\n",
              "# ============================================================================ o12 MoE: wsk Fh (MoE r20 cand_r20_fb.py, layer driver)\n"
              "# One persistent cooperative launch (gated 2) at MS bucket 256. CUDA is cand_r20_fb.py's\n"
              "# _WSK_CUDA / _WSK_PYBIND (WSK_PFENCE defaults to 1). The module hash is not moe_wsk_04d59db9224f.\n")
    src = rep(src, "O12_LAB = True  # o12-mode: T128 paired A/B. Do not bake a local ratio into O12_ADOPT.\n",
              "O12_LAB = False  # o12 freeze: judge d4dff970 rejected T128; do not re-time it\n")
    src = rep(src, "WSK_SLOW = 0\n_WSK = {}\n",
              "WSK_SLOW = 0\nWSK_COOP = 1  # cand_r20_fb: cooperative launch; a refused grid runs nothing\n_WSK = {}\n")
    src = rep(src, "    lo = max(1, int(b / 1.42) + 1) if b > 1 else 1\n",
              "    lo = max(1, int(b / 1.42) + 1, WS_MIN[b]) if b > 1 else 1\n")
    src = rep(src, CORE_LAB, CORE_FREEZE)
    src = rep(src, RUN_EXCEPT_LAB, RUN_EXCEPT_FREEZE)
    src = rep(src, "def _wsk_prepare(state, weights):\n", SWEEP_FN + "def _wsk_prepare(state, weights):\n")
    src = rep(src,
              "                err, mx = _wsk_selftest_bucket(st, b, ent, occ)\n"
              "                worst = max(worst, err)\n"
              "                st[\"ws\"][b] = ent\n",
              "                err, mx = _wsk_selftest_bucket(st, b, ent, occ)\n"
              "                worst = max(worst, err)\n"
              "                if b == 256 or (b == 128 and \"wsk128\" in O12_ADOPT):\n"
              "                    worst = max(worst, _wsk_sweep_bucket(st, b, ent, mx))\n"
              "                st[\"ws\"][b] = ent\n")
    return src


def main():
    args = sys.argv[1:]
    freeze = "--freeze" in args
    if freeze:
        args = [a for a in args if a != "--freeze"]
        assert len(args) == 1 and not args[0].startswith("--"), "usage: make_o12_moe.py --freeze <out.py>"
        out = args[0]
        r20_path, r20_prefix = R20_FB, R20_FB_MD5_PREFIX
    else:
        assert args == [], "lab mode takes no arguments (it writes cand_o12_moe_lab_cz.py)"
        out = OUT
        r20_path, r20_prefix = R20_FA, R20_FA_MD5_PREFIX
    base_md5 = hashlib.md5(open(BASE, "rb").read()).hexdigest()
    assert base_md5 == BASE_MD5, base_md5
    r20_md5 = hashlib.md5(open(r20_path, "rb").read()).hexdigest()
    assert r20_md5.startswith(r20_prefix), r20_md5
    r20 = open(r20_path).read()
    cuda = extract_cuda(r20)
    pybind = extract_pybind(r20)
    gen = r20[r20.index("def _wsk_gen_rs():"):r20.index("\n\n# (nc consumer")]
    src0 = open(BASE).read()
    frag = open(os.path.join(HERE, "wsk_layer.py")).read()
    assert frag.count("@@WSK_CUDA@@") == 1 and frag.count("@@WSK_PYBIND@@") == 1
    assert gen.strip() == frag[frag.index("def _wsk_gen_rs():"):frag.index("\n\ndef _wsk_s(")].strip(), "gen_rs drifted"
    frag = frag.replace("@@WSK_CUDA@@", cuda, 1).replace("@@WSK_PYBIND@@", pybind, 1)
    assert "@@WSK_CUDA@@" not in frag and "@@WSK_PYBIND@@" not in frag
    if freeze:
        assert "#ifndef WSK_PFENCE" in cuda and "#define WSK_PFENCE 1" in cuda
        assert cuda.count("if (WSK_PFENCE) fence_proxy_async();") == 2, cuda.count("if (WSK_PFENCE) fence_proxy_async();")
        assert "int64_t coop" in cuda

    src = src0
    if freeze:
        src = rep(src, CZ_LAB, CZ_FROZEN)
        src = rep(src, '_CZ_W = {"qkv": "qkv_gate", "pooler": "pooler", "unpooler": "unpooler", "o": "o"}',
                  '_CZ_W = {"qkv": "qkv_gate", "pooler": "pooler", "unpooler": "unpooler"}')
        src = fence_loadring(src)
        src = rep(src, '"""O11B LAB CHECK FILE (o14/make_o11b.py). Not a submit candidate.\n',
                  '"""O12B FROZEN. att(moe(o11b(o11a))): fenced wsk (cand_r20_fb CUDA, same body as cand_r20_fc; '
                  'WSK_PFENCE=1, WSK_COOP=1) plus the fc prepare sweep. T256 on self-test, T128 off, '
                  'o11b rows off, attention t32s+t256s.\n')
        src = rep(src, DISPATCH_OLD, DISPATCH_FREEZE)
    else:
        src = rep(src, '"""O11B LAB CHECK FILE (o14/make_o11b.py). Not a submit candidate.\n',
                  '"""O12 MOE LAB (o15/make_o12_moe.py). MoE half. Not a submit candidate.\n')
        src = rep(src, DISPATCH_OLD, DISPATCH_NEW)
    banner = "# ============================================================================ launchers\n"
    src = rep(src, banner, frag.rstrip("\n") + "\n\n" + banner)
    src = rep(src,
              '    "lt": 15.0, "cz": 30.0, "a9": 0.8, "warm": 1.0, "mkw": 55.0}  # o11b: 22.5 + 4.0 repack + 3.5 A/B',
              '    "lt": 15.0, "cz": 30.0, "a9": 0.8, "warm": 1.0, "mkw": 55.0, "wsk": 46.0}  # o12: wsk replaces mkw on the success path')
    src = rep(src,
              "    return dict({k: plain(v) for k, v in plan.items()}, a9_s=0, a9_f=0, a9_s_fb=0, a9_f_fb=0, mkw=0)\n",
              "    return dict({k: plain(v) for k, v in plan.items()}, a9_s=0, a9_f=0, a9_s_fb=0, a9_f_fb=0, mkw=0, wsk=0)\n")
    src = rep(src,
              "             mkn=None, pfa_r=0, k1pdl=0, mk1=None, mk2=None, h128_s=0, h128_f=0, mkw=0)\n",
              "             mkn=None, pfa_r=0, k1pdl=0, mk1=None, mk2=None, h128_s=0, h128_f=0, mkw=0, wsk=0)\n")
    src = rep(src,
              """            f"pfu={p['pfu']}@{p['pfu_at']} pfl={p['pfline']} mkn={_fmt_mkn(p.get('mkn'))} pfr={p.get('pfa_r', 0)} k1p={p.get('k1pdl', 0)} mk={_fmt_mk(p.get('mk1'))}/{_fmt_mk(p.get('mk2'))} h128={p.get('h128_s', 0)}{p.get('h128_f', 0)} cb={''.join(str(int(v)) for v in (p.get('cbnd') or (0, 0, 0)))} sl={p.get('sl', 0)}{'p' if p.get('sl_pdl', 0) else ''}")\n""",
              """            f"pfu={p['pfu']}@{p['pfu_at']} pfl={p['pfline']} mkn={_fmt_mkn(p.get('mkn'))} pfr={p.get('pfa_r', 0)} k1p={p.get('k1pdl', 0)} mk={_fmt_mk(p.get('mk1'))}/{_fmt_mk(p.get('mk2'))} h128={p.get('h128_s', 0)}{p.get('h128_f', 0)} cb={''.join(str(int(v)) for v in (p.get('cbnd') or (0, 0, 0)))} sl={p.get('sl', 0)}{'p' if p.get('sl_pdl', 0) else ''} wsk={int(p.get('wsk', 0))}")\n""")
    src = rep(src, "    _mkw_maybe(state, weights)\n    if O11_LAB:\n",
              "    _wsk_maybe(state, weights)\n    if O11_LAB:\n")
    if freeze:
        src = freeze_wsk(src)

    for a, b in SPANS:
        assert span(src0, a, b) == span(src, a, b), a
    assert extract_cuda(src) == cuda and extract_pybind(src) == pybind
    assert "@@WSK_CUDA@@" not in src and "@@WSK_PYBIND@@" not in src
    assert "@@WGRS@@" in src and "@@WSK_VARIANTS@@" in src
    assert src.count("def _ms_moe_dispatch(") == 1
    assert src.count("def _ws_fused1(") == 1 and src.count("def _wsk_maybe(") == 1
    assert src.count("def _mkw_maybe(") == 1
    assert src.count("_mkw_maybe(state, weights)") == 4  # the def plus three fallback calls
    assert "PREP_DEADLINE_S = 265.0" in src and "PREP_FAILSAFE_S = 290.0" in src
    assert '"wsk": 46.0' in src and '"mkw": 55.0' in src and '"cz": 30.0' in src
    assert "O11_LAB = False" in src and "O11_ADOPT = frozenset({'mkw256', 'wv9t256f'})" in src
    assert "WS_MIN = {128: 91, 256: 182}" in src
    if freeze:
        assert "O12_LAB = False" in src and "O12_LAB = True" not in src
        assert "O12_ADOPT = frozenset()" in src and "WSK_COOP = 1" in src
        assert "int(WSK_COOP)" in src and "class _WskRefused" in src
        assert src.count("except _WskRefused:") == 2  # _wsk_run re-raise, dispatch fallthrough
        assert "lo = max(1, int(b / 1.42) + 1, WS_MIN[b]) if b > 1 else 1" in src
        assert src.count(PT_FENCE + "\n" + PT_ARRIVE) == 1  # decode moe::LoadRing; the wsk body has its own WSK_PFENCE sites
        assert src.count(BK_FENCE + "\n" + BK_SYNC) == 1
        assert src.count("if (WSK_PFENCE) fence_proxy_async();") == 2
        assert CZ_FROZEN in src and CZ_LAB not in src
        assert '32: {"o":' not in src
        assert "def _wsk_sweep_bucket(" in src and src.count("_wsk_sweep_bucket(st, b, ent, mx)") == 1
        assert 'if b == 256 or (b == 128 and "wsk128" in O12_ADOPT):' in src
    else:
        assert "O12_LAB = True" in src and "O12_ADOPT = frozenset()" in src
        assert "WSK_COOP" not in src and "class _WskRefused" not in src
        assert "def _wsk_sweep_bucket(" not in src
    open(out, "w").write(src)
    py_compile.compile(out, doraise=True)
    print("wrote", out, hashlib.md5(src.encode()).hexdigest(), "lines", src.count("\n") + 1, "freeze" if freeze else "lab")


if __name__ == "__main__":
    sys.exit(main())
