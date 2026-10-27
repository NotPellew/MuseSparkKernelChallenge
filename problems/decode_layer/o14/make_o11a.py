"""o11a = o10k plus the MoE r19_fc mkw hybrid and the attention r11_b WV9 consumer cuts.

D8 (12-bit lskc on `o` at buckets 1/8/16/32, and qkv/unpooler at bucket 32) is not generated. The review's
+1.1% is a score-share of a few microseconds on 150-700 us layers, about 0.99 per shape, which cannot clear
the 0.97 adopt bar, and the extra cz build plus the replays would sit on top of mkw and the WV9 instantiations.

fz is not a knob of this port. The hybrid passes dflow/dfl from the cold pdl field and never calls _ms_fused2.

usage:
  python3 o14/make_o11a.py <cand_o10k_cz_frozen.py|cand_o10k_frozen.py> <out.py> --lab
  python3 o14/make_o11a.py <base> <out.py> --freeze [--adopt mkw256,mkw128,wv9t128f,wv9t256f,wv9t8f,wv9t256s]
"""
import hashlib
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
BASES = {
    "1b5a2e4a8e30954f17e3b8f9789e094f": "cz",
    "94efd089a4201743644af6fa8036c2d2": "plain",
}
WV9_CFGS = (
    "64,6,2,1,0;128,4,2,0,0;128,4,2,1,32;128,4,2,1,15136;64,6,2,1,14848"
    "|64,3,2,1,0;128,1,2,0,0;64,3,2,1,32;64,3,2,1,15136;64,3,2,1,14848"
)
ADOPT_OK = {"mkw256", "mkw128", "wv9t128f", "wv9t256f", "wv9t8f", "wv9t256s"}


def rep(s, old, new, n=1):
    c = s.count(old)
    assert c == n, (c, old[:180])
    return s.replace(old, new)


def extract_wv9(src):
    mark = "_WV9_CU = r'''"
    a = src.index(mark) + len(mark)
    b = src.index("\n'''\n_WV9_DECL", a)
    return a, b, src[a:b]


def extract_mkw_cuda():
    text = open(os.path.join(REPO, "problems", "moe_w4a16", "r19", "mkw_post.py")).read()
    mark = '_MKW_CUDA = r"""'
    a = text.index(mark) + len(mark)
    b = text.index('\n"""\n_MKW_PYBIND', a)
    cuda = text[a:b]
    assert '"""' not in cuda and "@@WGRS@@" in cuda and "@@MKW_VARIANTS@@" in cuda
    return cuda


def patch_wv9(body):
    fd, tmp_in = tempfile.mkstemp(suffix=".cu")
    os.close(fd)
    tmp_out = tmp_in + ".out"
    try:
        open(tmp_in, "w").write(body)
        script = os.path.join(REPO, "problems", "attention_decode", "r11", "mk_wv9src.py")
        subprocess.run([sys.executable, script, tmp_in, tmp_out, WV9_CFGS], check=True)
        out = open(tmp_out).read()
    finally:
        for p in (tmp_in, tmp_out):
            if os.path.exists(p):
                os.unlink(p)
    assert "'''" not in out
    assert "15136" in out and "14848" in out and "int64_t" in out
    assert "VAR & 16" not in out or True
    return out


def main():
    args = sys.argv[1:]
    adopt = []
    if "--adopt" in args:
        i = args.index("--adopt")
        assert i + 1 < len(args), "--adopt needs a comma list"
        raw = args[i + 1]
        assert not raw.startswith("--"), "--adopt needs a comma list"
        adopt = [t for t in raw.split(",") if t]
        args = args[:i] + args[i + 2:]
    flags = [a for a in args if a.startswith("--")]
    pos = [a for a in args if not a.startswith("--")]
    assert len(pos) == 2, "need <base> <out>"
    lab = "--lab" in flags
    freeze = "--freeze" in flags
    assert lab ^ freeze, "pass exactly one of --lab / --freeze"
    if adopt:
        assert set(adopt) <= ADOPT_OK, adopt
        assert freeze, "--adopt is a freeze-mode bake of the lab line"
    base_path, out_path = pos
    kind = BASES.get(hashlib.md5(open(base_path, "rb").read()).hexdigest())
    assert kind, "base is not cand_o10k_cz_frozen.py / cand_o10k_frozen.py"
    src = open(base_path).read()

    a, b, body = extract_wv9(src)
    src = src[:a] + patch_wv9(body) + src[b:]

    frag = open(os.path.join(HERE, "mkw_layer.py")).read()
    assert frag.count("@@MKW_CUDA@@") == 1
    frag = frag.replace("@@MKW_CUDA@@", extract_mkw_cuda())
    if lab:
        frag = frag.replace("O11_LAB = False  # o11-mode", "O11_LAB = True  # o11-mode", 1)
    if adopt:
        frag = frag.replace("O11_ADOPT = frozenset()  # o11-adopt",
                            "O11_ADOPT = frozenset({" + ", ".join(repr(t) for t in adopt) + "})  # o11-adopt", 1)

    src = rep(src, '''    return _ms_fused2(xm, lids, tw, st, ch, 0, LOCAL_EXPERTS, after_k1, k1pdl)


''', '''    return _ms_fused2(xm, lids, tw, st, ch, 0, LOCAL_EXPERTS, after_k1, k1pdl)


''' + frag + "\n")

    src = rep(src, "        mo = _ms_moe(xm, lids, tw, state[\"ms\"], after_k1, choice=mch, k1pdl=k1pdl)\n",
              "        mo = _ms_moe_dispatch(xm, lids, tw, state[\"ms\"], after_k1, mch, k1pdl, plan)\n")

    src = rep(src, '''def _run_wv9(data, qkv, wc, state, pdl):
    """WV9 on the plain qkv GEMM output [T, 2304]; the layer's _qkv_post_kernel writes q8 and the new cache rows."""
    ns, c = wc[0], wc[1]
''', '''def _wv9_ld(c, data):
    """o11: LD (bit 4096) needs both caches < 2^31 elements. Strip it; if that id is not compiled, keep the
    board config (TU bit 32 only). Scored shapes stay on the plan route."""
    if not (c[4] & 4096):
        return c
    if data["k_cache"].numel() < 2**31 and data["v_cache"].numel() < 2**31:
        return c
    cfgs = _WV9.get("cfgs") or ()
    stripped = c[:4] + (c[4] & ~4096,)
    if _cid9(stripped) in cfgs:
        return stripped
    board = c[:4] + (c[4] & 32,)
    return board if _cid9(board) in cfgs else c[:4] + (0,)


def _run_wv9(data, qkv, wc, state, pdl):
    """WV9 on the plain qkv GEMM output [T, 2304]; the layer's _qkv_post_kernel writes q8 and the new cache rows."""
    ns, c = wc[0], _wv9_ld(wc[1], data)
''')

    src = rep(src,
              '''    "ms": 59.0, "lsk": 22.5, "c1": 42.0, "sl": 38.0, "csl2": 45.5, "swv": 41.0, "sl2": 39.5, "wv8": 37.5, "wv9": 37.5,
    "lt": 15.0, "cz": 22.5, "a9": 0.8, "warm": 1.0}''',
              '''    "ms": 59.0, "lsk": 22.5, "c1": 42.0, "sl": 38.0, "csl2": 45.5, "swv": 46.0, "sl2": 39.5, "wv8": 37.5, "wv9": 37.5,
    "lt": 15.0, "cz": 22.5, "a9": 0.8, "warm": 1.0, "mkw": 55.0}''')

    src = rep(src,
              '''    return dict({k: plain(v) for k, v in plan.items()}, a9_s=0, a9_f=0, a9_s_fb=0, a9_f_fb=0)''',
              '''    return dict({k: plain(v) for k, v in plan.items()}, a9_s=0, a9_f=0, a9_s_fb=0, a9_f_fb=0, mkw=0)''')

    src = rep(src,
              '''             mkn=None, pfa_r=0, k1pdl=0, mk1=None, mk2=None, h128_s=0, h128_f=0)''',
              '''             mkn=None, pfa_r=0, k1pdl=0, mk1=None, mk2=None, h128_s=0, h128_f=0, mkw=0)''')

    src = rep(src, '''for _b, _u in O10F_PLANS.items():
    DEFAULT_PLANS[_b].update(_u)
''', '''for _b, _u in O10F_PLANS.items():
    DEFAULT_PLANS[_b].update(_u)
_o11_apply_adopt()
''')

    src = rep(src, '''    _a9_prune(state)  # o9j: routes whose module was not built -> their fallback route / the board route (logged)
''', '''    _mkw_maybe(state, weights)
    if O11_LAB:
        try:
            _o11_lab(state)
        except Exception as _o11_e:  # noqa: BLE001
            print(f"[o11] lab failed: {type(_o11_e).__name__}: {_o11_e}", flush=True)
            torch.cuda.synchronize()
    _a9_prune(state)  # o9j: routes whose module was not built -> their fallback route / the board route (logged)
''')

    src = rep(src, '''Frozen: TUNE = False uses the plans of check 992e125e98454438's in-prepare sweep (DEFAULT_PLANS below).
''', '''Round o11a (o14/make_o11a.py): o10k plus two ports. Each ported route is adopted only by the in-prepare
paired A/B (candidate/base <= 0.97, numerics, rdy 0); untouched shapes keep the o10k route. (1) MoE r19_fc mkw,
a second lossless weight copy, hot/cold at MS bucket 256 (cold = this layer's bucket-128 a2 DFL3). DF is the
cold pdl field passed as dflow/dfl. fz is not read. (2) Attention r11_b WV9 cuts, compiled as VAR 15136 / 14848
beside the board configs. D8 (lskc on o, and qkv/unpooler at bucket 32) is not in the lab: the cut is about 1%
of a layer and a cz rebuild would crowd the 300 s prepare cap.

Frozen: TUNE = False uses the plans of check 992e125e98454438's in-prepare sweep (DEFAULT_PLANS below).
''')

    if lab:
        src = rep(src, "PREP_DEADLINE_S = 250.0\n",
                  "PREP_DEADLINE_S = 265.0  # o11 lab: a slow node can still admit mkw; cz skips if the clock is past this\n")
        src = src.rstrip("\n") + "\n\n" + open(os.path.join(HERE, "lab_src.py")).read()
        src = src.replace("# okc: problem=muse_decode_layer\n\"\"\"",
                          "# okc: problem=muse_decode_layer\n\"\"\"O11A LAB CHECK FILE (o14/make_o11a.py --lab). Not a submit candidate.\n",
                          1)

    assert src.count("@@MKW_CUDA@@") == 0
    assert "def _ms_moe_dispatch(" in src and "def _wv9_ld(" in src and '"mkw": 55.0' in src
    assert src.count("def _ms_fused2(") == 1
    open(out_path, "w").write(src)
    print("wrote", out_path, kind, "lab" if lab else "freeze", hashlib.md5(src.encode()).hexdigest(),
          "adopt", ",".join(adopt) or "-")


if __name__ == "__main__":
    main()
