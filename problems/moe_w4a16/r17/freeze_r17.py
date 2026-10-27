"""r17: freeze a DFL (lean lazy-flush PDL dataflow) candidate. Same as r16/freeze_r16.py, with the r17 source
(r16 DF patches + r17 DFL patches, no test hooks), the flush window passed to the kernels (pdl >> 6), DF mode bits
(pdl >> 1) & 31, and DFL kernels = dss + 2 * 33554432 (template DF == 2) for entries whose pdl has bit 16 (lazy).
Original r16 docstring:
Freeze a DF (S3-lite dataflow) candidate from the board file: board CUDA source + the r16 DF patches (no test hooks),
board driver + DF launch plumbing (rdy counters, dflow / K1 tiling args, combine resets), the DF mode per bucket in
DEFAULTS' pdl field (1 = board, 3 = DF group release, 7 = DF per-warp release, 23 = DF deferred per-warp release), and a self-test / graph-validation
fallback that drops DF (the board path for that bucket) before the generic fallback3.
usage: python r16/freeze_r16.py <board.py> <out.py> <bucket>=<pdl>[,...] [--entry <bucket>=<python tuple (k1, c1, k2, c2, 1)>]...
(an --entry replaces that bucket's kernels before the DF mode is applied; the board entry stays the fallback)
(from problems/moe_w4a16)"""
import ast
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "r17"))
import make_src_r17  # noqa: E402

board, out, modes = sys.argv[1], sys.argv[2], sys.argv[3]
ENTRIES = {}
_av = sys.argv[4:]
while _av:
    assert _av[0] == "--entry", _av
    _k, _v = _av[1].split("=", 1)
    ENTRIES[int(_k)] = ast.literal_eval(_v)
    _av = _av[2:]
s = open(board).read()
s = make_src_r17.apply(s, hooks=False)


def rep(old, new, count=1):
    global s
    n = s.count(old)
    assert n == count, (n, old[:150])
    s = s.replace(old, new)


rep('''self-tests against an fp32 torch path
path and falls back (SGLang Marlin, else torch) if anything is unavailable.''',
    '''self-tests against an fp32 torch path
path and falls back (SGLang Marlin, else torch) if anything is unavailable.''', count=s.count('''self-tests against an fp32 torch path
path and falls back (SGLang Marlin, else torch) if anything is unavailable.'''))
i = s.index('were tuned on synthetic routings on H200."""')
s = s[:i] + ('were tuned on synthetic routings on H200.\n\nr17 DFL (pdl field 1 + 2 * 17 + 64 * FL of a table entry): PDL dataflow -- K1 releases per-expert counters of its\n'
             'finished tasks in the CTA\'s last FL tasks (lazy flush), K2 acquire-polls its task\'s expert instead of\n'
             'griddepcontrol.wait, so K2 runs in the SM slots K1\'s tail frees; the combine kernel zeroes the counters\n'
             'for the next call."""') + s[i + len('were tuned on synthetic routings on H200."""'):]

# ---- launch plumbing
a = s.index("def _gemm1(state, vi, grid")
b = s.index("# --------------------------------------------------------------------------------------------- fallbacks")
s = s[:a] + '''def _dfl(pdl):
    """DF mode from a table entry's pdl field: bit 0 of the result = dataflow on, bit 1 = per-warp release,
    bit 4 = lazy flush (r17 DFL kernels)."""
    return (int(pdl) >> 1) & 31


def _dff(pdl):
    """r17 DFL flush window (the CTA's last FL tasks release) from a table entry's pdl field."""
    return int(pdl) >> 6


def _k1nrbg(state, v1, df):
    """K1 releases per (expert, K1 tile): its row-block groups (x its ks == 0 warps with per-warp release)."""
    nw, ks, rb = VARIANTS[v1][0], VARIANTS[v1][1], VARIANTS[v1][2]
    rbg = nw // ks
    return (state["w13_nrb"] // (rbg * rb)) * (rbg if df & 2 else 1)


def _gemm1(state, vi, grid, ids, x, inter, lstart, lcount, pdl, xpf, pfd, pfm, evf, w2kb, w2when, fz=0, cnt=None, dflow=0,
           dfl=0):
    z = state["zrow"]
    il = "j" if _is_il2(vi) else "i" if _is_il(vi) else ""
    _EXT.gemm(vi, grid, ids, state["w13_q" + il], state["w13_s" + il], state["w13_gs"], x, inter, z, lstart, lcount,
              state["w13_nrb"], pdl, xpf, pfd, pfm, evf, state["w2_q"], state["w2_s"], state["w2_nrb"], w2kb, w2when,
              fz, cnt if fz else z, z, z, z, dflow, state["rdy"], 0, 0, 0, dfl)


def _gemm2(state, vi, grid, ids, inter, y, lstart, lcount, pdl, xpf, pfd, pfm, evf, fz=0, cnt=None, topw=None, out=None,
           dflow=0, v1=-1):
    z = state["zrow"]
    il = "j" if _is_il2(vi) else "i" if _is_il(vi) else ""
    nt8, ad, nrbg = (VARIANTS[v1][3], VARIANTS[v1][8], _k1nrbg(state, v1, dflow)) if dflow else (0, 0, 0)
    _EXT.gemm(vi, grid, ids, state["w2_q" + il], state["w2_s" + il], state["w2_gs"], inter, y, z, lstart, lcount,
              state["w2_nrb"], pdl, xpf, pfd, pfm, evf, state["w2_q"], state["w2_s"], state["w2_nrb"], 0, 0,
              fz, cnt if fz else z, topw if fz else z, state["norm_w"] if fz else z, out if fz else z,
              dflow, state["rdy"], nt8, ad, nrbg, 0)


def _fused(x, ids, topw, state, choice, lstart, lcount):
    ext = _EXT
    bs = x.shape[0]
    v1, c1, v2, c2, pdl = choice[:5]
    df, fl = _dfl(pdl), _dff(pdl)
    x1, x2, pf1, pf2, pm, ev1, ev2, w2kb, w2when, fz = _knobs(choice)
    if v1 < 0:   # no single-kernel path in this build: use the 3-kernel default
        v1, c1, v2, c2, pdl = state["fallback3"][:5]
        x1, x2, pf1, pf2, pm, ev1, ev2, w2kb, w2when, fz = KNOBS0
        df = 0
    if not state["sf_fast"]:
        v1, v2 = state["sfgen_ids"]
    if fz and not state.get("fz_ok", False):
        fz = 0
    if fz:
        df = 0   # DF runs with the separate combine kernel only (it resets the counters)
    if not (_smem_ok(v1, bs) and _smem_ok(v2, bs)):   # shape-only: this variant cannot run at this bs here
        v1, c1, v2, c2 = state["fallback3"][:4]
    if df:
        x2 = 0   # no L1 prefetch of inter lines ahead of their expert's poll
    pdl = int(pdl) & 1
    inter = torch.empty((bs * 8, HD), dtype=torch.bfloat16, device=x.device)
    y = torch.empty((bs * 8, HD), dtype=torch.float32, device=x.device)
    out = torch.empty((bs, HD), dtype=torch.bfloat16, device=x.device)
    if fz:   # combine folded into K2 (K1 zeroes the per-token arrival counters)
        cnt = torch.empty((bs,), dtype=torch.int32, device=x.device)
        _gemm1(state, v1, _grid(v1, bs, c1), ids, x, inter, lstart, lcount, False, x1, pf1, pm, ev1, w2kb, w2when, 1, cnt)
        _gemm2(state, v2, _grid(v2, bs, c2), ids, inter, y, lstart, lcount, bool(pdl), x2, pf2, pm, ev2, 1, cnt, topw, out)
        return out
    _gemm1(state, v1, _grid(v1, bs, c1), ids, x, inter, lstart, lcount, False, x1, pf1, pm, ev1, w2kb, w2when, dflow=df, dfl=fl)
    _gemm2(state, v2, _grid(v2, bs, c2), ids, inter, y, lstart, lcount, bool(pdl), x2, pf2, pm, ev2, dflow=df, v1=v1)
    ext.combine(ids, topw, y, state["norm_w"], out, lstart, lcount, bool(pdl), state["rdy"], 32 if df else 0)
    return out


''' + s[b:]

rep('''    state["bar"] = torch.zeros(2, dtype=torch.int32, device=dev)
''', '''    state["bar"] = torch.zeros(2, dtype=torch.int32, device=dev)
    # r16 DF: per-local-expert K1 task counters, scratch (zero here, returned to zero by every call's combine kernel)
    state["rdy"] = torch.zeros(32, dtype=torch.int32, device=dev)
''')
rep('''        state["table"] = {b: _entry(*v) for b, v in DEFAULTS.items()}''',
    '''        state["table"] = {b: _entry(*v) for b, v in DEFAULTS.items()}
        state["table_board"] = {b: _entry(*v) for b, v in DEFAULTS_BOARD.items()}   # r16: the DF-off fallback per bucket''')

# ---- self-test: a failing DF choice drops DF first (the board path), then fallback3
rep('''            if (not (err < 1e-2) or not torch.isfinite(got).all()) and ch[:4] != state["fallback3"][:4]:
                # r8: a failing bucket choice falls back to the 3-kernel default config for that bucket only
                b = min(BUCKETS, key=lambda c: (abs(math.log(c) - math.log(max(bs, 1))), c))''',
    '''            if (not (err < 1e-2) or not torch.isfinite(got).all()) and _dfl(ch[4]):
                # r16: a failing DF choice first runs the same kernels without DF (the board path for that bucket)
                b = min(BUCKETS, key=lambda c: (abs(math.log(c) - math.log(max(bs, 1))), c))
                _log(f"[prepare] WARNING self-test failed bs={bs} {dist} with bucket {b}'s DF choice (rel err {err:.3e}); "
                     f"bucket {b} -> no DF")
                ch = state["table_board"][b]
                state["table"][b] = ch
                got = _fused(d["hidden_states"], d["topk_ids"], d["topk_weights"], state, _with_fz(ch, 0), 0, 32)
                torch.cuda.synchronize()
                err = _rel(got, ref)
            if (not (err < 1e-2) or not torch.isfinite(got).all()) and ch[:4] != state["fallback3"][:4]:
                # r8: a failing bucket choice falls back to the 3-kernel default config for that bucket only
                b = min(BUCKETS, key=lambda c: (abs(math.log(c) - math.log(max(bs, 1))), c))''')

rep('''def _validate_table(state, weights):
    """Every bucket's choice must capture into a CUDA graph and replay to the eager result; else fall back."""
    dev = weights["w13"].device
    for b, ch in list(state["table"].items()):
        d = _synth(b, 777 + b, "normal", dev)''', '''def _validate_table(state, weights):
    """Every bucket's choice must capture into a CUDA graph and replay to the eager result; else fall back (r16: a DF
    choice first to the same kernels without DF, i.e. the board path for that bucket)."""
    dev = weights["w13"].device
    todo = list(state["table"].items())
    while todo:
        b, ch = todo.pop(0)
        d = _synth(b, 777 + b, "normal", dev)''')
rep('''            _log(f"[prepare] bucket {b} choice failed under graph capture ({type(e).__name__}: {str(e)[:150]}); "
                 f"using the 3-kernel fallback config")
            torch.cuda.synchronize()
            state["table"][b] = state["fallback3"]''', '''            torch.cuda.synchronize()
            if _dfl(ch[4]):
                _log(f"[prepare] bucket {b} DF choice failed under graph capture ({type(e).__name__}: {str(e)[:150]}); "
                     f"retrying without DF")
                state["table"][b] = state["table_board"][b]
                todo.append((b, state["table"][b]))
                continue
            _log(f"[prepare] bucket {b} choice failed under graph capture ({type(e).__name__}: {str(e)[:150]}); "
                 f"using the 3-kernel fallback config")
            state["table"][b] = state["fallback3"]''')

# ---- DEFAULTS pdl per bucket
a = s.index("DEFAULTS = {")
b = s.index("\n}\n", a) + 3
d0 = ast.literal_eval("{" + s[s.index("\n", a) + 1:b])
DFB = 33554432   # dss bit: DF-capable build of a variant (the board kernels stay byte-identical without it)
d = dict(d0)
d.update(ENTRIES)
for kv in [x for x in modes.split(",") if x]:
    k, v = kv.split("=")
    e = d[int(k)]
    if v.startswith("E"):   # r17 DFE build (template DF == 3): eager / strided flush, pdl = the number after E
        v = int(v[1:])
        d[int(k)] = (e[0][:4] + (e[0][4] + 3 * DFB,) + e[0][5:], e[1], e[2][:4] + (e[2][4] + 3 * DFB,) + e[2][5:], e[3], v) + tuple(e[5:])
        continue
    if int(v) >> 1:
        add = 2 * DFB if (int(v) >> 1) & 16 else DFB   # r17: lazy flush -> the DFL build (template DF == 2)
        d[int(k)] = (e[0][:4] + (e[0][4] + add,) + e[0][5:], e[1], e[2][:4] + (e[2][4] + add,) + e[2][5:], e[3], int(v)) + tuple(e[5:])
body = ("DEFAULTS_BOARD = {  # the input file's table (input file); the per-bucket DF-off fallback\n" + "".join(
    f"    {k}: {v!r},\n" for k, v in d0.items()) + "}\n"
    + "# r17: buckets with DFL PDL dataflow (pdl field 1 + 2 * 17 + 64 * FL, kernels dss + 2 * 33554432 = DFL builds)\n"
    + "DEFAULTS = {\n" + "".join(f"    {k}: {v!r},\n" for k, v in d.items()) + "}\n")
s = s[:a] + body + s[b:]
# shape lists: + the DF-capable kernels
for nm, idx in (("_K1_SHAPES", 0), ("_K2_SHAPES", 2)):
    i = s.index(nm + " = (")
    j = s.index("\n)\n", i)
    have = s[i:j]
    add = ""
    for e in d.values():
        k = e[idx]
        t = (k[0], k[1], k[2], k[3], k[4], k[6], k[5])   # (nw, ks, rb, nt8, dss, minb, adapt)
        if repr(t) not in have and repr(t) not in add:
            add += f"\n    {t!r},"
    s = s[:j] + add + s[j:]
assert "MOE_DF" not in s and "dflow" in s
open(out, "w").write(s)
print("wrote", out, {k: v[4] for k, v in d.items()})
