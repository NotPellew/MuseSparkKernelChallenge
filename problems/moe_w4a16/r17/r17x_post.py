
# ---- r17 DFX plumbing (lab): the gemm binding takes k1grid (K1's grid size, for the K2 poll elision of DF == 3
# builds); rdy holds 64 ints (rdy[32] = K1 CTAs done); K3 zeroes 64.
def _gemm1(state, vi, grid, ids, x, inter, lstart, lcount, pdl, xpf, pfd, pfm, evf, w2kb, w2when, fz=0, cnt=None, dflow=0,
           dfl=0):
    _rdy_of(state)
    z = state["zrow"]
    il = "j" if _is_il2(vi) else "i" if _is_il(vi) else ""
    _EXT.gemm(vi, grid, ids, state["w13_q" + il], state["w13_s" + il], state["w13_gs"], x, inter, z, lstart, lcount,
              state["w13_nrb"], pdl, xpf, pfd, pfm, evf, state["w2_q"], state["w2_s"], state["w2_nrb"], w2kb, w2when,
              fz, cnt if fz else z, z, z, z, dflow, state["rdy"], 0, 0, 0, dfl, 0)


def _gemm2(state, vi, grid, ids, inter, y, lstart, lcount, pdl, xpf, pfd, pfm, evf, fz=0, cnt=None, topw=None, out=None,
           dflow=0, v1=-1, k1grid=0):
    _rdy_of(state)
    z = state["zrow"]
    il = "j" if _is_il2(vi) else "i" if _is_il(vi) else ""
    nt8, ad, nrbg = (VARIANTS[v1][3], VARIANTS[v1][8], _k1nrbg(state, v1, dflow)) if dflow else (0, 0, 0)
    _EXT.gemm(vi, grid, ids, state["w2_q" + il], state["w2_s" + il], state["w2_gs"], inter, y, z, lstart, lcount,
              state["w2_nrb"], pdl, xpf, pfd, pfm, evf, state["w2_q"], state["w2_s"], state["w2_nrb"], 0, 0,
              fz, cnt if fz else z, topw if fz else z, state["norm_w"] if fz else z, out if fz else z,
              dflow, state["rdy"], nt8, ad, nrbg, 0, k1grid)


def _fused(x, ids, topw, state, choice, lstart, lcount):
    _rdy_of(state)
    ext = _EXT
    bs = x.shape[0]
    v1, c1, v2, c2, pdl = choice[:5]
    df, fl = _dfl(pdl), _dff(pdl)
    x1, x2, pf1, pf2, pm, ev1, ev2, w2kb, w2when, fz = _knobs(choice)
    if v1 < 0:
        v1, c1, v2, c2, pdl = state["fallback3"][:5]
        x1, x2, pf1, pf2, pm, ev1, ev2, w2kb, w2when, fz = KNOBS0
        df = 0
    if not state["sf_fast"]:
        v1, v2 = state["sfgen_ids"]
    if fz and not state.get("fz_ok", False):
        fz = 0
    if fz:
        df = 0
    if not (_smem_ok(v1, bs) and _smem_ok(v2, bs)):
        v1, c1, v2, c2 = state["fallback3"][:4]
    if df:
        x2 = 0
    pdl = int(pdl) & 1
    inter = torch.empty((bs * 8, HD), dtype=torch.bfloat16, device=x.device)
    y = torch.empty((bs * 8, HD), dtype=torch.float32, device=x.device)
    out = torch.empty((bs, HD), dtype=torch.bfloat16, device=x.device)
    g1 = _grid(v1, bs, c1)
    _gemm1(state, v1, g1, ids, x, inter, lstart, lcount, False, x1, pf1, pm, ev1, w2kb, w2when, dflow=df, dfl=fl)
    _gemm2(state, v2, _grid(v2, bs, c2), ids, inter, y, lstart, lcount, bool(pdl), x2, pf2, pm, ev2, dflow=df, v1=v1,
           k1grid=g1)
    ext.combine(ids, topw, y, state["norm_w"], out, lstart, lcount, bool(pdl), state["rdy"], 64 if df else 0)
    return out


def prepare(weights):
    _RDY[0] = torch.zeros(64, dtype=torch.int32, device=weights["w13"].device)   # [0, 32) experts, [32] K1 CTAs done
    return _prepare_r15(weights)


def _dx(e, fl):   # DFX build (template DF == 3) with a DFL-equivalent flush window FL (stride 1)
    return (_dfk(_dfk(_dfk(e[0]))), e[1], _dfk(_dfk(_dfk(e[2]))), e[3], _dz(fl))
