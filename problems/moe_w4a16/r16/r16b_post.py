
# ---- r16b lab (LB, DQ build moe_cuda_src_r16q): DF + K2 dynamic task queue (a.dflow bit 2: task 0 static, later tasks
# from a global counter rdy[32] in expert-major order, grabbed two ahead, one __syncthreads per task) vs DF static.
# pdl 11 = 1 + 2 * (1|4) = DFg + DQ, 31 = 1 + 2 * (1|2|4|8) = DFd + DQ.
_DQG, _DQD = 11, 31
_DFZ_ARG = True


def prepare(weights):
    _RDY[0] = torch.zeros(64, dtype=torch.int32, device=weights["w13"].device)   # [0, 32) DF counters, [32] DQ queue
    return _prepare_r15(weights)


AB = {}
for _b in (256, 128, 1, 16, 32, 8):
    AB[_b] = [("R1", R1F[_b], 0), ("DFd", _df(R1F[_b], _DFD), 0), ("DFg", _df(R1F[_b], _DFG), 0),
              ("DQd", _df(R1F[_b], _DQD), 0), ("DQg", _df(R1F[_b], _DQG), 0)]
for _n, _b in NEAR.items():
    AB[_n] = [("R1", R1F[_b], 0), ("DFd", _df(R1F[_b], _DFD), 0), ("DQd", _df(R1F[_b], _DQD), 0)]
AB_BUCKETS = (256, 128, 1, 16, 32, 8, 192, 384, 96, 48, 24, 12, 4, 600)
PROBES = {}
LABSTREAM_BS = ()
DEFAULTS = {b: _df(R1F[b], _DQD) for b in R1F}   # timed = DFd + DQ everywhere
BUCKETS = tuple(sorted(DEFAULTS))
_k1, _k2 = {(8, 4, 1, 1, 1, 3, 0)}, {(8, 4, 1, 1, 1 + 256 * XLD2, 3, 0)}   # + fallback3
for _e in list(DEFAULTS.values()) + [x[1] for l in AB.values() for x in l]:
    for _k, _dst in ((_e[0], _k1), (_e[2], _k2)):
        nw, ks, rb, nt8, dss, ad, minb = _k
        _dst.add((nw, ks, rb, nt8, dss, minb, ad))
_K1_SHAPES, _K2_SHAPES = tuple(sorted(_k1)), tuple(sorted(_k2))
VARIANTS = []
for _gated, _shapes in ((1, _K1_SHAPES), (0, _K2_SHAPES)):
    for _nw, _ks, _rb, _nt8, _dss, _minb, _ad in _shapes:
        VARIANTS.append((_nw, _ks, _rb, _nt8, _dss, _gated, _minb, 0, _ad))
    VARIANTS.append((8, 2, 1, 2, 2 + (0 if _gated else 256 * XLD2), _gated, 2, 1, 0))   # generic-scale fallback variant
