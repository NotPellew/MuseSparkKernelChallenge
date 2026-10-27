
# ---- r17e lab (stage A): WL = weight-load flavour of the GEMM rings (r17d U2: plain ld.global.v4 streamed our codes
# 5% faster than ld.global.nc.L1::no_allocate). dss + 134217728 * wl on both kernels: wl 1 = plain ld.global, 2 =
# ld.global.L1::no_allocate (weak), 3 = ld.global.nc (L1 allocate). Entries on the FD table (FC + bs256 a4k1L3):
# FD / W1 / W2 (/ W3 at the decode buckets); bucket 512 candidates at 384 / 512 / 600: board s2m2x4 vs a4k1L3 (+W1);
# U2 v2 (bs600 routing): block-ordered stream in all 4 load flavours. Timed = FD's table (2nd sample of FD).
_WLB = 134217728


def _wl(e, f):
    k1, c1, k2, c2, p = e
    return (k1[:4] + (k1[4] + f * _WLB,) + k1[5:], c1, k2[:4] + (k2[4] + f * _WLB,) + k2[5:], c2, p)


FD_DEF = {1: R1F[1], 8: _dl(R1F[8], 2), 16: _dl(R1F[16], 2), 32: _dl(R1F[32], 2), 128: _dl(R1F[128], 3),
          256: _dl(_A4K1, 3), 512: R1F[512], 1024: R1F[1024]}
AB = {}
for _b in (16, 8, 32, 1):
    _e = FD_DEF[_b]
    AB[_b] = [("FD", _e, 0), ("W1", _wl(_e, 1), 0), ("W2", _wl(_e, 2), 0), ("W3", _wl(_e, 3), 0)]
for _b in (128, 256):
    _e = FD_DEF[_b]
    AB[_b] = [("FD", _e, 0), ("W1", _wl(_e, 1), 0), ("W2", _wl(_e, 2), 0)]
AB[256] += [("R1L3", _dl(R1F[256], 3), 0)]
AB[128] += [("a4k1L3", _dl(_A4K1, 3), 0)]   # dequant-once K1 at the 128 bucket (LA a4both +5.0: the a4 K2 hurt there)
AB[96] = [("FD", FD_DEF[128], 0), ("a4k1L3", _dl(_A4K1, 3), 0)]
for _n in (384, 512, 600):
    AB[_n] = [("R512", R1F[512], 0), ("a4k1L3", _dl(_A4K1, 3), 0), ("a4k1L3W1", _wl(_dl(_A4K1, 3), 1), 0)]
AB[12] = [("FD", FD_DEF[16], 0), ("W1", _wl(FD_DEF[16], 1), 0)]
AB[300] = [("FD", FD_DEF[256], 0), ("W1", _wl(FD_DEF[256], 1), 0), ("R1L3", _dl(R1F[256], 3), 0)]
AB_BUCKETS = (16, 8, 32, 1, 128, 256, 12, 96, 300, 384, 512, 600)
PROBES = {}
U2_BS = (600,)
LABSTREAM_BS = U2_BS


def _lab_stream_lines(state, bs, datas, flush, lines):
    if not hasattr(_EXT, "lab_stream2"):
        lines.append("[lab] no lab_stream2")
        return
    dev = flush.device
    out = torch.zeros(4, dtype=torch.int32, device=dev)
    tiny = torch.zeros(1, device=dev)
    emp = _graph_time(lambda: tiny.add_(1), flush, reps=9)
    q = state["w13_q"]
    ev = q[0].numel() // 4
    for d in datas[:2]:
        ids = d["topk_ids"]
        el = torch.unique(ids[(ids >= 0) & (ids < 32)]).to(torch.int32).contiguous()
        ne = int(el.numel())
        mb = ne * ev * 16 / 1e6
        res = []
        tests = [("slab264u8", lambda: _EXT.lab_stream(q, el, ev, max(1, round(264 / ne)), 8, out))]
        for f in (0, 1, 2, 3):
            tests.append((f"blk528u8f{f}", lambda f=f: _EXT.lab_stream2(q, el, ev, 528, 8, f, out)))
            tests.append((f"blk264u16f{f}", lambda f=f: _EXT.lab_stream2(q, el, ev, 264, 16, f, out)))
        for tag, fn in tests:
            t = statistics.median(_graph_time(fn, flush, reps=9) for _ in range(3))
            res.append(f"{tag} {t:.1f}us {mb / max(t - emp, 1e-3) / 1e3:.2f}TB/s")
        lines.append(f"bs{bs} U2 {mb:.0f}MB/{ne}e empty={emp:.2f} " + " | ".join(res))


DEFAULTS = dict(FD_DEF)   # timed = FD's table
BUCKETS = tuple(sorted(DEFAULTS))
AB_ROUNDS = 3
TUNE_SEEDS = (11, 22, 33, 44, 55)
TUNE_BUDGET_S = 150.0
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
