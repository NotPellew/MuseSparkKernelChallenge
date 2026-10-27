# ================================================================ r2 check F: second finalists sweep over the frozen D table
# (1) lsk at m <= 16 with non-power-of-2 cluster split S (3, 5, 6, 7: more CTAs per weight row block);
# (2) flashinfer mm_bf16 cuDNN backend for BF16 m >= 128 (ca88: pooler m256 32.00 vs 32.83 us);
# (3) router m >= 64: TMA with 32 W rows per CTA (half the atomics of 64-row tiles), plain and self-resetting.
_FIN_SHAPES_D = FIN_SHAPES
_fin_cands_d = _fin_cands
FIN_SHAPES_F = [("pooler", 256), ("pooler", 128), ("qkv_gate", 128), ("qkv_gate", 256), ("unpooler", 256), ("o", 256),
              ("o", 128), ("unpooler", 128), ("router", 256), ("router", 128), ("router", 64),
              ("qkv_gate", 1), ("qkv_gate", 8), ("unpooler", 1), ("unpooler", 8), ("router", 1), ("router", 8),
              ("qkv_gate", 16), ("router", 16), ("pooler", 1), ("pooler", 8)]


def _fin_cands_f(layer, m, n, k, inc, state):
    out = []
    if m <= 16 and _LSK is not None:
        hilo = layer == "router"
        nb_one = 1 if m <= 8 else 2
        for var, (vnb, rbw, d, hl) in LSK_VARS.items():
            if hl != hilo or vnb != nb_one:
                continue
            tiles = n // (rbw * 16)
            for s in (3, 5, 6, 7):
                if not 60 <= tiles * s <= 640 or s > k // 64 // 4:
                    continue
                if _LSK.lsk_occupancy(var, s, 0) < tiles:
                    continue
                for ev in (1, 0):
                    out.append(("lsk", (var, s, ev, 0)))
    if m >= 128 and layer != "router":
        out += [("cdn",), ("cublas",), ("cublas_t",) if layer in state.get("wt", {}) else ("cublas",), ("addmm",)]
    if layer == "router" and m >= 64:
        bm = 64 if m <= 64 else 128
        for split in ((16, 33) if m <= 128 else (8, 16)):
            for at in (1, 2):
                out.append(("tma", (bm, 32, 64, split, 4, 4, 0, at)))
        if inc[0] == "tma" and inc[1][7] == 1:
            out.append(("tma", inc[1][:7] + (2,)))
    seen, res = {inc}, []
    for c in out:
        if c not in seen:
            seen.add(c)
            res.append(c)
    return res


FIN_SHAPES = _FIN_SHAPES_D + [s for s in FIN_SHAPES_F if s not in _FIN_SHAPES_D]


def _fin_cands(layer, m, n, k, inc, state):
    out = (_fin_cands_d(layer, m, n, k, inc, state) if (layer, m) in _FIN_SHAPES_D else []) + \
        (_fin_cands_f(layer, m, n, k, inc, state) if (layer, m) in FIN_SHAPES_F else [])
    seen, res = {inc}, []
    for c in out:
        if c not in seen:
            seen.add(c)
            res.append(c)
    return res
