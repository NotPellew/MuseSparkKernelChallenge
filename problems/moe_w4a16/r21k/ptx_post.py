

# =============================================================================================== r21k: ptx
# Stage-packed TMA feed for the existing board PT consumer. One bulk copy per stage, one empty arrival per
# consumer warp, S=2 (two CTAs/SM where the x ring fits). K2 keeps DFL; the both-GEMM variant is DF-off.
PTX_BIT = 134217728
PTX_S = int(os.environ.get("MOE_PTX_S", "2"))
PTX_MODE = os.environ.get("MOE_PTX_MODE", "K")
PTX_BUCKETS = (1, 4, 8, 16, 32)
PTX_MAX_BS = 64


def _ptx_patch(old, new, count=1):
    global CUDA_SRC
    assert CUDA_SRC.count(old) == count, (old[:120], CUDA_SRC.count(old), count)
    CUDA_SRC = CUDA_SRC.replace(old, new)


_ptx_patch("  static_assert(DFC <= 2 && !(DFC == 2 && PT), \"DF build flavour (DFL needs every warp in phase_loop)\");",
           "  static_assert(DFC <= 2 && !(DFC == 2 && PT && GATED), \"DFL K1 needs every consumer warp in phase_loop\");")
_ptx_patch("                   | (((DSSE / 8388608) % 4) << 6);   // r15: + 8388608 * br: BR (R = 2^br interleaved task order)",
           "                   | (((DSSE / 8388608) % 4) << 6)   // r15: + 8388608 * br: BR (R = 2^br interleaved task order)\n"
           "                   | (((DSSE / 134217728) % 2) << 8);  // r21k: stage-packed TMA + per-warp empty arrivals")
_ptx_patch("  const size_t ngrp = (size_t)(a.nrb >> 3);",
           "  const size_t ngrp = (size_t)(a.nrb >> 3);\n  constexpr bool PTX = (LH & 256) != 0;")
_ptx_patch("        if (GB == 8) {\n"
           "          bulk_g2s(dst + k * KSB, blk, (uint32_t)BLK, full);\n"
           "        } else {\n"
           "          bulk_g2s(dst + k * KSB, blk + j0 * 2048, (uint32_t)GB * 2048u, full);\n"
           "          bulk_g2s(dst + k * KSB + GB * 2048, blk + 16384 + j0 * 256, (uint32_t)GB * 256u, full);\n"
           "        }",
           "        if constexpr (PTX) {\n"
           "          const char* packed = wbase + (((size_t)ti.e * NRBG + ti.rbg) * (size_t)NSS + ss) * STAGE;\n"
           "          if (k == 0) bulk_g2s(dst, packed, STAGE, full);\n"
           "        } else if (GB == 8) {\n"
           "          bulk_g2s(dst + k * KSB, blk, (uint32_t)BLK, full);\n"
           "        } else {\n"
           "          bulk_g2s(dst + k * KSB, blk + j0 * 2048, (uint32_t)GB * 2048u, full);\n"
           "          bulk_g2s(dst + k * KSB + GB * 2048, blk + 16384 + j0 * 256, (uint32_t)GB * 256u, full);\n"
           "        }")
_ptx_patch("      fence_proxy_async();   // generic LDS reads above -> the producer's async-proxy refill of this slot\n"
           "      mbar_arrive(mbar + ((uint32_t)DSS + sl) * 8u);   // release semantics: the reads above are performed first\n"
           "      return;",
           "      fence_proxy_async();   // generic LDS reads above -> the producer's async-proxy refill of this slot\n"
           "      if constexpr ((LH & 256) != 0) {\n"
           "        __syncwarp();\n"
           "        if (lane == 0) mbar_arrive(mbar + ((uint32_t)DSS + sl) * 8u);\n"
           "      } else {\n"
           "        mbar_arrive(mbar + ((uint32_t)DSS + sl) * 8u);\n"
           "      }\n"
           "      return;")
_ptx_patch("      for (int k = 0; k < DSS; k++) mbar_init(ring.mbar + 8u * (DSS + k), (uint32_t)(NW * 32));",
           "      for (int k = 0; k < DSS; k++) mbar_init(ring.mbar + 8u * (DSS + k), (uint32_t)((LH & 256) ? NW : NW * 32));")

PTX_K1_VI, PTX_K2_VI = {}, {}
for _gated, _shapes, _map in ((1, _K1_SHAPES, PTX_K1_VI), (0, _K2_SHAPES, PTX_K2_VI)):
    for _nw, _ks, _rb, _nt8, _dss, _minb, _ad in _shapes:
        _b = None
        for _bucket_ in PTX_BUCKETS:
            _choice_ = DEFAULTS[_bucket_][0 if _gated else 2]
            if _choice_[:5] == (_nw, _ks, _rb, _nt8, _dss) and _choice_[5] == _ad and _choice_[6] == _minb:
                _b = _bucket_
                break
        if _b is None:
            continue
        _ov = _vid(_nw, _ks, _rb, _nt8, _dss, _gated, 0, _ad, _minb)
        _d = (_dss & ~63 & ~(3 * 1024)) | (16 + PTX_S)
        if _gated and (_dss // 33554432) % 4 == 2:
            _d -= 2 * 33554432
        _d += 524288 + 2097152 + PTX_BIT
        _v = (_nw, _ks, _rb, _nt8, _d, _gated, _minb, 0, _ad)
        assert _d & PTX_BIT and (_d // 33554432) % 4 == (0 if _gated else (_dss // 33554432) % 4)
        if _v not in VARIANTS:
            VARIANTS.append(_v)
        _map[_ov] = _vid(*_v[:6], _v[7], _v[8], _v[6])


def _ptx_pack(q, s, gb, ks):
    e, nrb = q.shape[0], q.shape[1]
    qb = q.contiguous().view(torch.uint8).view(e, nrb, 16, 2048)
    sb = s.contiguous().view(torch.uint8).view(e, nrb, 16, 256)
    chunks = torch.cat((qb, sb), dim=-1).view(e, nrb // gb, gb, ks, 16 // ks, 2304)
    return chunks.permute(0, 1, 4, 3, 2, 5).contiguous()


def _ptx_k1(state, vi, grid, ids, x, inter, lstart, lcount, xpf=0):
    z = state["zrow"]
    w = state["ptx_w13"][vi]
    _EXT.gemm(vi, grid, ids, w, w, state["w13_gs"], x, inter, z, lstart, lcount, state["w13_nrb"], False,
              xpf, 0, 0, 0, state["w2_q"], state["w2_s"], state["w2_nrb"], 0, 0,
              0, z, z, z, z, 0, state["rdy"], 0, 0, 0, 0)


def _ptx_k2(state, vi, grid, ids, inter, y, lstart, lcount, pdl, dflow, v1):
    z = state["zrow"]
    w = state["ptx_w2"][vi]
    nt8, ad, nrbg = (VARIANTS[v1][3], VARIANTS[v1][8], _k1nrbg(state, v1, dflow)) if dflow else (0, 0, 0)
    _EXT.gemm(vi, grid, ids, w, w, state["w2_gs"], inter, y, z, lstart, lcount, state["w2_nrb"], pdl,
              0, 0, 0, 0, state["w2_q"], state["w2_s"], state["w2_nrb"], 0, 0,
              0, z, z, z, z, dflow, state["rdy"], nt8, ad, nrbg, 0)


def _ptx_run(x, ids, topw, state, b, mode, lstart, lcount):
    ch = _pick(state, x.shape[0])
    v1, c1, v2, c2, pdl = ch[:5]
    df, fl = (_dfl(pdl), _dff(pdl)) if mode == "K" else (0, 0)
    x1, x2, pf1, pf2, pm, ev1, ev2, w2kb, w2when, fz = _knobs(ch)
    bs = x.shape[0]
    inter = torch.empty((bs * 8, HD), dtype=torch.bfloat16, device=x.device)
    y = torch.empty((bs * 8, HD), dtype=torch.float32, device=x.device)
    out = torch.empty((bs, HD), dtype=torch.bfloat16, device=x.device)
    if mode == "A":
        _ptx_k1(state, PTX_K1_VI[v1], _grid(PTX_K1_VI[v1], bs, c1), ids, x, inter, lstart, lcount, x1)
        _ptx_k2(state, PTX_K2_VI[v2], _grid(PTX_K2_VI[v2], bs, c2), ids, inter, y, lstart, lcount, bool(pdl & 1), 0, v1)
    else:
        _gemm1(state, v1, _grid(v1, bs, c1), ids, x, inter, lstart, lcount, False, x1, pf1, pm, ev1, w2kb, w2when,
               dflow=df, dfl=fl)
        _ptx_k2(state, PTX_K2_VI[v2], _grid(PTX_K2_VI[v2], bs, c2), ids, inter, y, lstart, lcount, bool(pdl & 1), df, v1)
    _EXT.combine(ids, topw, y, state["norm_w"], out, lstart, lcount, bool(pdl & 1), state["rdy"], 32 if df else 0)
    return out


_prepare_ptx_prior = prepare
_run_chunk_ptx_prior = _run_chunk


def prepare(weights):
    state = _prepare_ptx_prior(weights)
    state["ptx_k2"], state["ptx_both"] = {}, {}
    state["ptx_mode"] = PTX_MODE
    if state.get("mode") != "fused" or not state.get("sf_fast", False):
        return state
    dev = weights["w13"].device
    try:
        state["ptx_w13"] = {nv: _ptx_pack(state["w13_q"], state["w13_s"],
                                          (VARIANTS[nv][0] // VARIANTS[nv][1]) * VARIANTS[nv][2], VARIANTS[nv][1])
                             for ov, nv in PTX_K1_VI.items()}
        state["ptx_w2"] = {nv: _ptx_pack(state["w2_q"], state["w2_s"],
                                         (VARIANTS[nv][0] // VARIANTS[nv][1]) * VARIANTS[nv][2], VARIANTS[nv][1])
                            for ov, nv in PTX_K2_VI.items()}
        torch.cuda.synchronize()
        _log(f"[ptx] repack complete, variants K1={len(PTX_K1_VI)} K2={len(PTX_K2_VI)} S={PTX_S}")
    except Exception as e:  # noqa: BLE001
        _log(f"[ptx] repack failed: {type(e).__name__}: {str(e)[:200]}")
        return state
    for mode, table in (("K", state["ptx_k2"]), ("A", state["ptx_both"])):
        for b in PTX_BUCKETS:
            try:
                lo = 1 if b == 1 else max(1, int(b / 1.42) + 1)
                hi = {1: 1, 4: 5, 8: 11, 16: 22, 32: PTX_MAX_BS}[b]
                sizes = sorted({lo, min(max(lo, b), hi), hi})
                for bs, dist in ((sizes[0], "normal"), (sizes[len(sizes) // 2], "skewed"), (sizes[-1], "normal")):
                    d = _synth(bs, 7070 + bs, dist, dev)
                    got = _ptx_run(d["hidden_states"], d["topk_ids"], d["topk_weights"], state, b, mode, 0, 32)
                    torch.cuda.synchronize()
                    err = _rel(got, _ref_out(d, weights))
                    if not (err < 1e-2) or not bool(torch.isfinite(got).all()):
                        raise RuntimeError(f"ptx{mode} self-test bs={bs} {dist}: {err:.3e}")
                d = _synth(b, 7171 + b, "normal", dev)
                run = lambda: _ptx_run(d["hidden_states"], d["topk_ids"], d["topk_weights"], state, b, mode, 0, 32)
                ref = run().float()
                s = torch.cuda.Stream()
                s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s):
                    run()
                torch.cuda.current_stream().wait_stream(s)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    o = run()
                g.replay()
                g.replay()
                torch.cuda.synchronize()
                if not (_rel(o, ref) < 1e-3):
                    raise RuntimeError(f"ptx{mode} graph replay differs")
                del g
                dd = _synth(hi, 7272 + b, "normal", dev)
                worst = 0.0
                for bs in range(lo, hi + 1):
                    xx = dd["hidden_states"][:bs]
                    ii = dd["topk_ids"][:bs].contiguous()
                    ww = dd["topk_weights"][:bs].contiguous()
                    got = _ptx_run(xx, ii, ww, state, b, mode, 0, 32)
                    err = _rel(got, _run_chunk_ptx_prior(xx, ii, ww, state, 0, 32))
                    if not (err < 1e-2) or not bool(torch.isfinite(got).all()):
                        raise RuntimeError(f"ptx{mode} sweep bs={bs}: {err:.3e}")
                    worst = max(worst, err)
                if int(state["rdy"].abs().sum()):
                    raise RuntimeError(f"ptx{mode}: DFL counters not reset")
                table[b] = True
                _log(f"[ptx{mode}] bucket {b}: bs {lo}-{hi} sweep ok, worst vs r20 {worst:.1e}")
            except Exception as e:  # noqa: BLE001
                torch.cuda.synchronize()
                state["rdy"].zero_()
                _log(f"[ptx{mode}] bucket {b} keeps r20_fc ({type(e).__name__}: {str(e)[:240]})")
    return state


def _run_chunk(x, ids, topw, state, lstart, lcount):
    bs = x.shape[0]
    b = _bucket(bs)
    mode = state.get("ptx_mode", "K")
    table = state.get("ptx_both" if mode == "A" else "ptx_k2", {})
    if bs <= PTX_MAX_BS and table.get(b, False):
        return _ptx_run(x, ids, topw, state, b, mode, lstart, lcount)
    return _run_chunk_ptx_prior(x, ids, topw, state, lstart, lcount)
