

# ------------------------------------------------------------------ LAB 8b: small kernels in situ (num_warps variants)
LAB8B_KERNELS = {  # module-level kernel name -> (output arg indices, num_warps variants; first = shipped)
    "_rownorm_kernel": ((2,), (8, 4, 2, 16)),
    "_wsum_hf_kernel": ((8,), (8, 4, 16)),
    "_qkpost_kernel": ((4,), (4, 2, 8)),
    "_onorm_kernel": ((2,), (4, 2, 8)),
    "_routing_kernel": ((4,), (4, 2, 8)),
}
LAB8B_CASES = ((1, 16384, 0, 16384), (4, 753, 4096, 3012))  # (batch, q_len, ctx, bucket)


class _LabRec:
    """Stands in for a @triton.jit kernel at module level: launches it unchanged and keeps the last launch."""

    def __init__(self, k):
        self.k = k
        self.last = None

    def __getitem__(self, grid):
        def call(*a, **kw):
            self.last = (grid, a, dict(kw))
            return self.k[grid](*a, **kw)
        return call


def _lab_small(state, flush, dev, gen, deadline):
    g = globals()
    for B, L, ctx, tb in LAB8B_CASES:
        if time.time() > deadline:
            _lab_print("small budget hit")
            return
        data = _synth_case(B, ctx, "sliding", L, 1, dev, gen)
        plan = _plan_for(data, state)
        recs = {}
        try:
            for name in LAB8B_KERNELS:
                recs[name] = _LabRec(g[name])
                g[name] = recs[name]
            _layer(data, state, plan)
            torch.cuda.synchronize()
        finally:
            for name, r in recs.items():
                g[name] = r.k
        line = [f"T={B * L}"]
        for name, (outs, nws) in LAB8B_KERNELS.items():
            r = recs[name]
            if r.last is None:
                line.append(f"{name} not launched")
                continue
            grid, a, kw = r.last
            refs = [a[i].clone() for i in outs]
            res = []
            for nw in nws:
                if time.time() > deadline:
                    break
                try:
                    kw2 = dict(kw, num_warps=nw)

                    def run():
                        r.k[grid](*a, **kw2)
                    run()
                    torch.cuda.synchronize()
                    d = max(_rel(a[i], ref) for i, ref in zip(outs, refs))
                    t = _graph_time(run, flush, reps=9)
                    res.append(f"w{nw} {t:.1f} d{d:.0e}")
                except Exception as e:  # noqa: BLE001
                    res.append(f"w{nw} ERR {type(e).__name__}: {str(e)[:60]}")
            line.append(f"{name.strip('_')} " + " ".join(res))
        _lab_print("small " + " | ".join(line))
        del data, recs
        state["cnt"].zero_()
        torch.cuda.empty_cache()


LAB8B_PG = ((128, 256, 2, 0), (64, 256, 1, 1))  # G1 configs tried with / without the pre-gather


def _lab_pg(state, flush, dev, gen, deadline):
    """GEMM1 with quack's gather (A_idx) vs one gather kernel + GEMM1 on the pre-gathered rows (TMA A), hot routes of
    judge-like lists; rel diff of postact vs the shipped gather config. -> {(T, cfg, pre): [us per list]}"""
    res_all = {}
    for T in (753, 3012):
        for li, counts in enumerate(LAB8_COUNTS[T]):
            if time.time() > deadline:
                _lab_print("pg budget hit")
                return res_all
            hs = _lab_hot_setup(T, counts, gen, dev, state)
            n_routes = T * TOPK
            nh = hs["nh"]
            post0 = torch.empty((n_routes, D_EXPERT), dtype=torch.bfloat16, device=dev)
            post = torch.empty_like(post0)
            xs = torch.empty((n_routes, D_EXPERT), dtype=torch.bfloat16, device=dev)

            def g1(c, out, pre):
                if pre:
                    _qgather_kernel[(triton.cdiv(n_routes, 4),)](hs["x"], hs["idx"], hs["cu"], xs, E=N_LOCAL,
                                                                K=D_EXPERT, BR=4, num_warps=4)
                    _q_g1_epi(xs, state["q_b13"], None, out={"postact": out}, store_d=False, tuned=False,
                              config=_qcfg(c), cu_seqlens_m=hs["cu"], concat_layout=("B",), v=hs["vrow"])
                else:
                    _q_g1_epi(hs["x"], state["q_b13"], None, out={"postact": out}, store_d=False, tuned=False,
                              config=_qcfg(c), cu_seqlens_m=hs["cu"], A_idx=hs["idx"], concat_layout=("B",),
                              v=hs["vrow"])
            g1(LAB8B_PG[0], post0, False)
            torch.cuda.synchronize()
            line = [f"T={T}#{li} nh {nh}"]
            for c in LAB8B_PG:
                for pre in (False, True):
                    if time.time() > deadline:
                        break
                    try:
                        g1(c, post, pre)
                        torch.cuda.synchronize()
                        e = _rel(post[:nh], post0[:nh])
                        t = _graph_time(lambda: g1(c, post, pre), flush, reps=9)
                        res_all.setdefault((T, c, pre), []).append(t if e < 1e-2 else float("inf"))
                        line.append(f"{c}{' pg' if pre else ''} {t:.1f} d{e:.0e}")
                    except Exception as ex:  # noqa: BLE001
                        line.append(f"{c}{' pg' if pre else ''} ERR {type(ex).__name__}: {str(ex)[:80]}")
            if True:
                try:
                    tg = _graph_time(lambda: _qgather_kernel[(triton.cdiv(n_routes, 4),)](
                        hs["x"], hs["idx"], hs["cu"], xs, E=N_LOCAL, K=D_EXPERT, BR=4, num_warps=4), flush, reps=9)
                    line.append(f"gather alone {tg:.1f}")
                except Exception as ex:  # noqa: BLE001
                    line.append(f"gather ERR {type(ex).__name__}")
            _lab_print("pg " + " | ".join(line))
            del hs, post0, post, xs
            state["cnt"].zero_()
            torch.cuda.empty_cache()
    return res_all
