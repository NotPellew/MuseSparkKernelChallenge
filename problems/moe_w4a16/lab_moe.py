

# ------------------------------------------------------------------------------------- H200 lab (check files only)
# Appended by make_r2.py --lab; never part of a submit candidate. Synthetic inputs only, after the tuning table.
LAB_BUDGET_S = 90.0


def _lab_ids(n, nexp, dev):
    """n tokens, slots 0..nexp-1 -> local experts 0..nexp-1, the other slots -> distinct non-local experts."""
    ids = torch.empty((n, 8), dtype=torch.int32, device=dev)
    for s in range(8):
        if s < nexp:
            ids[:, s] = s
        else:
            ids[:, s] = 40 + s * 20 + (torch.arange(n, device=dev, dtype=torch.int32) % 20)
    return ids.contiguous()


def _lab_warmcold(state, t_end):
    """Decides memory- vs issue-bound: K1/K2 on 1-2 experts (weights fit L2), cold L2 vs warm L2 replays."""
    dev = state["w13_q"].device
    flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=dev)
    noflush = torch.zeros(1, device=dev)
    out = []
    for nexp in (1, 2):
        for n in (1, 8, 32, 128):
            if time.time() > t_end:
                out.append("LAB warmcold budget hit")
                return out
            ids = _lab_ids(n, nexp, dev)
            x = torch.randn((n, HD), device=dev).to(torch.bfloat16)
            inter = torch.empty((n * 8, HD), dtype=torch.bfloat16, device=dev)
            y = torch.empty((n * 8, HD), dtype=torch.float32, device=dev)
            b = min(BUCKETS, key=lambda c: (abs(math.log(c) - math.log(n)), c))
            ch = state["table"][b]
            v1, c1, v2, c2 = ch[:4]
            k1 = lambda: _gemm1(state, v1, _grid(v1, n, c1), ids, x, inter, 0, 32, False, 0, 0, 0, 0, 0, 0)
            k2 = lambda: _gemm2(state, v2, _grid(v2, n, c2), ids, inter, y, 0, 32, False, 0, 0, 0, 0)
            k1()
            torch.cuda.synchronize()
            r = []
            for fn, mb in ((k1, nexp * EXP_BYTES["w13"] / 1e6), (k2, nexp * EXP_BYTES["w2"] / 1e6)):
                tc = _graph_time(fn, flush, reps=9)
                tw = _graph_time(fn, noflush, reps=9)
                r.append(f"{tc:.1f}/{tw:.1f}")
            out.append(f"LAB warmcold e{nexp} n{n} cfg{b} K1 cold/warm={r[0]} ({nexp * EXP_BYTES['w13'] / 1e6:.0f}MB) "
                       f"K2={r[1]} ({nexp * EXP_BYTES['w2'] / 1e6:.0f}MB)")
            del x, inter, y, ids
    del flush
    return out


def _lab_smscale(state, t_end):
    """Per-SM vs shared bound: K1/K2 (bucket config) on real-like routings with the grid cut to 132/99/66/33 SMs."""
    dev = state["w13_q"].device
    flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=dev)
    out = []
    nsm = _num_sms()
    for bs in (8, 32, 256):
        if time.time() > t_end:
            out.append("LAB smscale budget hit")
            break
        d = _synth(bs, 4321 + bs, "normal", dev)
        ids, x = d["topk_ids"], d["hidden_states"]
        nexp = int(ids[(ids >= 0) & (ids < 32)].unique().numel())
        inter = torch.empty((bs * 8, HD), dtype=torch.bfloat16, device=dev)
        y = torch.empty((bs * 8, HD), dtype=torch.float32, device=dev)
        ch = state["table"][bs]
        v1, c1, v2, c2 = ch[:4]
        c1, c2 = max(1, min(c1, _OCC[v1])), max(1, min(c2, _OCC[v2]))
        _gemm1(state, v1, nsm * c1, ids, x, inter, 0, 32, False, 0, 0, 0, 0, 0, 0)
        torch.cuda.synchronize()
        r1, r2 = [], []
        for ns in (nsm, 99, 66, 33):
            t1 = _graph_time(lambda: _gemm1(state, v1, ns * c1, ids, x, inter, 0, 32, False, 0, 0, 0, 0, 0, 0), flush, reps=7)
            t2 = _graph_time(lambda: _gemm2(state, v2, ns * c2, ids, inter, y, 0, 32, False, 0, 0, 0, 0), flush, reps=7)
            r1.append(f"{ns}:{t1:.1f}")
            r2.append(f"{ns}:{t2:.1f}")
        out.append(f"LAB smscale bs{bs} e{nexp} K1({nexp * EXP_BYTES['w13'] / 1e6:.0f}MB) " + " ".join(r1)
                   + f" | K2 " + " ".join(r2))
        del inter, y, d
    del flush
    return out


def _lab_xloc(state, t_end):
    """x locality: 8 experts x 8 tokens each, same 8 tokens for every expert vs a distinct 8-token group per expert."""
    dev = state["w13_q"].device
    flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=dev)
    out = []
    ch = state["table"][8]
    v1, c1, v2, c2 = ch[:4]
    res = []
    for name in ("same", "distinct"):
        if name == "same":
            n = 8
            ids = torch.arange(8, device=dev, dtype=torch.int32).repeat(n, 1)
        else:
            n = 64
            ids = torch.empty((n, 8), dtype=torch.int32, device=dev)
            for s in range(8):
                ids[:, s] = 40 + s * 20 + (torch.arange(n, device=dev, dtype=torch.int32) % 20)
            ids[:, 0] = torch.arange(n, device=dev, dtype=torch.int32) // 8
        ids = ids.contiguous()
        x = torch.randn((n, HD), device=dev).to(torch.bfloat16)
        inter = torch.empty((n * 8, HD), dtype=torch.bfloat16, device=dev)
        y = torch.empty((n * 8, HD), dtype=torch.float32, device=dev)
        _gemm1(state, v1, _grid(v1, n, c1), ids, x, inter, 0, 32, False, 0, 0, 0, 0, 0, 0)
        torch.cuda.synchronize()
        t1 = _graph_time(lambda: _gemm1(state, v1, _grid(v1, n, c1), ids, x, inter, 0, 32, False, 0, 0, 0, 0, 0, 0), flush, reps=9)
        t2 = _graph_time(lambda: _gemm2(state, v2, _grid(v2, n, c2), ids, inter, y, 0, 32, False, 0, 0, 0, 0), flush, reps=9)
        res.append(f"{name}: K1 {t1:.1f} K2 {t2:.1f}")
        del x, inter, y, ids
    out.append("LAB xloc 8exp x 8tok (151/76MB) " + " | ".join(res))
    del flush
    return out


def _lab_icache(state, t_end):
    """Cold instruction fetch of our kernels: [warm-up run, real run] in one graph, the warm-up being the SAME kernel
    (code then hot in L2/icache) or a DIFFERENT variant (fallback3), each on 1 token -> an expert the real run doesn't
    use. icache = (both_other - warm_other) - (both_same - warm_same) in us (positive: cold code costs that much)."""
    dev = state["w13_q"].device
    flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=dev)
    out = []
    fb = state["fallback3"]
    for bs in (1, 32, 256):
        if time.time() > t_end:
            out.append("LAB icache budget hit")
            break
        d = _synth(bs, 777 + bs, "normal", dev)
        ids, x = d["topk_ids"], d["hidden_states"]
        used = set(int(e) for e in ids.flatten().tolist() if e < 32)
        free = [e for e in range(32) if e not in used]
        if not free:
            out.append(f"LAB icache bs{bs} no free expert")
            continue
        wid = torch.full((1, 8), 200, dtype=torch.int32, device=dev)
        wid[0, 0] = free[0]
        wid[0, 1:] = torch.arange(201, 208, device=dev, dtype=torch.int32)
        xw = torch.randn((1, HD), device=dev).to(torch.bfloat16)
        inter = torch.empty((bs * 8, HD), dtype=torch.bfloat16, device=dev)
        y = torch.empty((bs * 8, HD), dtype=torch.float32, device=dev)
        iw = torch.empty((8, HD), dtype=torch.bfloat16, device=dev)
        yw = torch.empty((8, HD), dtype=torch.float32, device=dev)
        ch = state["table"][bs]
        res = []
        for kname in ("K1", "K2"):
            v = ch[0] if kname == "K1" else ch[2]
            c = ch[1] if kname == "K1" else ch[3]
            vo = fb[0] if kname == "K1" else fb[2]
            if vo == v:
                vo = fb[2] if kname == "K1" else fb[0]   # any other kernel
            def real():
                if kname == "K1":
                    _gemm1(state, v, _grid(v, bs, c), ids, x, inter, 0, 32, False, 0, 0, 0, 0, 0, 0)
                else:
                    _gemm2(state, v, _grid(v, bs, c), ids, inter, y, 0, 32, False, 0, 0, 0, 0)
            def warm(vv):
                if VARIANTS[vv][5]:
                    _gemm1(state, vv, _grid(vv, 1, 2), wid, xw, iw, 0, 32, False, 0, 0, 0, 0, 0, 0)
                else:
                    _gemm2(state, vv, _grid(vv, 1, 2), wid, iw, yw, 0, 32, False, 0, 0, 0, 0)
            _gemm1(state, fb[0], _grid(fb[0], bs, 2), ids, x, inter, 0, 32, False, 0, 0, 0, 0, 0, 0)
            _gemm1(state, fb[0], _grid(fb[0], 1, 2), wid, xw, iw, 0, 32, False, 0, 0, 0, 0, 0, 0)
            torch.cuda.synchronize()
            t_real = _graph_time(real, flush, reps=9)
            ws = _graph_time(lambda: warm(v), flush, reps=9)
            bs_ = _graph_time(lambda: (warm(v), real()), flush, reps=9)
            wo = _graph_time(lambda: warm(vo), flush, reps=9)
            bo = _graph_time(lambda: (warm(vo), real()), flush, reps=9)
            res.append(f"{kname} real={t_real:.1f} same={bs_:.1f}-{ws:.1f} other={bo:.1f}-{wo:.1f} icache={(bo - wo) - (bs_ - ws):.1f}")
        out.append(f"LAB icache bs{bs} " + " | ".join(res))
        del inter, y, iw, yw, d
    del flush
    return out


def _lab_nearby(state, t_end):
    """Nearby batch sizes: our full path with the lower and the upper neighbouring bucket's config, and SGLang's Marlin
    path (EP-aware block_m, i.e. faster than the judge's baseline) as a reference. Graph us incl. ~5 us fixed."""
    dev = state["w13_q"].device
    flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=dev)
    out = []
    sgl = None
    try:
        sgl = _sgl_prepare(state["weights"])
    except Exception as e:  # noqa: BLE001
        out.append(f"LAB nearby sgl unavailable: {type(e).__name__}: {str(e)[:100]}")
    torch.cuda.synchronize()
    for bs in (2, 4, 12, 24, 48, 64, 96, 192, 384, 512, 1024):
        if time.time() > t_end:
            out.append("LAB nearby budget hit")
            break
        lo = max([b for b in BUCKETS if b <= bs], default=BUCKETS[0])
        hi = min([b for b in BUCKETS if b >= bs], default=BUCKETS[-1])
        res = []
        tsum = {}
        for seed in (1, 2):
            d = _synth(bs, 9100 + 7 * bs + seed, "normal", dev)
            for name, b in (("lo", lo), ("hi", hi)):
                ch = state["table"][b]
                t = _graph_time(lambda: _fused(d["hidden_states"], d["topk_ids"], d["topk_weights"], state, ch, 0, 32),
                                flush, reps=7)
                tsum[name] = tsum.get(name, 0.0) + t / 2
            if sgl is not None:
                dd = dict(d)
                t = _graph_time(lambda: _sgl_kernel(dd, sgl), flush, reps=7)
                tsum["sgl"] = tsum.get("sgl", 0.0) + t / 2
        res.append(f"cfg{lo}={tsum['lo']:.1f}")
        if hi != lo:
            res.append(f"cfg{hi}={tsum['hi']:.1f}")
        if "sgl" in tsum:
            res.append(f"sglMarlinEP={tsum['sgl']:.1f}")
        out.append(f"LAB nearby bs{bs} " + " ".join(res))
    del flush, sgl
    return out


LAB_EXPS = ("warmcold",)


def _lab_run(state, weights):
    t0 = time.time()
    lines = []
    fns = {"warmcold": _lab_warmcold, "smscale": _lab_smscale, "xloc": _lab_xloc, "icache": _lab_icache, "nearby": _lab_nearby}
    for name, fn in ((n, fns[n]) for n in LAB_EXPS):
        try:
            lines += fn(state, t0 + LAB_BUDGET_S)
        except Exception as e:  # noqa: BLE001
            lines.append(f"LAB {name} failed: {type(e).__name__}: {str(e)[:160]}")
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    print("\n".join(lines), flush=True)
    print(f"LAB total {time.time() - t0:.1f}s", flush=True)


_prepare_main = prepare


def prepare(weights):  # noqa: F811
    st = _prepare_main(weights)
    if st.get("mode") == "fused":
        try:
            _lab_run(st, weights)
        except Exception as e:  # noqa: BLE001
            print(f"LAB failed: {type(e).__name__}: {str(e)[:200]}", flush=True)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    return st
