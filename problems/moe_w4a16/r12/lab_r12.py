# ------------------------------------------------------------------------------------- H200 lab r10 (check files only)
# Appended to a lab check file; never part of a submit candidate. Synthetic router-like inputs only.
LAB_BUDGET_S = 150.0


def _lab_vid(k, gated):
    nw, ks, rb, nt8, dss, ad, minb = k
    return _vid(nw, ks, rb, nt8, dss, gated, 0, ad, minb)


def _lab_xld(state, t_end):
    """K2 inter-load flavor A/B (nc = r8, cg, plain ca) on the table's K2 shape: K2 alone and the full path."""
    dev = state["w13_q"].device
    flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=dev)
    out = []
    for bs in BUCKETS:
        if time.time() > t_end:
            out.append("LAB xld budget hit")
            break
        ch = state["table"][bs]
        base = VARIANTS[ch[2]]
        k2b = (base[0], base[1], base[2], base[3], base[4] % 256, base[8], base[6])
        datas = [_synth(bs, 4100 + 13 * s + bs, "normal", dev) for s in range(3)]
        bufs = []
        for d in datas:
            inter = torch.empty((bs * 8, HD), dtype=torch.bfloat16, device=dev)
            y = torch.empty((bs * 8, HD), dtype=torch.float32, device=dev)
            _gemm1(state, ch[0], _grid(ch[0], bs, ch[1]), d["topk_ids"], d["hidden_states"], inter, 0, 32, False,
                   0, 0, 0, 0, 0, 0)
            bufs.append((inter, y))
        torch.cuda.synchronize()
        res = []
        for f, name in ((0, "nc"), (1, "cg"), (2, "ca")):
            try:
                v2 = _lab_vid(k2b[:4] + (k2b[4] + 256 * f,) + k2b[5:], 0)
            except KeyError:
                continue
            tk = sum(_graph_time(lambda: _gemm2(state, v2, _grid(v2, bs, ch[3]), d["topk_ids"], b[0], b[1], 0, 32,
                                                False, 0, 0, 0, 0), flush, reps=11) for d, b in zip(datas, bufs)) / 3
            chf = (ch[0], ch[1], v2) + tuple(ch[3:])
            tf = sum(_graph_time(lambda: _fused(d["hidden_states"], d["topk_ids"], d["topk_weights"], state, chf, 0, 32),
                                 flush, reps=11) for d in datas) / 3
            res.append(f"{name}:K2={tk:.1f},FULL={tf:.1f}")
        out.append(f"LAB xld bs{bs} {_fmt_v(ch[2])} | " + " ".join(res))
    del flush
    return out


_TIM_EXT = None


def _lab_tim_ext(vlist):
    global _TIM_EXT
    if _TIM_EXT is not None:
        return _TIM_EXT
    from torch.utils.cpp_extension import load_inline
    major, minor = torch.cuda.get_device_capability()
    arch = f"{major}{minor}"
    feats = dict(FEATURES)
    feats["TIM"] = 1
    src = build_source(vlist, (), feats)
    h = hashlib.sha1((src + arch).encode()).hexdigest()[:12]
    import tempfile
    bdir = os.path.join(tempfile.gettempdir(), f"moe_w4a16_tim_{h}")
    os.makedirs(bdir, exist_ok=True)
    t0 = time.time()
    _TIM_EXT = load_inline(name=f"moe_w4a16_tim_{h}", build_directory=bdir, cpp_sources="",
                           cuda_sources=src + "\nPYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {\n" + PYBIND + "\n}\n",
                           extra_cuda_cflags=["-O3", "-std=c++20", f"-gencode=arch=compute_{arch},code=sm_{arch}",
                                              "--expt-relaxed-constexpr"], extra_cflags=["-O3"], verbose=False)
    for i in range(len(vlist)):
        sm = _TIM_EXT.variant_smem(i, BS_CHUNK)
        if sm > 48 * 1024:
            _TIM_EXT.set_max_smem(i, min(sm, _SMEM_MAX))
    print(f"LAB tim build {time.time() - t0:.1f}s", flush=True)
    return _TIM_EXT


def _lab_tail(state, t_end):
    """Per-CTA start/end (globaltimer) of K1 and K2 alone (table config, cold L2): kernel span, CTA end percentiles,
    busy fraction (sum of CTA durations / (grid x span)) and mean end time by tasks per CTA -> size of the task tail."""
    dev = state["w13_q"].device
    tables = [("dflt", state["table"])]
    if state.get("tuned") and state["tuned"] != state["table"]:
        tables.append(("tuned", state["tuned"]))
    used = []
    for _tn, tab in tables:
        for bs in [b for b in BUCKETS if b <= 256]:
            ch = tab[bs]
            for vi in (ch[0], ch[2]):
                if VARIANTS[vi] not in used:
                    used.append(VARIANTS[vi])
    ext = _lab_tim_ext(used)
    flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=dev)
    out = []
    z = state["zrow"]
    done = set()
    for bs, tn, tab in [(b, tn, tab) for b in BUCKETS if b <= 256 for tn, tab in tables]:
        if time.time() > t_end:
            out.append("LAB tail budget hit")
            break
        ch = tab[bs]
        for kname, vi, cps in (("K1", ch[0], ch[1]), ("K2", ch[2], ch[3])):
            if (bs, kname, vi, cps) in done:
                continue
            done.add((bs, kname, vi, cps))
            ti = used.index(VARIANTS[vi])
            G = _grid(vi, bs, cps)
            stats = []
            for s in range(3):
                d = _synth(bs, 5200 + 17 * s + bs, "normal", dev)
                inter = torch.empty((bs * 8, HD), dtype=torch.bfloat16, device=dev)
                y = torch.empty((bs * 8, HD), dtype=torch.float32, device=dev)
                _gemm1(state, ch[0], _grid(ch[0], bs, ch[1]), d["topk_ids"], d["hidden_states"], inter, 0, 32, False,
                       0, 0, 0, 0, 0, 0)
                tim = torch.zeros((G * 4,), dtype=torch.int64, device=dev)
                for rep in range(3):
                    flush.add_(1.0)
                    ext.set_tim(tim.data_ptr())
                    if kname == "K1":
                        ext.gemm(ti, G, d["topk_ids"], state["w13_q"], state["w13_s"], state["w13_gs"], d["hidden_states"],
                                 inter, z, 0, 32, state["w13_nrb"], False, 0, 0, 0, 0, state["w2_q"], state["w2_s"],
                                 state["w2_nrb"], 0, 0, 0, z, z, z, z, z)
                    else:
                        ext.gemm(ti, G, d["topk_ids"], state["w2_q"], state["w2_s"], state["w2_gs"], inter, y, z, 0, 32,
                                 state["w2_nrb"], False, 0, 0, 0, 0, state["w2_q"], state["w2_s"], state["w2_nrb"], 0, 0,
                                 0, z, z, z, z, z)
                    ext.set_tim(0)
                    torch.cuda.synchronize()
                t = tim.view(G, 4).cpu().double()
                st, en, nt = t[:, 0], t[:, 1], t[:, 2]
                t0 = st.min()
                span = (en.max() - t0) / 1e3
                endr = ((en - t0) / 1e3).sort().values
                q = lambda f: float(endr[min(G - 1, int(f * G))])
                busy = float(((en - st) / 1e3).sum() / (G * span))
                by = {}
                for k in sorted(set(nt.long().tolist())):
                    m = nt == k
                    by[k] = (int(m.sum()), float(((en[m] - t0) / 1e3).mean()))
                stats.append((float(span), float((st.max() - t0) / 1e3), q(0.1), q(0.5), q(0.9), busy, by))
            line = f"LAB tail {tn} bs{bs} {kname} {_fmt_v(vi)}c{cps} G={G} | " + " | ".join(
                f"span={a:.1f} st+{b:.1f} end10/50/90={c:.1f}/{dd:.1f}/{e:.1f} busy={f:.2f} "
                + ",".join(f"nt{k}:{n}@{m:.1f}" for k, (n, m) in g.items()) for a, b, c, dd, e, f, g in stats)
            out.append(line)
    del flush
    return out


def _lab_run_chunked(state, d, choice):
    x, ids, tw = d["hidden_states"], d["topk_ids"], d["topk_weights"]
    bs = x.shape[0]
    if bs <= BS_CHUNK:
        return _fused(x, ids, tw, state, choice, 0, 32)
    outs = []
    for i in range(0, bs, BS_CHUNK):
        j = min(bs, i + BS_CHUNK)
        outs.append(_fused(x[i:j], ids[i:j], tw[i:j], state, choice, 0, 32))
    return torch.cat(outs, 0)


def _lab_nearby(state, t_end):
    """Nearby bs: small ones with the lower/upper bucket's table choice; bs >= 384 with the board's bucket-256 choice
    (cpaX1) and alternatives; occupancy of the cp.async shape. Graph us incl. ~5 us fixed, 2 seeds."""
    dev = state["w13_q"].device
    flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=dev)
    out = []
    big = []
    for name, k1, c1, k2, c2 in LAB_BIG:
        try:
            big.append((name, (_lab_vid(k1, 1), c1, _lab_vid(k2, 0), c2, 1)))
        except KeyError:
            out.append(f"LAB nearby: {name} not compiled")
    for bs in (2, 4, 12, 24, 48, 64, 96, 192, 384, 512, 768, 896, 1024, 1536, 2048):
        if time.time() > t_end:
            out.append("LAB nearby budget hit")
            break
        datas = [_synth(bs, 9100 + 7 * bs + s, "normal", dev) for s in (1, 2)]
        res = []
        if bs < 384:
            lo = max([b for b in BUCKETS if b <= bs], default=BUCKETS[0])
            hi = min([b for b in BUCKETS if b >= bs], default=BUCKETS[-1])
            cands = [(f"cfg{lo}", state["table"][lo])] + ([(f"cfg{hi}", state["table"][hi])] if hi != lo else [])
        else:
            cands = big
        for name, ch in cands:
            t = sum(_graph_time(lambda: _lab_run_chunked(state, d, ch), flush, reps=7) for d in datas) / 2
            res.append(f"{name}={t:.1f}")
        if bs >= 384:
            cb = min(bs, BS_CHUNK)
            res.append("occ " + ",".join(f"{n}:{_occ(c[0], cb)}/{_occ(c[2], cb)}" for n, c in big))
        out.append(f"LAB nearby bs{bs} " + " ".join(res))
    del flush
    return out


LAB_EXPS = ("xld", "tail", "nearby")


def _lab_run(state, weights):
    t0 = time.time()
    lines = []
    fns = {"xld": _lab_xld, "tail": _lab_tail, "nearby": _lab_nearby}
    for name in LAB_EXPS:
        try:
            lines += fns[name](state, t0 + LAB_BUDGET_S)
        except Exception as e:  # noqa: BLE001
            lines.append(f"LAB {name} failed: {type(e).__name__}: {str(e)[:300]}")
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
