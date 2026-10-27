

# ------------------------------------------------------------------ LAB (prepare only; measurements, no choices)
LAB = True
LAB_BUDGET_S = 170.0
# per-expert local route counts measured on judge-like inputs (reference.generate_input + the real router, locally)
LAB_COUNTS = {
    300: ((150, 62, 58, 25, 17, 10, 4, 3, 2, 2, 1),),
    753: ((470, 206, 198, 84, 57, 36, 11, 8, 7, 6, 5, 5, 3, 2), LAB753B),
    1506: ((940, 412, 396, 168, 114, 72, 22, 16, 14, 12, 10, 10, 6, 4),),
    3012: ((1819, 922, 762, 430, 293, 204, 72, 44, 36, 16, 15, 11, 8, 6, 2, 1),),
}
LAB_Q = ((128, 256, 2, 0), (128, 256, 1, 0))


def _lab_print(*a):
    print("LAB", *a, flush=True)


def _lab_choices(T):
    hq = LAB_Q
    if T <= 1506:
        ch = [("marlin", ("marlin",)), ("hy128", ("hy", 128) + hq)]
        ch += [(f"fu {n}", ("fu", n)) for n in ("b1024", "b1024n4", "b512", "b256", "auto")]
        ch += [(f"hf{t} {n}", ("hf", t) + hq + (n,)) for t, n in ((128, "b1024"), (128, "b256"), (64, "b1024"),
                                                                    (256, "b1024"), (256, "b256"), (256, "b1024n4"))]
        if T <= 300:
            ch = [c for c in ch if c[0] in ("marlin", "fu auto", "fu b256", "fu b1024", "hf128 b1024", "hy128")]
        return ch
    return ([("hy128", ("hy", 128) + hq), ("marlin", ("marlin",))]
            + [(f"hf{t} {n}", ("hf", t) + hq + (n,)) for t, n in ((128, "b1024"), (128, "b256"), (64, "b1024"),
                                                                   (64, "b256"), (256, "b1024"), (128, "b1024n4"),
                                                                   (32, "b256"))]
            + [("fu b1024", ("fu", "b1024"))])


def _lab_moe(state, flush, dev, gen, deadline):
    """MoE alone on judge-like routing counts: Marlin, hybrid with Marlin cold (hy), fused (fu), hybrid with fused cold
    (hf). Graph replays with a cold L2, median of 9; err vs the torch reference."""
    for T in (753, 3012, 1506, 300):
        for li, counts in enumerate(LAB_COUNTS[T]):
            if time.time() > deadline:
                _lab_print("moe budget hit")
                return
            lid, w, cnt = _lab_routing(T, counts, gen, dev)
            x = torch.randn((T, D_EXPERT), generator=gen, device=dev).to(torch.bfloat16)
            ref = _moe_reference(x, w, lid, state)

            def run(choice):
                state["cnt"][:N_LOCAL].copy_(cnt)
                if choice[0] == "marlin":
                    return _moe_marlin(x, w, lid, state)
                return _moe_ours(x, w, lid, state, choice)
            res = [f"T={T}#{li}: routes {int(cnt.sum())} touched {int((cnt > 0).sum())}"]
            for name, ch in _lab_choices(T):
                if ch[0] in ("marlin", "hy") and not _HAVE.get("marlin"):
                    continue
                if time.time() > deadline:
                    res.append("budget hit")
                    break
                try:
                    out = run(ch)
                    torch.cuda.synchronize()
                    err = _rel(out, ref)
                    t = _graph_time(lambda: run(ch), flush, reps=9)
                    res.append(f"{name} {t:.0f}us err {err:.1e}")
                except Exception as e:  # noqa: BLE001
                    res.append(f"{name} ERR {type(e).__name__}: {str(e)[:120]}")
            _lab_print("moe " + " | ".join(res))
            del x, ref, lid, w
            state["cnt"].zero_()
            torch.cuda.empty_cache()


def _lab_layer(state, flush, dev, gen, deadline):
    """Whole layer, synthetic inputs with the e2e router boost (skewed routing), paired order-alternated A/B of MoE
    choices at T=753 (1 x 753) and T=3012 (4 x 753), sliding, ctx 4096. Prints the routing it got."""
    global BOOST_SKEW
    real = state["router_bias"].clone()
    skew0 = BOOST_SKEW
    hq = LAB_Q
    try:
      for skew in (0.2, skew0):
        BOOST_SKEW = skew
        boost, rpt, top = _router_boost(state, dev)
        _lab_print(f"layer boost skew {skew}: routes/token {rpt:.2f} top share {top:.2f}")
        state["router_bias"].copy_(real + boost)
        for B, plans in ((1, [("marlin", ("marlin",)), ("hf128 b1024", ("hf", 128) + hq + ("b1024",)),
                              ("hf256 b1024", ("hf", 256) + hq + ("b1024",)), ("fu b1024", ("fu", "b1024")),
                              ("hy128", ("hy", 128) + hq)]),
                         (4, [("hy128", ("hy", 128) + hq), ("hf128 b1024", ("hf", 128) + hq + ("b1024",)),
                              ("hf128 b256", ("hf", 128) + hq + ("b256",)), ("hf64 b1024", ("hf", 64) + hq + ("b1024",))])):
            if time.time() > deadline:
                _lab_print("layer budget hit")
                return
            data = _synth_case(B, 4096, "sliding", 753, 1, dev, gen)
            base = _plan_for(data, state)
            state["cnt"].zero_()
            _layer(data, state, dict(base, moe=("marlin",)))
            torch.cuda.synchronize()
            c = sorted(state["cnt"][:N_LOCAL].tolist(), reverse=True)
            ts = {n: [] for n, _ in plans}
            outs = {}
            for rnd in range(4):
                order = plans if rnd % 2 == 0 else plans[::-1]
                for n, ch in order:
                    if time.time() > deadline:
                        break
                    try:
                        pl = dict(base, moe=ch)
                        if rnd == 0:
                            outs[n] = _layer(data, state, pl)[1].clone()
                        ts[n].append(_graph_time(lambda: _layer(data, state, pl), flush, reps=7))
                    except Exception as e:  # noqa: BLE001
                        ts[n].append(float("nan"))
                        _lab_print(f"layer B={B} {n} ERR {type(e).__name__}: {str(e)[:150]}")
            ref = outs.get(plans[0][0])
            a12 = state["alpha1"] * state["alpha2"]
            line = [f"layer skew {skew} B={B} T={B * 753} counts {c[:14]} sum {sum(c)}"]
            for n, _ in plans:
                v = sorted(t for t in ts[n] if t == t)
                med = v[len(v) // 2] if v else float("nan")
                e = (_rel(outs[n] - a12 * data["stream"], ref - a12 * data["stream"])
                     if (n in outs and ref is not None) else float("nan"))
                line.append(f"{n} {med:.0f}us [{' '.join(f'{t:.0f}' for t in ts[n])}] d{e:.1e}")
            _lab_print(" | ".join(line))
            del data, outs, ref
            state["cnt"].zero_()
            torch.cuda.empty_cache()
    finally:
        BOOST_SKEW = skew0
        state["router_bias"].copy_(real)


def _lab(state):
    t0 = time.time()
    dev = state["qkv_gate"].device
    gen = torch.Generator(device=dev).manual_seed(4244)
    flush = torch.empty(512 << 18, dtype=torch.float32, device=dev)
    deadline = t0 + LAB_BUDGET_S
    if not _HAVE.get("quack"):
        _lab_print(f"no quack: {_Q.get('import_error')}")
    if not state.get("fx_ok"):
        _lab_print("fx kernels unavailable")
    for name, fn in (("moe", lambda: _lab_moe(state, flush, dev, gen, t0 + LAB_BUDGET_S * 0.62)),
                     ("layer", lambda: _lab_layer(state, flush, dev, gen, deadline))):
        try:
            fn()
        except Exception as e:  # noqa: BLE001
            _lab_print(f"{name} FAILED {type(e).__name__}: {str(e)[:300]}")
        state["cnt"].zero_()
    del flush
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    _lab_print(f"total {time.time() - t0:.1f}s")
