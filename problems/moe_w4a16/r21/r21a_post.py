# ---- r21a lab (check only): cand_r21a_lab.py = cand_r20_fc.py + r21/fsk_post.py + this post. Timed = r20_fc's path
# (FSK_TABLE = {}). In prepare: paired graph-replay A/B (cold L2: 512 MB add_ before every replay, 5 routings x
# LAB_ROUNDS x 2 orders) of B = kernel_fn's path (r19_fc board at bs <= 90) vs fsk FULL (main + sum + fin), plus
# main-kernel-alone times (Fm / F3m) and the loads-only probe (Pm) with their rate on the touched experts' bytes.
import statistics

FSK_LAB = {"F": (4, 4, 64, 4, 0), "F3": (3, 4, 64, 4, 0), "P": (4, 4, 64, 4, 1)}
FSK_VARIANTS = sorted(set(FSK_LAB.values()))
FSK_ALWAYS_BUILD = True
FSK_TABLE = {}
LAB_SIZES = (16, 8, 1, 32, "16s", 12, 24, 4, "32s", 48, 33)   # priority order; "Ns" = skewed routing
LAB_FULL = ("F", "F3")
LAB_MAIN = ("F", "F3", "P")
LAB_SEEDS = (11, 22, 33, 44, 55)
LAB_ROUNDS = 3
LAB_DEADLINE_S = 270.0
_T_PREP0 = [0.0]
EXPERT_BYTES = 3 * 4096 * 4096 * 9 // 16   # codes + E4M3 scales of one expert (W13 + W2)


def _lab_graph_time(fn, flush, reps=11):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn()
        fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(reps)]
    for a, b in ev:
        flush.add_(1.0)
        a.record()
        g.replay()
        b.record()
    torch.cuda.synchronize()
    ts = sorted(a.elapsed_time(b) * 1e3 for a, b in ev)
    del g
    return ts[len(ts) // 2]


def _lab21(state, weights):
    t0 = time.time()
    dev = weights["w13"].device
    flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=dev)
    tiny = torch.zeros(1, device=dev)
    empty = _lab_graph_time(lambda: tiny.add_(1), flush)
    print(f"[cal] empty={empty:.2f} sms={_num_sms()} fsk={_FSK.get('keys')}", flush=True)
    for sz in LAB_SIZES:
        if time.time() - _T_PREP0[0] > LAB_DEADLINE_S:
            print(f"[lab] deadline before bs{sz}", flush=True)
            break
        bs, dist = (int(sz[:-1]), "skewed") if isinstance(sz, str) else (sz, "normal")
        tag = f"bs{bs}{'s' if dist == 'skewed' else ''}"
        datas = [_synth(bs, s * 1000 + bs, dist, dev) for s in LAB_SEEDS]
        for d in datas:
            d["topk_ids"] = d["topk_ids"].to(torch.int32).contiguous()
            d["topk_weights"] = d["topk_weights"].float().contiguous()
        st_, ne = [], []
        for d in datas:
            ids = d["topk_ids"]
            loc = ids[(ids >= 0) & (ids < 32)]
            cnt = torch.bincount(loc.long(), minlength=32)
            ne.append(int((cnt > 0).sum()))
            st_.append(f"{ne[-1]}e/{int(cnt.sum())}p/max{int(cnt.max())}")
        ents = [("B", None)] + [(n, FSK_LAB[n]) for n in LAB_FULL if _fsk_ok_shape(state, FSK_LAB[n], bs)]
        mains = [(n, FSK_LAB[n]) for n in LAB_MAIN if _fsk_ok_shape(state, FSK_LAB[n], bs)]

        def run(ent, d, parts=7):
            if ent is None:
                return kernel_fn(d, state)
            return _fsk_run(d["hidden_states"], d["topk_ids"], d["topk_weights"], state, ent, 0, 32, parts=parts)

        md, rerr = {}, {}
        ref = _ref_out(datas[0], weights)
        for i, d in enumerate(datas):
            base = run(None, d).float()
            for n, ent in ents:
                got = run(ent, d).float()
                md[n] = max(md.get(n, 0.0), _rel(got, base)) if bool(torch.isfinite(got).all()) else float("inf")
                if i == 0:
                    rerr[n] = _rel(got, ref)
        torch.cuda.synchronize()
        bad = {n for n, _ in ents if not (md[n] < 2e-3 and rerr[n] < 1e-2)}
        print(f"{tag} {' '.join(st_)} | eq " + " ".join(f"{n}{md[n]:.1e}" for n, _ in ents)
              + " ref " + " ".join(f"{n}{rerr[n]:.1e}" for n, _ in ents) + f" bad={sorted(bad)}", flush=True)
        ents = [(n, e) for n, e in ents if n not in bad]
        mains = [(n, e) for n, e in mains if n not in bad]
        full = {}
        for rnd in range(2 * LAB_ROUNDS):
            for n, ent in (ents if rnd % 2 == 0 else ents[::-1]):
                for d in datas:
                    full.setdefault(n, []).append(_lab_graph_time(lambda: run(ent, d), flush))
        base = full["B"]
        print(f"{tag} FULL B={statistics.mean(base):.1f}/{statistics.median(base):.1f} " + " ".join(
            f"{n}{statistics.mean(x - y for x, y in zip(full[n], base)):+.1f}/"
            f"{statistics.median(x - y for x, y in zip(full[n], base)):+.1f}"
            f"({100 * (statistics.mean(full[n]) / statistics.mean(base) - 1):+.1f}%)" for n, _ in ents[1:]), flush=True)
        mt = {}
        for rnd in range(2):
            for n, ent in (mains if rnd == 0 else mains[::-1]):
                for d in datas:
                    mt.setdefault(n, []).append(_lab_graph_time(lambda: run(ent, d, parts=1), flush, reps=9))
        mb = [e * EXPERT_BYTES for e in ne] * 2
        print(f"{tag} MAIN(-empty {empty:.1f}) " + " ".join(
            f"{n}m={statistics.mean(mt[n]) - empty:.1f}us({statistics.mean(b / ((t - empty) * 1e-6) for b, t in zip(mb, mt[n])) / 1e12:.2f}TB/s)"
            for n, _ in mains) + f" t={time.time() - t0:.0f}s", flush=True)
    del flush
    torch.cuda.synchronize()
    print(f"[lab] done {time.time() - t0:.1f}s {torch.cuda.get_device_name()} torch {torch.__version__}", flush=True)


_prepare_r21 = prepare


def prepare(weights):
    _T_PREP0[0] = time.time()
    state = _prepare_r21(weights)
    if state.get("mode") == "fused" and _FSK.get("ext") is not None and "fsk_fa" in state:
        try:
            _lab21(state, weights)
        except Exception as e:  # noqa: BLE001
            torch.cuda.synchronize()
            print(f"[lab] failed: {type(e).__name__}: {str(e)[:300]}", flush=True)
        state["fsk"] = {}   # timed = r20_fc's path
        print(f"[lab] timed fsk buckets {sorted(state['fsk'])} ws {sorted(state.get('ws', {}))}", flush=True)
    else:
        print("[lab] fsk unavailable, no lab", flush=True)
    return state
