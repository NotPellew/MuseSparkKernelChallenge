

# ======== appended: ab_lab.py (dev/r10, lab files only): paired in-prepare A/B of alternative frozen entries
AB_LAB = []  # [(layer, m, [choice, ...])]: each choice correctness-checked, then timed alternately (cold-L2 graphs)
AB_BUDGET_S = 215.0  # seconds since prepare() started


def _ab_post(state, weights, t_start):
    if not AB_LAB:
        return
    flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=weights["router"].device)
    gen = torch.Generator(device=flush.device).manual_seed(4711)
    for layer, m, choices in AB_LAB:
        if time.time() - t_start > AB_BUDGET_S:
            print("AB BUDGET", flush=True)
            break
        n = _n_for(layer, m, weights[layer].shape[0])
        x = _synthetic_x(m, weights[layer].shape[1], gen, flush.device)
        ok = []
        for c in choices:
            try:
                e = _lzk_check(c, layer, m, n, state, weights, gen) if c[0] == "lzk" else None
                if e:
                    print(f"AB {layer[:3]}{m} {_fmt(c)} wrong here ({e})", flush=True)
                    continue
                _run(c, layer, x, n, state)
                torch.cuda.synchronize()
                ok.append(c)
            except Exception as ex:  # noqa: BLE001
                print(f"AB {layer[:3]}{m} {_fmt(c)} failed {type(ex).__name__}: {str(ex)[:80]}", flush=True)
                torch.cuda.synchronize()
        ts = {c: [] for c in ok}
        for _ in range(4):  # alternate: 4 rounds x 25 reps each
            for c in ok:
                ts[c].append(_graph_time(lambda c=c: _run(c, layer, x, n, state), flush, 25))
        print(f"AB {layer[:3]}{m} " + " | ".join(f"{_fmt(c)} {sorted(v)[len(v) // 2]:.2f} ({' '.join(f'{t:.2f}' for t in v)})"
                                             for c, v in ts.items()), flush=True)
    del flush


_post_prepare_ab_base = _post_prepare


def _post_prepare(state, weights, t_start):
    _post_prepare_ab_base(state, weights, t_start)
    try:
        _ab_post(state, weights, t_start)
    except Exception as e:  # noqa: BLE001
        print(f"[ab] FAILED {type(e).__name__}: {str(e)[:200]}", flush=True)
        torch.cuda.synchronize()
