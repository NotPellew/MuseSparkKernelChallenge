

# ======== appended: r11 LAB (dev/r11/lab_tail.py; lab checks only, never in the file that is submitted)
# Paired in-prepare A/B, as the judge times it (CUDA graph replay, cold L2): the r10_d route (_kernel_fn_r10) against
# F.linear (the baseline's call) at every m of LAB_M for the four BF16 layers, and the router's kernels against
# SGLang's FP32 / hi-lo path at LAB_ROUTER_M. NULL lines time F.linear against a second capture of F.linear (the noise
# floor of this method). Output is compact because the judge returns only the last 16000 characters of the log.
LAB_PRIO_M = (1, 8, 16, 32, 128, 256, 2, 3, 7, 9, 15, 17, 31, 33, 48, 64, 96, 127, 129, 192, 255, 257)  # scored + the review list
LAB_FN = __LAB_FN__  # the function timed against F.linear: _kernel_fn_r10 (lab 1: the board route) or kernel_fn (lab 2: the r11 routing)
LAB_M = list(LAB_PRIO_M) + [m for m in __LAB_GRID__ if m not in LAB_PRIO_M]
LAB_NULL_M = (33, 96, 129, 192, 257, 300)
LAB_LAYERS = ("pooler", "unpooler", "qkv_gate", "o")
LAB_ROUTER_M = (2, 3, 7, 9, 15, 17, 31, 33, 48, 64, 96, 127, 129, 192, 255, 257)
LAB_RAW_M = (1, 2, 3, 7, 8, 9, 15, 16, 17, 24, 31, 32, 33, 48, 64, 96, 127, 128, 129, 192, 255, 256, 257, 300)
LAB_ROUNDS = 6
LAB_REPS = 25
LAB_BUDGET_S = 200.0  # stop timing this many seconds after prepare() started (worst case ends ~210 s)
LAB_EV_OVERHEAD_US = 2.3  # event + graph-launch cost inside _graph_time (the judge subtracts about the same)


def _lab_pair(fa, fb, flush):
    """Medians (us) of `fa` and `fb` over LAB_ROUNDS alternating rounds (order swapped every round)."""
    ta, tb = [], []
    for r in range(LAB_ROUNDS):
        if r % 2 == 0:
            ta.append(_graph_time(fa, flush, LAB_REPS))
            tb.append(_graph_time(fb, flush, LAB_REPS))
        else:
            tb.append(_graph_time(fb, flush, LAB_REPS))
            ta.append(_graph_time(fa, flush, LAB_REPS))
    return sorted(ta)[len(ta) // 2], sorted(tb)[len(tb) // 2]


def _lab_router_ref(x, state):
    if x.shape[0] <= 8:
        return F.linear(x.float(), state["router"])
    acc = torch.mm(x, state["router_hi_t"], out_dtype=torch.float32)
    acc += torch.mm(x, state["router_lo_t"], out_dtype=torch.float32)
    return acc


def _lab_run(state, weights, t_start):
    dev = weights["router"].device
    flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=dev)
    gen = torch.Generator(device=dev).manual_seed(77)
    ov = LAB_EV_OVERHEAD_US
    dense, raw, nulls, rout = {l: [] for l in LAB_LAYERS}, {}, [], []
    stopped = None
    t_lab = time.time()
    for m in LAB_M:
        if time.time() - t_start > LAB_BUDGET_S:
            stopped = m
            break
        for layer in LAB_LAYERS:
            w = state[layer]
            k = w.shape[1]
            n = _n_for(layer, m, w.shape[0])
            x = torch.randn((m, k), generator=gen, device=dev).to(torch.bfloat16)
            data = {"x": x, "config": {"m": m, "n": n, "k": k, "layer": layer}}
            wn = w[:n]
            try:
                to, tr = _lab_pair(lambda: LAB_FN(data, state), lambda: F.linear(x, wn), flush)
            except Exception as ex:  # noqa: BLE001
                print(f"LAB {layer[:3]} m{m} FAILED {type(ex).__name__}: {str(ex)[:100]}", flush=True)
                torch.cuda.synchronize()
                continue
            dense[layer].append((m, (tr - ov) / max(to - ov, 0.5)))
            if m in LAB_RAW_M:
                raw[(layer, m)] = (to, tr)
            if m in LAB_NULL_M:
                t1, t2 = _lab_pair(lambda: F.linear(x, wn), lambda: F.linear(x, wn), flush)
                nulls.append((layer, m, t1, t2, (t2 - ov) / max(t1 - ov, 0.5)))
    if stopped is None:
        for m in LAB_ROUTER_M:
            if time.time() - t_start > LAB_BUDGET_S:
                break
            x = torch.randn((m, 8192), generator=gen, device=dev).to(torch.bfloat16)
            data = {"x": x, "config": {"m": m, "n": 256, "k": 8192, "layer": "router"}}
            try:
                to, tr = _lab_pair(lambda: LAB_FN(data, state), lambda: _lab_router_ref(x, state), flush)
                rout.append((m, to, tr, (tr - ov) / max(to - ov, 0.5)))
            except Exception as ex:  # noqa: BLE001
                print(f"LAB rou m{m} FAILED {type(ex).__name__}: {str(ex)[:100]}", flush=True)
                torch.cuda.synchronize()
    print(f"[lab] {time.time() - t_lab:.1f}s; stopped at {stopped}; ratio = (F.linear - {ov}) / ({LAB_FN.__name__} - {ov}) "
          f"x100, ev us = event-timed incl. ~{ov} us; table: SCORED_M {SCORED_M} R11_OURS {R11_OURS}", flush=True)
    for layer, rows in dense.items():
        print(f"LABR {layer[:3]} " + " ".join(f"{m}:{int(round(r * 100))}" for m, r in sorted(rows)), flush=True)
    for layer in dense:
        print(f"LABU {layer[:3]} (m:ours/F.linear ev us) " + " ".join(
            f"{m}:{raw[(layer, m)][0]:.1f}/{raw[(layer, m)][1]:.1f}" for m in LAB_RAW_M if (layer, m) in raw), flush=True)
    print("LABN (NULL: F.linear vs F.linear, ev us ; =ratio x100) " + " ".join(f"{l[:3]}{m}:{t1:.1f}/{t2:.1f}={int(round(r * 100))}"
                                                           for l, m, t1, t2, r in nulls), flush=True)
    print("LABROU (m:ours/SGLang ev us=ratio x100) " + " ".join(f"{m}:{to:.1f}/{tr:.1f}={int(round(r * 100))}"
                                                              for m, to, tr, r in rout), flush=True)
    del flush


_prepare_r11_base = prepare


def prepare(weights):
    t_start = time.time()
    state = _prepare_r11_base(weights)
    try:
        _lab_run(state, weights, t_start)
    except Exception as e:  # noqa: BLE001
        print(f"[lab] FAILED {type(e).__name__}: {str(e)[:200]}", flush=True)
        torch.cuda.synchronize()
    return state
