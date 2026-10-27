# ================================================================ tma: Triton TMA-descriptor GEMM for m >= 64 (r2)
# out[m, n] = x[m, :] . W[n, :] with x and W tiles loaded by TMA (host TensorDescriptor; OOB rows zero-filled) and
# tl.dot (wgmma on sm_90). Grid (N/BN, split, ceil(M/BM)). split > 1: FP32 partial tiles in the split-K workspace and
# the last-arriving CTA of a tile sums them in fixed order (self-resetting semaphore, as the skinny kernel); router
# (HILO): BF16 hi + lo dots into one FP32 accumulator, FP32 atomics into a zeroed output.
# cfg = (BM, BN, BK, split, num_warps, num_stages, swap, atomic)
from triton.tools.tensor_descriptor import TensorDescriptor as _TDesc


@triton.jit
def _tma_kernel(x_desc, w_desc, w2_desc, out_ptr, ws_ptr, cnt_ptr, M, nkb, split, stride_om,
                BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, SWAP: tl.constexpr, HILO: tl.constexpr,
                ATOMIC: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    pid_m = tl.program_id(2)
    kb0 = pid_k * nkb // split
    kb1 = (pid_k + 1) * nkb // split
    m0 = pid_m * BM
    n0 = pid_n * BN
    if SWAP:
        acc = tl.zeros((BN, BM), dtype=tl.float32)
    else:
        acc = tl.zeros((BM, BN), dtype=tl.float32)
    for kb in range(kb0, kb1):
        k = kb * BK
        a = x_desc.load([m0, k])
        b = w_desc.load([n0, k])
        if SWAP:
            acc = tl.dot(b, a.T, acc)
        else:
            acc = tl.dot(a, b.T, acc)
        if HILO:
            b2 = w2_desc.load([n0, k])
            if SWAP:
                acc = tl.dot(b2, a.T, acc)
            else:
                acc = tl.dot(a, b2.T, acc)
    offs_ml = tl.arange(0, BM)
    offs_nl = tl.arange(0, BN)
    offs_m = m0 + offs_ml
    offs_n = n0 + offs_nl
    if SWAP:
        out_ptrs = out_ptr + offs_m[None, :] * stride_om + offs_n[:, None]
        mask = offs_m[None, :] < M
        idx = offs_nl[:, None] * BM + offs_ml[None, :]
    else:
        out_ptrs = out_ptr + offs_m[:, None] * stride_om + offs_n[None, :]
        mask = offs_m[:, None] < M
        idx = offs_ml[:, None] * BN + offs_nl[None, :]
    if ATOMIC:
        tl.atomic_add(out_ptrs, acc, mask=mask, sem="relaxed", scope="gpu")
    elif split == 1:
        tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty), mask=mask)
    else:
        tile = pid_m * tl.num_programs(0) + pid_n
        base = ws_ptr + tile * (split * BM * BN)
        tl.store(base + pid_k * (BM * BN) + idx, acc)
        tl.debug_barrier()
        count = tl.atomic_add(cnt_ptr + tile, 1, sem="acq_rel", scope="gpu")
        if count == split - 1:
            if SWAP:
                tot = tl.zeros((BN, BM), dtype=tl.float32)
            else:
                tot = tl.zeros((BM, BN), dtype=tl.float32)
            for s in range(split):
                tot += tl.load(base + s * (BM * BN) + idx, cache_modifier=".cg")
            tl.store(out_ptrs, tot.to(out_ptr.dtype.element_ty), mask=mask)
            tl.atomic_xchg(cnt_ptr + tile, 0, sem="relaxed", scope="gpu")


def _tma_ok(m, n, k, cfg, slot=None):
    bm, bn, bk, split, nw, ns, sw, at = cfg
    if n % bn or k % bk or split > k // bk or split < 1:
        return False
    m_pad = -(-m // bm) * bm
    ws_cap, cnt_cap = (WS_BYTES // 4, N_COUNTERS) if slot is None else (slot[0].numel(), slot[1].numel())
    if split > 1 and not at and n * m_pad * split > ws_cap:
        return False
    return (n // bn) * (m_pad // bm) <= cnt_cap


def _tma_wdesc(state, name, n, bn, bk):
    cache = state.setdefault("tma_wd", {})
    key = (name, n, bn, bk)
    d = cache.get(key)
    if d is None:
        d = cache[key] = _TDesc.from_tensor(state[name][:n], [bn, bk])
    return d


def _tma(x, layer, n, cfg, state, slot=None):
    m, k = x.shape
    bm, bn, bk, split, nw, ns, sw, at = cfg
    hilo = layer == "router"
    ws, cnt = (state["ws"], state["cnt"]) if slot is None else slot
    if hilo:
        wd = _tma_wdesc(state, "router_hi", n, bn, bk)
        wd2 = _tma_wdesc(state, "router_lo", n, bn, bk)
        out = torch.zeros((m, n), dtype=torch.float32, device=x.device)
    else:
        wd = wd2 = _tma_wdesc(state, layer, n, bn, bk)
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    xd = _TDesc.from_tensor(x, [bm, bk])
    _tma_kernel[(n // bn, split, -(-m // bm))](
        xd, wd, wd2, out, ws, cnt, m, k // bk, split, out.stride(0),
        BM=bm, BN=bn, BK=bk, SWAP=bool(sw), HILO=hilo, ATOMIC=bool(at), num_warps=nw, num_stages=ns)
    return out


_run_tma_base = _run


def _run(choice, layer, x, n, state, slot=None):
    if choice[0] == "tma":
        m, k = x.shape
        if not (x.is_contiguous() and x.data_ptr() % 16 == 0 and _tma_ok(m, n, k, choice[1], slot)
                and (layer == "router") == bool(choice[1][7])):
            b = next((bb for bb in M_BUCKETS if m <= bb), M_BUCKETS[-1])
            return _run_tma_base(TUNED_V2.get((layer, b), _default_choice(layer, m)), layer, x, n, state)
        return _tma(x, layer, n, choice[1], state, slot)
    return _run_tma_base(choice, layer, x, n, state, slot)


_fmt_tma_base = _fmt


def _fmt(c):
    if c[0] == "tma":
        bm, bn, bk, split, nw, ns, sw, at = c[1]
        return f"D{bm}/{bn}/{bk}/s{split}/w{nw}/st{ns}{'S' if sw else ''}{'a' if at else ''}"
    return _fmt_tma_base(c)


_try_choice_tma_base = _try_choice


def _try_choice(choice, layer, x, n, state):
    if choice[0] != "tma":
        return _try_choice_tma_base(choice, layer, x, n, state)
    while True:
        try:
            _run(choice, layer, x, n, state)
            torch.cuda.synchronize()
            return choice
        except triton.runtime.errors.OutOfResources:
            c = choice[1]
            if c[5] <= 2:
                return None
            choice = ("tma", c[:5] + (c[5] - 1,) + c[6:])
        except Exception:  # noqa: BLE001  (compile errors etc.: keep the next choice)
            return None


def _split_slots(state):
    """Disjoint split-K workspace + semaphore ranges per (layer, bucket, choice) (skinny and tma entries)."""
    entries = [((l, m, c), c) for (l, m), c in state["table"].items()]
    entries += [((l, m, a), a) for (l, m), (_, a) in state["prec_alt"].items()]
    slots, wo, co = {}, 0, 0
    ws, cnt = state["ws"], state["cnt"]
    for key, c in sorted(entries, key=lambda e: repr(e[0])):
        if c[0] in ("skinny", "skinny_ms"):
            bn, bm, bk, split, nw, ns, ev, at = c[1]
        elif c[0] == "tma":
            bm, bn, bk, split, nw, ns, sw, at = c[1]
        else:
            continue
        if split == 1 or at:
            continue
        n_full = state["router_hi" if key[0] == "router" else key[0]].shape[0]
        m_pad = -(-key[1] // bm) * bm
        nws, nct = n_full * m_pad * split, (n_full // bn) * (m_pad // bm)
        if wo + nws > ws.numel() or co + nct > cnt.numel():
            continue
        slots[key] = (ws[wo:wo + nws], cnt[co:co + nct])
        wo += -(-nws // 64) * 64
        co += -(-nct // 64) * 64
    return slots


# ---------------------------------------------------------------- in-prepare H200 sweep (check runs)
TMA_TUNE = True
TMA_MARGIN = 0.2  # us, same-run graph replay (25 reps) vs the incumbent
TMA_BUDGET_S = 235.0  # stop starting new shapes after this many seconds of prepare
# constexpr families (BM, BN, BK, num_warps, num_stages, swap) per m bucket; split picked per layer to fill the GPU
TMA_FAMS = {
    64: [(64, 64, 64, 4, 4, 0), (64, 128, 64, 4, 4, 0), (64, 64, 128, 4, 4, 0), (64, 128, 64, 4, 4, 1),
         (64, 256, 64, 8, 3, 0)],
    128: [(128, 64, 64, 4, 4, 0), (128, 128, 64, 8, 4, 0), (128, 64, 128, 4, 3, 0), (128, 128, 128, 8, 3, 0),
          (128, 64, 64, 4, 4, 1), (128, 128, 64, 4, 4, 1), (64, 128, 64, 4, 4, 0), (128, 256, 64, 8, 3, 0)],
    256: [(128, 128, 64, 8, 4, 0), (128, 256, 64, 8, 3, 0), (256, 128, 64, 8, 3, 0), (128, 64, 64, 4, 4, 0),
          (128, 128, 128, 8, 3, 0), (128, 128, 64, 4, 4, 1)],
}
# m <= 32: swap-AB (W rows on the wgmma M side, tokens on N), deep TMA ring, split-K for the narrow layers
_TMA_SMALL = [(0, 64, 256, 4, 4, 1), (0, 64, 128, 4, 6, 1), (0, 128, 128, 4, 4, 1), (0, 64, 512, 4, 3, 1),
              (0, 128, 256, 8, 3, 1)]
for _m in (1, 8, 16, 32):
    TMA_FAMS[_m] = [((16 if _m <= 16 else 32),) + f[1:] for f in _TMA_SMALL]
TMA_SHAPES = ([(l, m) for m in (128, 256, 64) for l in ("qkv_gate", "pooler", "unpooler", "o", "router")]
              + [(l, m) for m in (1, 16, 8, 32) for l in ("qkv_gate", "pooler", "router", "unpooler", "o")])


def _tma_cands(layer, m, n, k):
    out = []
    at = 1 if layer == "router" else 0
    for bm, bn, bk, nw, ns, sw in TMA_FAMS[m]:
        if n % bn or k % bk:
            continue
        tiles = (n // bn) * -(-m // bm)
        splits = {1} if tiles >= 100 else set()
        for target in (NUM_SMS, 2 * NUM_SMS):
            s = max(1, round(target / tiles))
            if s <= k // bk // 2:
                splits.add(s)
        if at:
            splits = {s for s in splits | {4, 8, 16} if tiles * s <= 4 * NUM_SMS and s <= k // bk // 2}
        for s in sorted(splits):
            if tiles * s < 48 or tiles * s > 3 * NUM_SMS:
                continue
            out.append(("tma", (bm, bn, bk, s, nw, ns, sw, at)))
    return out


def _tma_sweep(state, weights, t_start):
    dev = weights["router"].device
    flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=dev)
    gen = torch.Generator(device=dev).manual_seed(8642)
    lines, table = [], state["table"]
    for layer, m in TMA_SHAPES:
        if time.time() - t_start > TMA_BUDGET_S:
            lines.append(f"BUDGET at {layer} m{m}")
            break
        n_full, k = weights[layer].shape
        n = _n_for(layer, m, n_full)
        x = _synthetic_x(m, k, gen, dev)
        ref = x.double() @ weights[layer][:n].double().T
        tol = 2e-5 if layer == "router" else 5e-3
        inc = table[(layer, m)]
        res, bad, errs = [], 0, []
        for choice in [inc] + _tma_cands(layer, m, n, k):
            if time.time() - t_start > TMA_BUDGET_S + 20:
                break
            c = _try_choice(choice, layer, x, n, state) if choice[0] == "tma" else choice
            if c is None:
                bad += 1
                continue
            try:
                out = _run(c, layer, x, n, state)
                torch.cuda.synchronize()
                err = float((out.double() - ref).norm() / ref.norm())
                if not err < tol or not bool(torch.isfinite(out).all()):
                    bad += 1
                    errs.append(f"{_fmt(c)}:e{err:.1e}")
                    continue
                res.append([_graph_time(lambda c=c: _run(c, layer, x, n, state), flush, 7), c])
            except Exception as e:  # noqa: BLE001
                bad += 1
                errs.append(f"{_fmt(c)}:{type(e).__name__}")
                torch.cuda.synchronize()
        res.sort(key=lambda r: r[0])
        top = res[:3] + [r for r in res[3:] if r[1] == inc]
        for r in top:
            r[0] = _graph_time(lambda c=r[1]: _run(c, layer, x, n, state), flush, 25)
        top.sort(key=lambda r: r[0])
        t_inc = next((t for t, c in top if c == inc), float("nan"))
        win = top[0][1] if top else inc
        if win != inc and not (top[0][0] < t_inc - TMA_MARGIN):
            win = inc
        table[(layer, m)] = win
        if win != inc:
            state["prec_alt"].pop((layer, m), None)  # tma reduces in FP32: no per-m precision fallback needed
        allr = sorted(res, key=lambda r: r[0])
        lines.append(f"TMA {layer[:3]}{m} inc={t_inc:.2f}:{_fmt(inc)} n={len(res)} bad={bad} | "
                     + " ".join(f"{t:.2f}:{_fmt(c)}" for t, c in top[:3]) + f" -> {_fmt(win)}"
                     + (f" | rest " + " ".join(f"{t:.1f}:{_fmt(c)}" for t, c in allr[3:9]) if len(allr) > 3 else "")
                     + (f" | bad {' '.join(errs[:3])}" if errs else ""))
    del flush
    print("\n".join(lines), flush=True)
