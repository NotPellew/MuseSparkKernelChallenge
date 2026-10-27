# ======== appended: r12 lab 4 (dev/r12/lab4_tail.py). prepare() only. Does not change the scored route.
# First-writer epilogue for the frozen router tmap configs. One CTA stores the tile, the others
# atomic-add onto that store, and the last CTA clears the counters. No rk_zero launch. A spin
# is a fixed 32-trip loop, and the launch is skipped when the grid cannot be resident.

R12_FW = (
    (32, (32, 64, 128, 16, 4, 5, 1, 1)),
    (128, (128, 64, 64, 33, 4, 4, 0, 1)),
    (256, (128, 64, 64, 16, 4, 4, 0, 1)),
)


@triton.jit
def _r12_fw_kernel(x_desc, w_desc, w2_desc, out_ptr, claim_ptr, ready_ptr, done_ptr,
                   M, nkb, split, stride_om,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, SWAP: tl.constexpr):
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
        b2 = w2_desc.load([n0, k])
        if SWAP:
            acc = tl.dot(b, a.T, acc)
            acc = tl.dot(b2, a.T, acc)
        else:
            acc = tl.dot(a, b.T, acc)
            acc = tl.dot(a, b2.T, acc)
    offs_m = m0 + tl.arange(0, BM)
    offs_n = n0 + tl.arange(0, BN)
    if SWAP:
        out_ptrs = out_ptr + offs_m[None, :] * stride_om + offs_n[:, None]
        mask = offs_m[None, :] < M
    else:
        out_ptrs = out_ptr + offs_m[:, None] * stride_om + offs_n[None, :]
        mask = offs_m[:, None] < M
    tile = pid_m * tl.num_programs(0) + pid_n
    claim = tl.atomic_add(claim_ptr + tile, 1, sem="acq_rel", scope="gpu")
    if claim == 0:
        tl.store(out_ptrs, acc, mask=mask)
        tl.atomic_xchg(ready_ptr + tile, 1, sem="release", scope="gpu")
    else:
        ready = tl.atomic_add(ready_ptr + tile, 0, sem="acquire", scope="gpu")
        for _it in tl.static_range(32):
            if ready == 0:
                ready = tl.atomic_add(ready_ptr + tile, 0, sem="acquire", scope="gpu")
        if ready != 0:
            tl.atomic_add(out_ptrs, acc, mask=mask, sem="relaxed", scope="gpu")
    fin = tl.atomic_add(done_ptr + tile, 1, sem="acq_rel", scope="gpu")
    if fin == split - 1:
        tl.atomic_xchg(claim_ptr + tile, 0, sem="relaxed", scope="gpu")
        tl.atomic_xchg(ready_ptr + tile, 0, sem="relaxed", scope="gpu")
        tl.atomic_xchg(done_ptr + tile, 0, sem="relaxed", scope="gpu")


def _r12_fw_err(out, ref):
    if out.dtype != torch.float32 or tuple(out.shape) != tuple(ref.shape) or not bool(torch.isfinite(out).all()):
        return False, "bad output"
    err = float((out.double() - ref.double()).norm() / ref.double().norm().clamp(min=1e-30))
    return True, err


def _r12_fw_capture(fn):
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
    return g


def _r12_fw_paired(g_inc, g_cand, flush, reps):
    ev_i, ev_c = [], []
    for i in range(reps):
        seq = ((g_inc, ev_i), (g_cand, ev_c)) if i % 2 == 0 else ((g_cand, ev_c), (g_inc, ev_i))
        for g, bucket in seq:
            flush.sum()
            a = torch.cuda.Event(enable_timing=True)
            b = torch.cuda.Event(enable_timing=True)
            a.record()
            g.replay()
            b.record()
            bucket.append((a, b))
    torch.cuda.synchronize()
    ti = [a.elapsed_time(b) * 1e3 for a, b in ev_i]
    tc = [a.elapsed_time(b) * 1e3 for a, b in ev_c]
    ratios = sorted(c / i for i, c in zip(ti, tc) if i > 0)
    med = lambda xs: sorted(xs)[len(xs) // 2]  # noqa: E731
    return med(ti), med(tc), ratios[len(ratios) // 2]


def _r12_fw_lab(state, weights, t_start):
    print("[r12fw] lab4", flush=True)
    dev = weights["router"].device
    sms = torch.cuda.get_device_properties(dev).multi_processor_count
    smoke = os.environ.get("R12_LAB4_SMOKE") == "1"
    reps = 2 if smoke else 12
    n = int(weights["router"].shape[0])
    k = int(weights["router"].shape[1])
    flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=dev)
    for m, cfg in R12_FW:
        if time.time() - t_start > 270:
            print(f"LABFW stop elapsed={time.time() - t_start:.1f}s before m={m}", flush=True)
            break
        bm, bn, bk, split, nw, ns, sw, _at = cfg
        tiles = (n // bn) * ((m + bm - 1) // bm)
        use = split
        if tiles * use > sms:
            if smoke:
                use = max(2, sms // tiles)
            if tiles * use > sms:
                print(f"LABFW router {m} skip grid {tiles * split} > {sms} sms", flush=True)
                continue
        gen = torch.Generator(device=dev).manual_seed(9100 + m)
        x = _synthetic_x(m, k, gen, dev)
        ref = x.double() @ weights["router"][:n].double().T
        hold = {}

        def inc_fn(x=x, m=m, n=n, k=k):
            y = kernel_fn({"x": x, "config": {"m": m, "n": n, "k": k, "layer": "router"}}, state)
            hold["y"] = y
            return y

        try:
            y_inc = inc_fn()
            torch.cuda.synchronize()
        except Exception as e:  # noqa: BLE001
            print(f"LABFW router {m} inc {type(e).__name__}: {str(e)[:140]}", flush=True)
            try:
                torch.cuda.synchronize()
            except Exception:
                pass
            continue
        ok_i, inc_err = _r12_fw_err(y_inc, ref)
        if not ok_i:
            print(f"LABFW router {m} inc {inc_err}", flush=True)
            continue
        bar = max(5e-5, 4.0 * inc_err)
        claim = torch.zeros(tiles, dtype=torch.int32, device=dev)
        ready = torch.zeros(tiles, dtype=torch.int32, device=dev)
        done = torch.zeros(tiles, dtype=torch.int32, device=dev)
        wd = _tma_wdesc(state, "router_hi", n, bn, bk)
        wd2 = _tma_wdesc(state, "router_lo", n, bn, bk)

        def launch(out=None, x=x, m=m, n=n, k=k, bm=bm, bn=bn, bk=bk, use=use, sw=sw, nw=nw, ns=ns,
                   claim=claim, ready=ready, done=done, wd=wd, wd2=wd2):
            out = torch.empty((m, n), dtype=torch.float32, device=x.device)
            xd = _TDesc.from_tensor(x, [bm, bk])
            _r12_fw_kernel[(n // bn, use, (m + bm - 1) // bm)](
                xd, wd, wd2, out, claim, ready, done, m, k // bk, use, out.stride(0),
                BM=bm, BN=bn, BK=bk, SWAP=bool(sw), num_warps=nw, num_stages=ns)
            return out

        try:
            out = launch()
            torch.cuda.synchronize()
            out = launch()
            torch.cuda.synchronize()
        except Exception as e:  # noqa: BLE001
            print(f"LABFW router {m} launch {type(e).__name__}: {str(e)[:160]}", flush=True)
            try:
                torch.cuda.synchronize()
            except Exception:
                pass
            continue
        ok, err = _r12_fw_err(out, ref)
        if not ok or err > bar or int(claim.sum()) != 0:
            print(f"LABFW router {m} prec {err if ok else 'bad'} bar={bar:.1e} claim={int(claim.sum())}", flush=True)
            continue
        try:
            g_inc = _r12_fw_capture(inc_fn)
            held = {}

            def launch_hold(held=held):
                held["y"] = launch()

            g = _r12_fw_capture(launch_hold)
            held["y"].fill_(float("nan"))
            g.replay()
            torch.cuda.synchronize()
            okp, errp = _r12_fw_err(held["y"], ref)
            if not okp or errp > bar:
                print(f"LABFW router {m} poison {errp if okp else 'bad'}", flush=True)
                del g, g_inc
                continue
            ti, tc, ratio = _r12_fw_paired(g_inc, g, flush, reps)
            del g, g_inc
        except Exception as e:  # noqa: BLE001
            print(f"LABFW router {m} graph {type(e).__name__}: {str(e)[:160]}", flush=True)
            try:
                torch.cuda.synchronize()
            except Exception:
                pass
            continue
        pct = 100.0 * (1.0 - ratio)
        tag = "smoke" if use != split else "scored"
        print(f"LABFW router {m} {tag} split={use} {tc:.2f} {pct:.2f} {ratio:.4f} inc={ti:.2f} err={err:.1e}",
              flush=True)
        if use == split and ratio <= 0.97:
            print(f"LABWIN router {m} {pct:.2f} fw {bm} {bn} {bk} {split} {nw} {ns} {sw}", flush=True)
    print("LABDONE", flush=True)


_post_prepare_r12_fw = _post_prepare


def _post_prepare(state, weights, t_start):
    _post_prepare_r12_fw(state, weights, t_start)
    try:
        _r12_fw_lab(state, weights, t_start)
    except Exception as e:  # noqa: BLE001
        print(f"[r12fw] post FAILED {type(e).__name__}: {str(e)[:200]}", flush=True)
        try:
            torch.cuda.synchronize()
        except Exception:
            pass
        print("LABDONE", flush=True)
