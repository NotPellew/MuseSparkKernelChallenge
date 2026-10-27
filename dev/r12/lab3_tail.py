# ======== appended: r12 lab 3 (dev/r12/lab3_tail.py). prepare() only. Does not change the scored route.
# Router rk cluster path with SA=1: the cluster reduces in DSMEM and stores once, so there is no
# rk_zero and no atomic. Two instantiations of the kernel already in this file. A LABWIN is a
# confirmed paired median cand/inc <= 0.97.

_R12RK = {"mod": None, "err": None}
# (WN, RBW, NB, NSTG, D, FR, MB). TN = 16*WN*RBW, MT = 8*(8/WN)*NB.
R12_RK_SPEC = {
    0: (4, 1, 2, 4, 4, 2, 1),  # TN 64, MT 32
    1: (4, 1, 8, 4, 4, 2, 1),  # TN 64, MT 128
}
R12_RK_PLAN = ((32, 0), (128, 1), (256, 1))
R12_RK_SC = (8, 16)


def _r12_rk_lim():
    if os.environ.get("R12_LAB3_SMOKE") == "1":
        return {"plan": ((32, 0),), "sc": (8,), "reps": 2}
    return {"plan": R12_RK_PLAN, "sc": R12_RK_SC, "reps": 12}


def _r12_rk_module():
    if _R12RK["mod"] is None and _R12RK["err"] is None:
        try:
            import hashlib
            import tempfile

            from torch.utils.cpp_extension import load_inline

            src = _RK_SRC
            i = src.find("#define RK_VARIANTS(X)")
            if i < 0:
                raise RuntimeError("RK_VARIANTS missing")
            j = src.find("\n", i)
            src = src[:i] + (
                "#define RK_VARIANTS(X) \\\n"
                "  X(0, 4, 1, 2, 4, 4, 2, 1) \\\n"
                "  X(1, 4, 1, 8, 4, 4, 2, 1)\n"
            ) + src[j + 1:]
            t0 = time.time()
            cc = torch.cuda.get_device_capability()
            arch = f"{cc[0]}{cc[1]}" + ("a" if cc[0] >= 9 else "")
            tag = hashlib.sha1(src.encode()).hexdigest()[:12]
            bdir = os.path.join(tempfile.gettempdir(), f"okc_rkr12_{arch}_{tag}")
            os.makedirs(bdir, exist_ok=True)
            _R12RK["mod"] = load_inline(
                "okc_rkr12", _RK_CPP, cuda_sources=src,
                functions=["rk_launch", "rk_clusters", "rk_zero_launch"],
                extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}"],
                build_directory=bdir, verbose=False)
            print(f"[r12rk] built in {time.time() - t0:.1f}s for sm_{arch}", flush=True)
        except Exception as e:  # noqa: BLE001
            _R12RK["err"] = f"{type(e).__name__}: {str(e)[-400:]}"
            print(f"[r12rk] build failed: {_R12RK['err'][:800]}", flush=True)
    return _R12RK["mod"]


def _r12_rk_geom(var):
    wn, rbw, nb, _ns, _d, _fr, _mb = R12_RK_SPEC[var]
    return wn * rbw * 16, (8 // wn) * nb * 8


def _r12_rk_err(out, ref):
    if out.dtype != torch.float32 or tuple(out.shape) != tuple(ref.shape) or not bool(torch.isfinite(out).all()):
        return False, "bad output"
    err = float((out.double() - ref.double()).norm() / ref.double().norm().clamp(min=1e-30))
    return True, err


def _r12_rk_lab(state, weights, t_start):
    """Time SA=1 rk (no rk_zero) against tmap. Does not write state['table']."""
    lim = _r12_rk_lim()
    print("[r12rk] lab3", flush=True)
    mod = _r12_rk_module()
    if mod is None:
        print("LABRK build skipped", flush=True)
        print("LABDONE", flush=True)
        return
    try:
        _rk_packs(state, weights)
    except Exception as e:  # noqa: BLE001
        print(f"LABRK pack {type(e).__name__}: {str(e)[:160]}", flush=True)
        print("LABDONE", flush=True)
        return
    wp = state.get("rkp")
    if wp is None:
        print("LABRK no pack", flush=True)
        print("LABDONE", flush=True)
        return
    dev = weights["router"].device
    flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=dev)
    n = int(weights["router"].shape[0])
    k = int(weights["router"].shape[1])
    for m, var in lim["plan"]:
        if time.time() - t_start > 270:
            print(f"LABRK stop elapsed={time.time() - t_start:.1f}s before m={m}", flush=True)
            break
        tn, mt = _r12_rk_geom(var)
        gen = torch.Generator(device=dev).manual_seed(8100 + m)
        x = _synthetic_x(m, k, gen, dev)
        ref = x.double() @ weights["router"][:n].double().T
        hold = {}

        def inc_fn(x=x, m=m, n=n, k=k):
            hold["y"] = kernel_fn({"x": x, "config": {"m": m, "n": n, "k": k, "layer": "router"}}, state)

        try:
            g_inc = _r12_rk_capture(inc_fn)
        except Exception as e:  # noqa: BLE001
            print(f"LABRK router {m} inc-capture {type(e).__name__}: {str(e)[:120]}", flush=True)
            if not _r12_rk_alive():
                break
            continue
        y_inc = hold["y"]
        ok_i, inc_err = _r12_rk_err(y_inc, ref)
        if not ok_i:
            print(f"LABRK router {m} inc {inc_err}", flush=True)
            del g_inc
            continue
        bar = max(5e-5, 4.0 * inc_err)
        for sc in lim["sc"]:
            if not (1 <= sc <= 16 and sc <= k // 64 and n % tn == 0 and k % 64 == 0):
                print(f"LABRK router {m} sc={sc} skip geom tn={tn} mt={mt}", flush=True)
                continue
            out = torch.empty((m, n), dtype=torch.float32, device=dev)

            def launch(out=out, x=x, sc=sc, var=var, m=m, n=n, k=k, wp=wp):
                # Current stream: the side stream during warmup, the capturing stream during capture.
                stream = torch.cuda.current_stream().cuda_stream
                err = mod.rk_launch(var, wp.data_ptr(), x.data_ptr(), out.data_ptr(), m, n, k,
                                    sc, 1, 0, 0, 0, stream)
                if err:
                    raise RuntimeError(f"rk_launch {err}")
                return out

            try:
                launch()
                torch.cuda.synchronize()
                launch()
                torch.cuda.synchronize()
            except Exception as e:  # noqa: BLE001
                print(f"LABRK router {m} sc={sc} launch {type(e).__name__}: {str(e)[:140]}", flush=True)
                if not _r12_rk_alive():
                    del g_inc
                    print("LABDONE", flush=True)
                    return
                continue
            ok, err = _r12_rk_err(out, ref)
            if not ok or err > bar:
                print(f"LABRK router {m} sc={sc} prec {err if ok else 'bad'} bar={bar:.1e}", flush=True)
                continue
            try:
                g = _r12_rk_capture(launch)
                out.fill_(float("nan"))
                g.replay()
                torch.cuda.synchronize()
                okp, errp = _r12_rk_err(out, ref)
                if not okp or errp > bar:
                    print(f"LABRK router {m} sc={sc} poison {errp if okp else 'bad'}", flush=True)
                    del g
                    continue
                ti, tc, ratio = _r12_rk_paired(g_inc, g, flush, lim["reps"])
                del g
            except Exception as e:  # noqa: BLE001
                print(f"LABRK router {m} sc={sc} graph {type(e).__name__}: {str(e)[:140]}", flush=True)
                if not _r12_rk_alive():
                    del g_inc
                    print("LABDONE", flush=True)
                    return
                continue
            pct = 100.0 * (1.0 - ratio)
            print(f"LABRK router {m} sc={sc} var={var} tn={tn} mt={mt} {tc:.2f} {pct:.2f} {ratio:.4f} "
                  f"inc={ti:.2f} err={err:.1e}", flush=True)
            if ratio <= 0.97:
                print(f"LABWIN router {m} {pct:.2f} rk {var} {sc} 1", flush=True)
        del g_inc
    # The base prepare drops rkp when the scored route is tmap. Put that back.
    if not any(c[0] == "rk" for c in state["table"].values()):
        state.pop("rkp", None)
    print("LABDONE", flush=True)


def _r12_rk_alive():
    try:
        torch.cuda.synchronize()
        return True
    except Exception as e:  # noqa: BLE001
        print(f"LABABORT device {type(e).__name__}: {str(e)[:160]}", flush=True)
        return False


def _r12_rk_capture(fn):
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


def _r12_rk_paired(g_inc, g_cand, flush, reps):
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


_post_prepare_r12_rk = _post_prepare


def _post_prepare(state, weights, t_start):
    _post_prepare_r12_rk(state, weights, t_start)
    try:
        _r12_rk_lab(state, weights, t_start)
    except Exception as e:  # noqa: BLE001
        print(f"[r12rk] post FAILED {type(e).__name__}: {str(e)[:200]}", flush=True)
        torch.cuda.synchronize()
        print("LABDONE", flush=True)
