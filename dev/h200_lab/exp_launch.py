"""Probe (b): launch / graph overheads under judge-like timing (cold L2, CUDA graph replay).

Lines: ev = event-timed replay after a 512 MB flush (median us); net = ev - empty-graph ev; span = CUPTI first kernel
start -> last kernel end; gap = CUPTI median idle between consecutive kernels in one replay.
"""
import statistics
import time

import torch
import triton
import triton.language as tl

import labutil as LU

try:
    from triton.language.extra.cuda import gdc_launch_dependents, gdc_wait
    HAVE_GDC = True
except Exception:
    HAVE_GDC = False


@triton.jit
def _k_tiny(x_ptr):
    pid = tl.program_id(0)
    tl.store(x_ptr + pid, pid.to(tl.float32))


if HAVE_GDC:
    @triton.jit
    def _k_tiny_pdl(x_ptr, EARLY: tl.constexpr):
        pid = tl.program_id(0)
        if EARLY:
            gdc_launch_dependents()
        gdc_wait()
        tl.store(x_ptr + pid, pid.to(tl.float32))
        if not EARLY:
            gdc_launch_dependents()


@triton.jit
def _k_spin(x_ptr, n_iter, BLOCK: tl.constexpr):
    """~n_iter dependent FMAs per thread: a kernel whose duration we control."""
    pid = tl.program_id(0)
    a = tl.arange(0, BLOCK).to(tl.float32) * 1e-3 + pid
    for _ in range(n_iter):
        a = a * 0.999 + 0.001
    tl.store(x_ptr + pid * BLOCK + tl.arange(0, BLOCK), a)


if HAVE_GDC:
    @triton.jit
    def _k_spin_pdl(x_ptr, n_iter, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        a = tl.arange(0, BLOCK).to(tl.float32) * 1e-3 + pid
        gdc_launch_dependents()
        for _ in range(n_iter):
            a = a * 0.999 + 0.001
        gdc_wait()
        tl.store(x_ptr + pid * BLOCK + tl.arange(0, BLOCK), a)


def _f(x):
    return LU.f1(x)


def exp_graph_base(budget):
    out = []
    fl = LU.time_flush_only(reps=20)
    out.append(f"flush512MB ev_med={_f(fl['med'])}us -> {512 * 1.048576 / fl['med']:.2f} TB/s (read)")
    e = LU.empty_us()
    buf = torch.zeros(1 << 16, device="cuda")
    g1 = LU.capture(lambda: _k_tiny[(1,)](buf, num_warps=1))
    cold = LU.time_graph(g1, reps=60, flush=True)
    warm = LU.time_graph(g1, reps=60, flush=False)
    sp = LU.cupti_batch([g1], reps=20)[0]["span"]
    out.append(f"empty_graph(add_) ev={_f(e)} | 1 triton kernel cold ev={_f(cold['med'])} p10={_f(cold['p10'])} "
               f"p90={_f(cold['p90'])} noflush_ev(host-bound)={_f(warm['med'])} kernel_span={_f(sp)}")
    # back-to-back replays without flush, CPU-side: replay launch cost (host us per replay)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(200):
        g1.replay()
    t1 = time.perf_counter()
    torch.cuda.synchronize()
    t2 = time.perf_counter()
    out.append(f"host replay() call={1e6 * (t1 - t0) / 200:.2f}us/replay, drain={1e6 * (t2 - t1):.0f}us "
               f"gpu_per_replay={1e6 * (t2 - t0) / 200:.2f}us")
    return out


def exp_launch_chain(budget):
    """N back-to-back tiny kernels in one graph: per-node increment, plain vs PDL, 1 CTA vs 132 CTAs."""
    out = []
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    buf = torch.zeros(1 << 16, device="cuda")
    Ns = [1, 2, 4, 8, 16, 32, 64]
    variants = [("plain_g1", 1, None), ("plain_g%d" % sms, sms, None)]
    if HAVE_GDC:
        variants += [("pdl_late_g1", 1, False), ("pdl_early_g1", 1, True), ("pdl_early_g%d" % sms, sms, True)]
    rows, g16 = [], []
    for vname, grid, early in variants:
        evs, graphs = [], []
        for n in Ns:
            if early is None:
                fn = lambda n=n, grid=grid: [_k_tiny[(grid,)](buf, num_warps=1) for _ in range(n)]
            else:
                fn = lambda n=n, grid=grid, early=early: [
                    _k_tiny_pdl[(grid,)](buf, EARLY=early, num_warps=1, launch_pdl=True) for _ in range(n)]
            g = LU.capture(fn)
            graphs.append(g)
            evs.append(LU.time_graph(g, reps=30)["med"])
        rows.append((vname, evs))
        g16.append(graphs[Ns.index(16)])
    cb = LU.cupti_batch(g16, reps=10)
    for (vname, evs), r in zip(rows, cb):
        slope = (evs[-1] - evs[0]) / (Ns[-1] - Ns[0])
        out.append(f"{vname} ev[N={','.join(map(str, Ns))}]=" + ",".join(_f(v) for v in evs)
                   + f" slope={_f(slope)}us/node N16: span={_f(r['span'])} gap={_f(r['gap'])} dur={_f(r['dur'])}")
    return out


def exp_pdl_overlap(budget):
    """Two dependent ~10-20 us kernels (66 or 132 CTAs): does PDL overlap the prologue/launch with the tail?"""
    out = []
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    BLOCK = 128
    buf = torch.zeros(4 * sms * BLOCK, device="cuda")
    # calibrate n_iter for ~10 us at grid=sms
    n_iter = 2000
    g = LU.capture(lambda: _k_spin[(sms,)](buf, n_iter, BLOCK=BLOCK, num_warps=4))
    t = LU.cupti_batch([g], reps=8)[0]["span"]
    n_iter = max(100, int(n_iter * 10.0 / max(t, 0.1)))
    for grid in (sms // 2, sms, 2 * sms):
        res = {}
        for mode in ("plain", "pdl"):
            if mode == "pdl" and not HAVE_GDC:
                continue
            k = _k_spin if mode == "plain" else _k_spin_pdl
            kw = {} if mode == "plain" else {"launch_pdl": True}
            for nk in (1, 4):
                gg = LU.capture(lambda nk=nk, k=k, kw=kw: [k[(grid,)](buf, n_iter, BLOCK=BLOCK, num_warps=4, **kw)
                                                           for _ in range(nk)])
                r = LU.time_graph(gg, reps=25)
                res[(mode, nk)] = r["med"]
                del gg
        line = f"grid={grid} n_iter={n_iter} " + " ".join(f"{m}x{nk}={_f(v)}" for (m, nk), v in res.items())
        if ("pdl", 4) in res:
            line += (f" | per extra kernel: plain={_f((res[('plain', 4)] - res[('plain', 1)]) / 3)} "
                     f"pdl={_f((res[('pdl', 4)] - res[('pdl', 1)]) / 3)}")
        out.append(line)
    return out


def exp_memset(budget):
    """Memset node (cudaMemsetAsync) vs torch zero_/fill_ kernel vs Triton store, inside a graph."""
    out = []
    try:
        from cuda.bindings import runtime as rt
    except Exception as e:
        rt = None
        out.append(f"cuda.bindings no ({type(e).__name__}) -> memset node not tested")
    for nbytes in (4096, 1 << 20, 64 << 20):
        t = torch.empty(nbytes // 4, dtype=torch.float32, device="cuda")
        res = {}
        res["zero_"] = LU.time_graph(LU.capture(lambda: t.zero_()), reps=25)["med"]
        res["fill1"] = LU.time_graph(LU.capture(lambda: t.fill_(1.0)), reps=25)["med"]
        if rt is not None:
            def ms():
                err = rt.cudaMemsetAsync(t.data_ptr(), 0, nbytes, torch.cuda.current_stream().cuda_stream)
                if int(err[0]) != 0:
                    raise RuntimeError(f"memset {err}")
            res["memset"] = LU.time_graph(LU.capture(ms), reps=25)["med"]
        out.append(f"{nbytes >> 10}KB " + " ".join(f"{k}={_f(v)}" for k, v in res.items()))
        del t
    return out


def exp_fork_join(budget):
    """Second stream inside a graph: A; fork(B on s1 || C on s0); join; D -- vs the same 4 kernels serial."""
    out = []
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    BLOCK = 128
    buf = torch.zeros(8 * sms * BLOCK, device="cuda")
    bufs = [buf[i * sms * BLOCK:(i + 1) * sms * BLOCK] for i in range(4)]
    s1 = torch.cuda.Stream()
    for n_iter, grid in ((1, 1), (3000, sms // 2), (3000, sms)):
        def serial():
            for b in bufs:
                _k_spin[(grid,)](b, n_iter, BLOCK=BLOCK, num_warps=4)

        def forked():
            _k_spin[(grid,)](bufs[0], n_iter, BLOCK=BLOCK, num_warps=4)
            cur = torch.cuda.current_stream()
            s1.wait_stream(cur)
            with torch.cuda.stream(s1):
                _k_spin[(grid,)](bufs[1], n_iter, BLOCK=BLOCK, num_warps=4)
            _k_spin[(grid,)](bufs[2], n_iter, BLOCK=BLOCK, num_warps=4)
            cur.wait_stream(s1)
            _k_spin[(grid,)](bufs[3], n_iter, BLOCK=BLOCK, num_warps=4)

        a = LU.time_graph(LU.capture(serial), reps=25)["med"]
        b = LU.time_graph(LU.capture(forked), reps=25)["med"]
        out.append(f"n_iter={n_iter} grid={grid} serial4={_f(a)} fork_join={_f(b)} diff={_f(b - a)}")
    return out


EXPERIMENTS = [
    dict(name="graph_base", fn=exp_graph_base, est_s=6, risky=False,
         doc="flush cost, empty graph, 1-kernel cold/warm replay, host replay cost"),
    dict(name="launch_chain", fn=exp_launch_chain, est_s=20, risky=False,
         doc="N tiny kernels per graph: us/node plain vs PDL, CUPTI gaps"),
    dict(name="pdl_overlap", fn=exp_pdl_overlap, est_s=15, risky=False,
         doc="4 dependent ~10us kernels: per-kernel cost plain vs PDL at grid 66/132/264"),
    dict(name="memset", fn=exp_memset, est_s=8, risky=False, doc="memset node vs zero_/fill_ kernels"),
    dict(name="fork_join", fn=exp_fork_join, est_s=8, risky=False, doc="2-stream fork/join in a graph vs serial"),
]
