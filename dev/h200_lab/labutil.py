"""Shared timing helpers for the H200 lab (measurement only; nothing here goes into a submission).

Judge-like timing: capture the callable as a CUDA graph, and before every replay read a 512 MB buffer (cold L2,
as the judge does), then time the replay alone with CUDA events (the flush is outside the timed interval, so its
cost is removed by construction). `empty_us()` is the same measurement for a graph holding one 1-thread kernel:
subtract it to get the judge's "minus fixed overhead" view. Optional CUPTI spans (torch.profiler): first kernel
start -> last kernel end inside each replay, i.e. without graph-launch latency.

Rules for this file and every exp_*.py (embed.py wraps each file in a function scope):
  no `global` statements, no `from x import *`, no globals(); keep module-level code cheap (defs and constants).
"""
import math
import statistics
import time

import torch

try:
    import triton
    import triton.language as tl
except Exception:  # pragma: no cover
    triton = None
    tl = None

FLUSH_BYTES = 512 << 20
_S = {}  # lazily built state: flush buffer, sink, empty graph, deadline, emitter


# ----------------------------------------------------------------------------------------------------------- output
def emit(line):
    """Print one result line now (prefixed by the runner); use for long sweeps so partial results survive."""
    f = _S.get("emit")
    if f is not None:
        f(line)
    else:
        print(line, flush=True)


def f1(x):
    """Compact number: 3 significant digits-ish."""
    if x is None:
        return "na"
    if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
        return "nan"
    a = abs(x)
    if a >= 100:
        return f"{x:.0f}"
    if a >= 10:
        return f"{x:.1f}"
    if a >= 1:
        return f"{x:.2f}"
    return f"{x:.3f}"


def deadline_left():
    d = _S.get("deadline")
    return 1e9 if d is None else d - time.time()


def set_deadline(t):
    _S["deadline"] = t


# ------------------------------------------------------------------------------------------------------------ flush
if triton is not None:
    @triton.jit
    def _lab_flush_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        npg = tl.num_programs(0)
        acc = tl.zeros([BLOCK], dtype=tl.int32)
        for start in range(pid * BLOCK, n, npg * BLOCK):
            offs = start + tl.arange(0, BLOCK)
            acc += tl.load(x_ptr + offs, mask=offs < n, other=0)
        tl.store(out_ptr + pid, tl.sum(acc, axis=0))


def _flush_state():
    if "flush" not in _S:
        n = FLUSH_BYTES // 4
        _S["flush"] = torch.ones(n, dtype=torch.int32, device="cuda")
        sms = torch.cuda.get_device_properties(0).multi_processor_count
        _S["flush_grid"] = sms * 4
        _S["sink"] = torch.zeros(_S["flush_grid"], dtype=torch.int32, device="cuda")
    return _S


def flush_l2():
    """Read 512 MB (a read-only pass, as the judge's flush), evicting L2."""
    s = _flush_state()
    if triton is not None:
        _lab_flush_kernel[(s["flush_grid"],)](s["flush"], s["sink"], s["flush"].numel(), BLOCK=2048, num_warps=8)
    else:
        torch.sum(s["flush"], dtype=torch.int64)


def cleanup():
    """Free everything this module allocated (call before prepare returns)."""
    for k in ("flush", "sink", "empty_graph", "empty_buf"):
        _S.pop(k, None)
    _S.pop("empty_us", None)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()


# ----------------------------------------------------------------------------------------------------------- graphs
def capture(fn, warmup=2, stream=None):
    """Warm up fn on a side stream, then capture it as a CUDA graph."""
    s = stream or torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(warmup):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()
    return g


def _stats(ts):
    ts = sorted(ts)
    n = len(ts)
    return dict(med=statistics.median(ts), p10=ts[int(0.1 * (n - 1))], p90=ts[int(0.9 * (n - 1))], min=ts[0], n=n)


def time_graph(g, reps=40, flush=True, warm=2):
    """g: CUDAGraph (or a callable to capture). Per rep: [flush] -> event -> replay -> event. Returns stats in us."""
    if not isinstance(g, torch.cuda.CUDAGraph):
        g = capture(g)
    for _ in range(warm):
        g.replay()
    torch.cuda.synchronize()
    evs = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(reps)]
    for a, b in evs:
        if flush:
            flush_l2()
        a.record()
        g.replay()
        b.record()
    torch.cuda.synchronize()
    return _stats([a.elapsed_time(b) * 1e3 for a, b in evs])


def time_flush_only(reps=20):
    """The flush itself (event-timed), for reference: what a read of 512 MB costs."""
    _flush_state()
    flush_l2()
    torch.cuda.synchronize()
    evs = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(reps)]
    for a, b in evs:
        a.record()
        flush_l2()
        b.record()
    torch.cuda.synchronize()
    return _stats([a.elapsed_time(b) * 1e3 for a, b in evs])


def empty_us(reps=60):
    """Cold-L2 event time of a graph with one tiny kernel: the fixed overhead to subtract (cached)."""
    if "empty_us" not in _S:
        buf = torch.zeros(1, device="cuda")
        _S["empty_buf"] = buf
        g = capture(lambda: buf.add_(1.0))
        _S["empty_graph"] = g
        _S["empty_us"] = time_graph(g, reps=reps)["med"]
    return _S["empty_us"]


def bench(fn, reps=40, flush=True, cupti=False):
    """Capture fn, time it judge-like. Returns dict: med/p10/p90 (event us), net (= med - empty_us),
    and if cupti: span (median first-kernel-start -> last-kernel-end us) and kern [(name, med us)]."""
    g = capture(fn)
    r = time_graph(g, reps=reps, flush=flush)
    r["net"] = r["med"] - empty_us()
    if cupti:
        try:
            sp, kern = cupti_spans(g, reps=max(10, reps // 2), flush=flush)
            r["span"] = statistics.median(sp) if sp else None
            r["kern"] = kern
        except Exception as e:  # profiler unavailable
            r["span"] = None
            r["kern"] = [("cupti_err:" + type(e).__name__, 0.0)]
    del g
    return r


# ------------------------------------------------------------------------------------------------------------ CUPTI
def cupti_events(fn_body, extra_config=None):
    """Run fn_body() under torch.profiler (CUDA activity); return sorted device events (name, start_ns, dur_ns)."""
    from torch.profiler import ProfilerActivity, profile

    kw = {}
    if extra_config is not None:
        kw["experimental_config"] = extra_config
    with profile(activities=[ProfilerActivity.CUDA], **kw) as prof:
        fn_body()
        torch.cuda.synchronize()
    out = []
    for e in prof.profiler.kineto_results.events():
        if e.device_type() == torch.autograd.DeviceType.CUDA and e.duration_ns() > 0:
            out.append((e.name(), e.start_ns(), e.duration_ns()))
    out.sort(key=lambda t: t[1])
    return out, prof


def cupti_spans(g, reps=20, flush=True):
    """Per replay: (first kernel start -> last kernel end) in us, plus per-position median kernel durations."""
    def body():
        for _ in range(reps):
            if flush:
                flush_l2()
            g.replay()

    evs, _ = cupti_events(body)
    groups, cur = [], []
    for name, s0, d in evs:
        if "_lab_flush_kernel" in name:
            if cur:
                groups.append(cur)
            cur = []
        else:
            cur.append((name, s0, d))
    if cur:
        groups.append(cur)
    if not flush:  # no separators: split evenly
        k = len(evs) // max(1, reps)
        groups = [evs[i * k:(i + 1) * k] for i in range(reps)] if k else []
    spans = [(max(s + d for _, s, d in gr) - min(s for _, s, _ in gr)) / 1e3 for gr in groups if gr]
    kern = []
    if groups:
        nk = min(len(gr) for gr in groups)
        for i in range(nk):
            kern.append((groups[0][i][0], statistics.median(gr[i][2] for gr in groups) / 1e3))
    return spans, kern


def cupti_gaps(g, reps=20, flush=True):
    """Median gap (us) between consecutive kernels inside a replay (start_{i+1} - end_i), and median durations."""
    def body():
        for _ in range(reps):
            if flush:
                flush_l2()
            g.replay()

    evs, _ = cupti_events(body)
    groups, cur = [], []
    for name, s0, d in evs:
        if "_lab_flush_kernel" in name:
            if cur:
                groups.append(cur)
            cur = []
        else:
            cur.append((name, s0, d))
    if cur:
        groups.append(cur)
    gaps, durs, starts = [], [], []
    for gr in groups[1:]:  # skip first (warm)
        for i in range(1, len(gr)):
            gaps.append((gr[i][1] - (gr[i - 1][1] + gr[i - 1][2])) / 1e3)
        durs.extend(d / 1e3 for _, _, d in gr)
        starts.append((gr[-1][1] - gr[0][1]) / 1e3)
    md = lambda v: statistics.median(v) if v else None  # noqa: E731
    return dict(gap=md(gaps), dur=md(durs), first_to_last_start=md(starts), n=len(groups))


# ------------------------------------------------------------------------------------------------------------- info
def gpu_line():
    p = torch.cuda.get_device_properties(0)
    smem = getattr(p, "shared_memory_per_block_optin", None)
    l2 = getattr(p, "L2_cache_size", None)
    parts = [f"gpu={p.name.replace(' ', '_')}", f"cc={p.major}.{p.minor}", f"sms={p.multi_processor_count}",
             f"mem={p.total_memory / 2**30:.0f}GB"]
    if l2:
        parts.append(f"l2={l2 / 2**20:.0f}MB")
    if smem:
        parts.append(f"smem_optin={smem // 1024}KB")
    parts.append(f"torch={torch.__version__} cuda={torch.version.cuda}")
    if triton is not None:
        parts.append(f"triton={triton.__version__}")
    try:
        parts.append(f"driver={torch._C._cuda_getDriverVersion()}")
    except Exception:
        pass
    try:
        import pynvml
        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(torch.cuda.current_device())
        sm = pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_SM)
        smx = pynvml.nvmlDeviceGetMaxClockInfo(h, pynvml.NVML_CLOCK_SM)
        mem = pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_MEM)
        parts.append(f"clk_sm={sm}/{smx}MHz clk_mem={mem}MHz")
        parts.append(f"drv={pynvml.nvmlSystemGetDriverVersion()}")
    except Exception as e:
        parts.append(f"nvml=no({type(e).__name__})")
    return " ".join(parts)


def cupti_batch(graphs, reps=15, flush=True):
    """One profiler session over many graphs: [flush, replay] x reps per graph (flush=True required to split).
    Returns per graph dict(span=median first-start->last-end us, kern=[(name, median dur us)], n=groups,
    gap=median idle between consecutive kernels in a replay, dur=median kernel duration). One session = one
    pair of kineto 'USDT ... profiler_start/stop' lines on stderr, so prefer one batch per experiment."""
    def body():
        for g in graphs:
            for _ in range(reps):
                if flush:
                    flush_l2()
                g.replay()

    evs, _ = cupti_events(body)
    groups, cur, seen = [], [], False
    for name, s0, d in evs:
        if "_lab_flush_kernel" in name:
            if seen:
                groups.append(cur)
            cur, seen = [], True
        else:
            cur.append((name, s0, d))
    if seen:
        groups.append(cur)
    res = []
    for i in range(len(graphs)):
        gs = [gr for gr in groups[i * reps:(i + 1) * reps] if gr]
        if not gs:
            res.append(dict(span=None, kern=[], n=0))
            continue
        sp = [(max(s + d for _, s, d in gr) - min(s for _, s, _ in gr)) / 1e3 for gr in gs]
        nk = min(len(gr) for gr in gs)
        kern = [(gs[0][j][0], statistics.median(gr[j][2] for gr in gs) / 1e3) for j in range(nk)]
        gaps = [(gr[j][1] - gr[j - 1][1] - gr[j - 1][2]) / 1e3 for gr in gs[1:] for j in range(1, len(gr))]
        durs = [d / 1e3 for gr in gs[1:] for _, _, d in gr]
        res.append(dict(span=statistics.median(sp), kern=kern, n=len(gs),
                        gap=statistics.median(gaps) if gaps else None, dur=statistics.median(durs) if durs else None))
    return res
