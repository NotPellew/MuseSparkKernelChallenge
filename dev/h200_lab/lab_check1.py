# okc: problem=muse_prefill_layer
"""Starter: one decoder layer in plain PyTorch, correct but slow. Each request attends over
every position its page table can hold, with the rest masked out, and every local expert
runs on every token, kept by the token's routing weight (zero where it wasn't routed
there). The NVFP4 expert weights are expanded to BF16 on every call.

Implement kernel_fn, and prepare to repack the weights (called once, untimed)."""

from typing import TypedDict

import torch

from nvfp4 import dequantize


class Weights(TypedDict):
    qkv_gate: torch.Tensor            # bfloat16 [2304, 8192]: q 16x64, k 2x64, v 2x64, output gate 16x64
    o: torch.Tensor                   # bfloat16 [8192, 1024]
    attn_residual_gate: torch.Tensor  # bfloat16 [8192], the post-attention residual gate's weight
    pre_ffn_norm: torch.Tensor        # bfloat16 [8192] (applied as 1 + w)
    router: torch.Tensor              # float32 [256, 8192]
    router_bias: torch.Tensor         # float32 [256], added to the scores only to choose experts
    pooler: torch.Tensor              # bfloat16 [4096, 8192]
    pre_expert_norm: torch.Tensor     # bfloat16 [4096] (applied as 1 + w)
    w13: torch.Tensor                 # uint8 [32, 8192, 2048]: this GPU's experts, gate then up rows, packed E2M1
    w13_sf: torch.Tensor              # float8_e4m3fn [32, 8192, 256]
    w13_gs: torch.Tensor              # float32 [32]
    w2: torch.Tensor                  # uint8 [32, 4096, 2048]
    w2_sf: torch.Tensor               # float8_e4m3fn [32, 4096, 256]
    w2_gs: torch.Tensor               # float32 [32]
    post_expert_norm: torch.Tensor    # bfloat16 [4096] (applied as 1 + w, before normalizing)
    unpooler: torch.Tensor            # bfloat16 [8192, 4096]; up to 8 tokens only rows 0-1023 (this GPU's slice)
    post_ffn_norm: torch.Tensor       # bfloat16 [8192] (applied as 1 + w, before normalizing)
    ffn_residual_gate: torch.Tensor   # bfloat16 [8192]
    next_pre_attn_norm: torch.Tensor  # bfloat16 [8192], the next layer's input norm (applied as 1 + w)


class Config(TypedDict):
    batch: int            # B sequences
    q_len: int            # L: 1 for decode, 8 for a verify block (causal inside it); 200-16384 on muse_prefill_layer
    tokens: int           # T = B * L, request-major
    hidden: int           # 8192
    num_q_heads: int      # 16 per GPU under TP8
    num_kv_heads: int     # 2
    head_dim: int         # 64
    page_size: int        # 1 in the scored cases (as SGLang serves Muse on H200), 64 in some tests
    window: int           # 2048 on sliding-window layers (a token and the 2,047 before it); 0 = all
    rope_theta: float     # 500000 on sliding-window layers (interleaved RoPE); 0 = no RoPE
    qk_scale_factor: float
    sm_scale: float       # 1/8
    kv_scale: float       # the cache scales' value: 1 in the scored cases (SGLang leaves them unset)
    n_experts: int        # 256
    top_k: int            # 8
    local_experts: int    # 32: this GPU computes experts local_start .. local_start + 31


class Inputs(TypedDict):
    stream: torch.Tensor      # float32 [T, 8192], the residual stream
    attn_input: torch.Tensor  # bfloat16 [T, 8192], the normalized stream (the previous layer's boundary wrote it)
    k_cache: torch.Tensor     # float8_e4m3fn [pages, page_size, 2, 64], written in place
    v_cache: torch.Tensor     # float8_e4m3fn [pages, page_size, 2, 64], written in place
    positions: torch.Tensor   # int64 [T], each new token's position (seq_lens[b] + i)
    cache_loc: torch.Tensor   # int64 [T], each new token's flat cache row (page * page_size + offset)
    cache_seqlens: torch.Tensor  # int32 [B], seq_lens + L
    cu_seqlens_q: torch.Tensor   # int32 [B+1], 0, L, 2L, ...
    scheduler_metadata: torch.Tensor | None  # int32, FA3's tile schedule (get_scheduler_metadata) on
                                             # full-attention decode steps, else None
    k_scale: torch.Tensor     # float32 [], key = e4m3 * k_scale: 1 in the scored cases, 1/64 in some tests
    v_scale: torch.Tensor     # float32 []
    page_table: torch.Tensor  # int32 [B, max_pages], physical page of each logical page (-1 unused)
    seq_lens: torch.Tensor    # int32 [B], cached tokens per request; the block starts at this position
    local_start: torch.Tensor # int32 [1], this GPU's first expert (a multiple of 32; its weights are w13[0], ...)
    config: Config


HIDDEN = 8192
D_EXPERT = 4096
LOCAL_EXPERTS = 32
UNPOOL_SLICE = 1024
RMS_EPS = 1e-5
POST_NORM_EPS = 1e-8


def prepare(weights):
    """Called once, untimed, before any case."""
    return weights


def rms(x, eps=RMS_EPS):
    x = x.float()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


def gain(w):
    """Muse's norm weights are zero-centered: the scale is 1 + w."""
    return 1.0 + w.float()


def rope(x, pos, theta):
    """Interleaved: pairs (2i, 2i+1). x [T, heads, d], pos [T]."""
    d = x.shape[-1]
    inv_freq = 1.0 / (theta ** (torch.arange(0, d, 2, device=x.device).float() / d))
    ang = pos.float()[:, None, None] * inv_freq
    even, odd = x[..., 0::2], x[..., 1::2]
    return torch.stack([even * ang.cos() - odd * ang.sin(), even * ang.sin() + odd * ang.cos()], -1).flatten(-2)


def residual_coefficients(gate):
    w = gate.float() / 0.3
    beta = torch.sigmoid(w)
    return torch.sqrt(torch.clamp(torch.sigmoid(-w) * (1.0 + beta), min=1e-3)), beta


def post_expert_norm(y, w):
    """Scale by (1 + w), round to BF16, then RMSNorm."""
    return rms((y.float() * gain(w)).to(torch.bfloat16), POST_NORM_EPS)


def round_queries(q, factor):
    """The precision queries attend in: BF16 here (FA3 with an FP8 cache uses FP8)."""
    return (q * factor).to(torch.bfloat16)


def unpool(m, w):
    """Up to 8 tokens, this GPU's slice of the unpooler, then the all-gather as the
    identity (zeros in the other columns); above that, the whole unpooler."""
    if len(m) > 8:
        return (m @ w.T).float()
    return gather_unpooled(m @ w[:UNPOOL_SLICE].T)


def gather_unpooled(u):
    """The all-gather, as the identity: this GPU's slice in its columns, zeros elsewhere."""
    return torch.nn.functional.pad(u.float(), (0, HIDDEN - u.shape[1]))


def attention(data, x, weights):
    cfg = data["config"]
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d, page = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["page_size"]
    qkv = x @ weights["qkv_gate"].T
    q, k, v, g = qkv.split([hq * d, hkv * d, hkv * d, hq * d], dim=-1)
    pos = data["positions"]
    q = rms(q.view(-1, hq, d))
    k = rms(k.view(-1, hkv, d))
    if cfg["rope_theta"]:
        q, k = rope(q, pos, cfg["rope_theta"]), rope(k, pos, cfg["rope_theta"])
    q = round_queries(q, cfg["qk_scale_factor"])

    table = data["page_table"].long()
    slots = data["cache_loc"]
    k_cache = data["k_cache"].view(-1, hkv, d)
    v_cache = data["v_cache"].view(-1, hkv, d)
    k_scale, v_scale = data["k_scale"], data["v_scale"]
    k_cache[slots] = (k / k_scale).to(torch.float8_e4m3fn)
    v_cache[slots] = (v.view(-1, hkv, d).float() / v_scale).to(torch.float8_e4m3fn)

    # Every position a request's page table can hold; unused pages (-1) read page 0 and
    # are masked out with everything else past the token's own position.
    t = torch.arange(table.shape[1] * page, device=x.device)
    pos = pos.view(batch, length)
    q = q.view(batch, length, hkv, hq // hkv, d).float()
    out = torch.empty((batch, length, hq, d), device=x.device)
    for b in range(batch):
        rows = table[b].clamp(min=0)[t // page] * page + t % page
        keys = k_cache[rows].float() * k_scale  # [S, Hkv, d]
        vals = v_cache[rows].float() * v_scale
        for c in range(0, length, 512):  # queries in chunks, so long prefill blocks fit in memory
            j = slice(c, min(c + 512, length))
            visible = t[None, :] <= pos[b, j][:, None]  # [L, S]: causal, including the block's own tokens
            if cfg["window"]:
                visible &= t[None, :] > pos[b, j][:, None] - cfg["window"]
            att = torch.einsum("lkgd,skd->lkgs", q[b, j], keys) * cfg["sm_scale"]
            att = att.masked_fill(~visible[:, None, None, :], float("-inf")).softmax(-1)
            out[b, j] = torch.einsum("lkgs,skd->lkgd", att, vals).reshape(-1, hq, d)
    return (rms(out).reshape(-1, hq * d) * torch.sigmoid(g.float())).to(torch.bfloat16)


def route(h, weights, top_k):
    """Sigmoid scores; the bias only chooses; the chosen scores are renormalized."""
    scores = torch.sigmoid((h.float() @ weights["router"].T) * 0.1767766952966369)
    ids = (scores + weights["router_bias"]).topk(top_k, dim=-1).indices
    picked = scores.gather(1, ids)
    return ids, picked / (picked.sum(-1, keepdim=True) + 1e-15)


def experts(x, ids, topk_weights, weights):
    """Every local expert on every token, each token's output kept by its routing weight
    for that expert (zero unless it is among the token's top 8)."""
    out = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
    for e in range(LOCAL_EXPERTS):
        g = (topk_weights * (ids == e)).sum(-1)
        w13 = dequantize(weights["w13"][e], weights["w13_sf"][e], weights["w13_gs"][e]).to(torch.bfloat16)
        h = x @ w13.T
        inter = torch.nn.functional.silu(h[:, :D_EXPERT]) * h[:, D_EXPERT:]
        w2 = dequantize(weights["w2"][e], weights["w2_sf"][e], weights["w2_gs"][e]).to(torch.bfloat16)
        out += g[:, None] * post_expert_norm(inter @ w2.T, weights["post_expert_norm"])
    return out.to(torch.bfloat16)


def kernel_fn(data: Inputs, weights: Weights):
    """Returns (next layer's attention input bfloat16 [T, 8192], residual stream float32
    [T, 8192], experts per token int32 [T, 8])."""
    cfg = data["config"]
    a = attention(data, data["attn_input"], weights) @ weights["o"].T
    alpha, beta = residual_coefficients(weights["attn_residual_gate"])
    stream = alpha * data["stream"] + beta * rms(a, POST_NORM_EPS)
    h = (rms(stream) * gain(weights["pre_ffn_norm"])).to(torch.bfloat16)
    ids, topk_weights = route(h, weights, cfg["top_k"])
    p = (rms(h @ weights["pooler"].T) * gain(weights["pre_expert_norm"])).to(torch.bfloat16)
    local = (ids - data["local_start"]) % 256  # this GPU's experts as 0-31
    f = unpool(experts(p, local, topk_weights, weights), weights["unpooler"]) * gain(weights["post_ffn_norm"])
    alpha, beta = residual_coefficients(weights["ffn_residual_gate"])
    stream = alpha * stream + beta * rms(f, POST_NORM_EPS)
    hidden = (rms(stream) * gain(weights["next_pre_attn_norm"])).to(torch.bfloat16)
    return hidden, stream, ids.to(torch.int32)


def _h200lab_mod_labutil(_H200LAB_NS):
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
    return dict(locals())


def _h200lab_mod_lab(_H200LAB_NS):
    """H200 lab runner (measurement only).

run(modules, budget_s, max_chars, only=None, allow_risky=True)
  modules: objects (modules or namespaces) with EXPERIMENTS = [dict(name, fn, est_s, risky, doc), ...]
  Runs safe experiments in module order, then risky ones last; skips any whose est_s exceeds the time left;
  catches exceptions; synchronizes after each (a failed sync = sticky CUDA error -> stop); frees memory;
  prints one header line, then one line per result prefixed "LAB <name> ", capped at max_chars in total.

Standalone (local): python run_local.py exp_env.py exp_launch.py --budget 100 [--only a,b] [--no-risky]
"""
    import gc
    import importlib
    import time

    import torch

    LU = _H200LAB_NS["labutil"]


    def _out(state, line):
        if state["chars"] + len(line) + 1 > state["max_chars"]:
            if not state["trunc"]:
                state["trunc"] = True
                print("LAB runner TRUNC max_chars reached", flush=True)
            return
        state["chars"] += len(line) + 1
        print(line, flush=True)


    def _lib_line():
        parts = []
        for mod in ("flashinfer", "deep_gemm", "sgl_kernel", "hpc", "sglang", "cuda.bindings", "pynvml", "cutlass",
                    "cupti"):
            try:
                m = importlib.import_module(mod)
                v = getattr(m, "__version__", None) or getattr(m, "VERSION", None) or "y"
                parts.append(f"{mod}={str(v)[:24]}")
            except Exception:
                parts.append(f"{mod}=no")
        return " ".join(parts)


    def run(modules, budget_s=200.0, max_chars=12000, only=None, allow_risky=True, header=True):
        t_start = time.time()
        state = dict(chars=0, max_chars=int(max_chars), trunc=False)
        LU.set_deadline(t_start + budget_s)
        if isinstance(only, str):
            only = [s for s in only.split(",") if s]
        exps = []
        for m in modules:
            for e in getattr(m, "EXPERIMENTS", []):
                if only and e["name"] not in only:
                    continue
                if e.get("risky") and not allow_risky:
                    continue
                exps.append(e)
        exps = [e for e in exps if not e.get("risky")] + [e for e in exps if e.get("risky")]
        if header:
            try:
                _out(state, "LAB hdr " + LU.gpu_line())
                _out(state, "LAB hdr libs " + _lib_line() + f" budget={budget_s:.0f}s n={len(exps)}")
            except Exception as ex:
                _out(state, f"LAB hdr ERR {type(ex).__name__}: {str(ex)[:160]}")
        for e in exps:
            name = e["name"]
            left = t_start + budget_s - time.time()
            est = float(e.get("est_s", 10.0))
            if est > left:
                _out(state, f"LAB {name} SKIP budget est={est:.0f}s left={left:.0f}s")
                continue

            def emitter(line, _n=name):
                _out(state, f"LAB {_n} {line}")

            LU._S["emit"] = emitter
            t0 = time.time()
            try:
                lines = e["fn"](left) or []
                for ln in lines:
                    emitter(ln)
            except Exception as ex:
                msg = str(ex).replace("\n", " | ")[:240]
                emitter(f"ERR {type(ex).__name__}: {msg}")
            LU._S["emit"] = None
            sticky = False
            try:
                torch.cuda.synchronize()
            except Exception as ex:
                sticky = True
                _out(state, f"LAB {name} STICKY {type(ex).__name__}: {str(ex)[:160]}")
            gc.collect()
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
            _out(state, f"LAB {name} done {time.time() - t0:.1f}s")
            if sticky:
                _out(state, "LAB runner STOP after sticky error")
                break
        try:
            LU.cleanup()
        except Exception:
            pass
        _out(state, f"LAB runner total {time.time() - t_start:.1f}s chars={state['chars']}")
        return state
    return dict(locals())


def _h200lab_mod_exp_env(_H200LAB_NS):
    """Probe (a): environment, libraries, and whether hardware counters are reachable in-process."""
    import glob
    import os
    import time

    import torch

    LU = _H200LAB_NS["labutil"]


    def _try(f):
        try:
            return f()
        except Exception as e:
            return f"no({type(e).__name__}:{str(e)[:60]})"


    def _libs():
        out = []
        # flashinfer, incl. the bf16 GEMM entry points
        try:
            import flashinfer
            fi = [f"flashinfer={getattr(flashinfer, '__version__', '?')}"]
            names = []
            for n in ("mm_bf16", "tinygemm_bf16", "bmm_bf16", "mm_fp8", "gemm"):
                if hasattr(flashinfer, n):
                    names.append(n)
            try:
                import flashinfer.gemm as fg
                extra = sorted(n for n in dir(fg) if "bf16" in n.lower() or "tinygemm" in n.lower())
                names.append("gemm:" + "|".join(extra[:12]))
            except Exception as e:
                names.append(f"gemm:no({type(e).__name__})")
            out.append(" ".join(fi + names))
        except Exception as e:
            out.append(f"flashinfer=no({type(e).__name__})")
        try:
            import deep_gemm
            fns = sorted(n for n in dir(deep_gemm) if not n.startswith("_"))
            out.append(f"deep_gemm={getattr(deep_gemm, '__version__', '?')} n={len(fns)} " + "|".join(
                n for n in fns if "bf16" in n or "gemm" in n)[:300])
        except Exception as e:
            out.append(f"deep_gemm=no({type(e).__name__}:{str(e)[:60]})")
        try:
            import sgl_kernel
            fns = sorted(n for n in dir(sgl_kernel) if not n.startswith("_"))
            out.append(f"sgl_kernel={getattr(sgl_kernel, '__version__', '?')} n={len(fns)}")
        except Exception as e:
            out.append(f"sgl_kernel=no({type(e).__name__}:{str(e)[:60]})")
        try:
            import hpc
            fns = sorted(n for n in dir(hpc) if not n.startswith("_"))
            out.append(f"hpc={getattr(hpc, '__version__', '?')} " + "|".join(fns)[:300])
        except Exception as e:
            out.append(f"hpc=no({type(e).__name__}:{str(e)[:60]})")
        try:
            import sglang
            out.append(f"sglang={getattr(sglang, '__version__', '?')}")
        except Exception as e:
            out.append(f"sglang=no({type(e).__name__})")
        try:
            from cuda import bindings as cb
            out.append(f"cuda.bindings={getattr(cb, '__version__', '?')}")
        except Exception as e:
            out.append(f"cuda.bindings=no({type(e).__name__})")
        try:
            import cuda.core as cc  # noqa: F401
            out.append(f"cuda.core={getattr(cc, '__version__', '?')}")
        except Exception as e:
            out.append(f"cuda.core=no({type(e).__name__})")
        try:
            import pynvml
            out.append(f"pynvml={getattr(pynvml, '__version__', 'y')}")
        except Exception as e:
            out.append(f"pynvml=no({type(e).__name__})")
        try:
            import cutlass
            sub = []
            try:
                import cutlass.cute  # noqa: F401
                sub.append("cute")
            except Exception as e:
                sub.append(f"cute=no({type(e).__name__})")
            out.append(f"cutlass_dsl={getattr(cutlass, '__version__', '?')} {' '.join(sub)}")
        except Exception as e:
            out.append(f"cutlass_dsl=no({type(e).__name__})")
        try:
            import cupti
            out.append(f"cupti_python={getattr(cupti, '__version__', '?')} " + "|".join(
                n for n in dir(cupti) if not n.startswith("_"))[:200])
        except Exception as e:
            out.append(f"cupti_python=no({type(e).__name__})")
        try:
            import tilelang
            out.append(f"tilelang={getattr(tilelang, '__version__', '?')}")
        except Exception as e:
            out.append(f"tilelang=no({type(e).__name__})")
        try:
            import triton.language.extra.cuda as tlc
            out.append("triton_gdc=" + ("y" if hasattr(tlc, "gdc_wait") else "n"))
        except Exception as e:
            out.append(f"triton_gdc=no({type(e).__name__})")
        out.append("torch_ops: " + " ".join(f"{n}={'y' if hasattr(torch, n) else 'n'}" for n in (
            "_grouped_mm", "_scaled_mm", "_scaled_grouped_mm")))
        try:
            from torch.utils import cpp_extension as ce
            ch = ce.CUDA_HOME
            out.append(f"cuda_home={ch} nvcc={'y' if ch and os.path.exists(os.path.join(ch, 'bin', 'nvcc')) else 'n'}")
        except Exception as e:
            out.append(f"cpp_extension=no({type(e).__name__})")
        return out


    def exp_libs(budget):
        return _libs()


    def _gpu_attrs():
        out = []
        p = torch.cuda.get_device_properties(0)
        fields = []
        for n in ("multi_processor_count", "L2_cache_size", "shared_memory_per_block_optin",
                  "shared_memory_per_multiprocessor", "regs_per_multiprocessor", "max_threads_per_multi_processor",
                  "warp_size", "total_memory"):
            if hasattr(p, n):
                fields.append(f"{n}={getattr(p, n)}")
        out.append("props " + " ".join(fields))
        try:
            from cuda.bindings import runtime as rt
            A = rt.cudaDeviceAttr
            want = [("clk_khz", "cudaDevAttrClockRate"), ("memclk_khz", "cudaDevAttrMemoryClockRate"),
                    ("bus_bits", "cudaDevAttrGlobalMemoryBusWidth"), ("l2", "cudaDevAttrL2CacheSize"),
                    ("persist_l2_max", "cudaDevAttrMaxPersistingL2CacheSize"),
                    ("smem_sm", "cudaDevAttrMaxSharedMemoryPerMultiprocessor"),
                    ("blocks_sm", "cudaDevAttrMaxBlocksPerMultiprocessor"),
                    ("cluster_launch", "cudaDevAttrClusterLaunch"),
                    ("concurrent_kernels", "cudaDevAttrConcurrentKernels"),
                    ("async_engines", "cudaDevAttrAsyncEngineCount"),
                    ("ecc", "cudaDevAttrEccEnabled"),
                    ("mem_pools", "cudaDevAttrMemoryPoolsSupported")]
            vals = []
            for k, a in want:
                try:
                    err, v = rt.cudaDeviceGetAttribute(getattr(A, a), torch.cuda.current_device())
                    vals.append(f"{k}={v}")
                except Exception:
                    vals.append(f"{k}=?")
            out.append("attrs " + " ".join(vals))
        except Exception as e:
            out.append(f"attrs no({type(e).__name__}:{str(e)[:60]})")
        try:
            import pynvml
            pynvml.nvmlInit()
            h = pynvml.nvmlDeviceGetHandleByIndex(torch.cuda.current_device())
            g = lambda f, *a: _try(lambda: f(h, *a))  # noqa: E731
            C = pynvml
            out.append("nvml " + " ".join([
                f"sm={g(C.nvmlDeviceGetClockInfo, C.NVML_CLOCK_SM)}",
                f"sm_max={g(C.nvmlDeviceGetMaxClockInfo, C.NVML_CLOCK_SM)}",
                f"mem={g(C.nvmlDeviceGetClockInfo, C.NVML_CLOCK_MEM)}",
                f"mem_max={g(C.nvmlDeviceGetMaxClockInfo, C.NVML_CLOCK_MEM)}",
                f"app_sm={g(C.nvmlDeviceGetApplicationsClock, C.NVML_CLOCK_SM)}",
                f"power_lim={g(C.nvmlDeviceGetEnforcedPowerLimit)}",
                f"temp={g(C.nvmlDeviceGetTemperature, C.NVML_TEMPERATURE_GPU)}",
                f"pstate={g(C.nvmlDeviceGetPerformanceState)}",
                f"throttle=0x{_try(lambda: '%x' % C.nvmlDeviceGetCurrentClocksEventReasons(h))}",
                f"persist={g(C.nvmlDeviceGetPersistenceMode)}",
                f"mig={_try(lambda: C.nvmlDeviceGetMigMode(h)[0])}",
                f"cc_mode={_try(lambda: C.nvmlSystemGetConfComputeState().ccFeature)}",
                f"drv={_try(lambda: C.nvmlSystemGetDriverVersion())}",
            ]))
        except Exception as e:
            out.append(f"nvml no({type(e).__name__}:{str(e)[:60]})")
        return out


    def exp_gpu(budget):
        return _gpu_attrs()


    def _counters_env():
        out = []
        # driver policy: RmProfilingAdminOnly=1 means only admin (CAP_SYS_ADMIN) may read perf counters
        try:
            with open("/proc/driver/nvidia/params") as f:
                prm = [ln.strip() for ln in f if "Profiling" in ln]
            out.append("drv_params " + " ".join(p.replace(" ", "") for p in prm))
        except Exception as e:
            out.append(f"drv_params no({type(e).__name__})")
        try:
            cap = "?"
            with open("/proc/self/status") as f:
                for ln in f:
                    if ln.startswith("CapEff"):
                        cap = ln.split()[1]
            ce = int(cap, 16) if cap != "?" else 0
            out.append(f"euid={os.geteuid()} CapEff={cap} cap_sys_admin={(ce >> 21) & 1} cap_perfmon={(ce >> 38) & 1}")
        except Exception as e:
            out.append(f"caps no({type(e).__name__})")
        # where libcupti / nvperf / headers live (a load_inline CUPTI range-profiler probe needs them)
        try:
            roots = [os.path.dirname(torch.__file__) + "/../nvidia", "/usr/local/cuda", "/usr/local/cuda/extras/CUPTI"]
            hits = []
            for r in roots:
                for pat in ("**/libcupti.so*", "**/libnvperf_host.so*", "**/cupti_range_profiler.h",
                            "**/cupti_profiler_host.h", "**/cupti_pmsampling.h"):
                    hits += glob.glob(os.path.join(r, pat), recursive=True)
            hits = sorted(set(os.path.realpath(h) for h in hits))
            out.append("cupti_files " + " ".join(h.replace("/usr/local/lib/python3", "PY3")[-90:] for h in hits[:10]))
        except Exception as e:
            out.append(f"cupti_files no({type(e).__name__})")
        # torch.profiler counters: torch>=2.13 marks profiler_metrics as deprecated/ignored; verify on the judge
        try:
            from torch._C._profiler import _ExperimentalConfig
            doc = _ExperimentalConfig.__init__.__doc__ or ""
            dep = "DEPRECATED" in doc.split("profiler_metrics")[-1][:60] if "profiler_metrics" in doc else "absent"
            x = torch.empty(64 << 20, dtype=torch.uint8, device="cuda")
            cfg = _ExperimentalConfig(profiler_metrics=["dram__bytes_read.sum", "sm__warps_active.avg.pct_of_peak"],
                                      profiler_measure_per_kernel=True)
            from torch.profiler import ProfilerActivity, profile
            t0 = time.time()
            with profile(activities=[ProfilerActivity.CUDA], experimental_config=cfg) as prof:
                x.sum(dtype=torch.int64)
                torch.cuda.synchronize()
            evs = list(prof.profiler.kineto_results.events())
            kinds = sorted(set(str(e.device_type()).split(".")[-1] + ":" + e.name()[:28] for e in evs))[:6]
            path = "/tmp/_h200lab_trace.json"
            prof.export_chrome_trace(path)
            with open(path) as f:
                txt = f.read()
            os.remove(path)
            has = [k for k in ("cuda_profiler_range", "dram__bytes_read", "sm__warps_active") if k in txt]
            out.append(f"torch_metrics deprecated={dep} trace_has={has or 'none'} n_ev={len(evs)} "
                       f"{time.time() - t0:.1f}s kinds={kinds}")
            del x
        except Exception as e:
            out.append(f"torch_metrics ERR {type(e).__name__}: {str(e)[:120]}")
        return out


    def exp_counters(budget):
        return _counters_env()


    EXPERIMENTS = [
        dict(name="env_libs", fn=exp_libs, est_s=8, risky=False, doc="library versions / availability"),
        dict(name="env_gpu", fn=exp_gpu, est_s=2, risky=False, doc="device attributes, clocks (nvml)"),
        dict(name="env_counters", fn=exp_counters, est_s=8, risky=False,
             doc="perf-counter policy (RmProfilingAdminOnly, caps), CUPTI files, torch.profiler metrics"),
    ]
    return dict(locals())


def _h200lab_mod_exp_launch(_H200LAB_NS):
    """Probe (b): launch / graph overheads under judge-like timing (cold L2, CUDA graph replay).

Lines: ev = event-timed replay after a 512 MB flush (median us); net = ev - empty-graph ev; span = CUPTI first kernel
start -> last kernel end; gap = CUPTI median idle between consecutive kernels in one replay.
"""
    import statistics
    import time

    import torch
    import triton
    import triton.language as tl

    LU = _H200LAB_NS["labutil"]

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
    return dict(locals())


def _h200lab_mod_exp_dram(_H200LAB_NS):
    """Probe (d): DRAM read bandwidth under a cold L2 (Triton streaming-read kernels).

TB/s = bytes / CUPTI kernel duration (no launch overhead); evTB/s uses the judge-like event time minus the empty
graph. Knobs: grid (CTAs; persistent grid-stride loop), BLOCK (int32 elements per tile), U (tiles issued back to
back per loop iteration = bytes in flight per CTA = 4*BLOCK*U), warps.
"""
    import torch
    import triton
    import triton.language as tl

    LU = _H200LAB_NS["labutil"]


    @triton.jit
    def _k_read(x_ptr, out_ptr, n, BLOCK: tl.constexpr, U: tl.constexpr):
        pid = tl.program_id(0)
        npg = tl.num_programs(0)
        acc = tl.zeros([BLOCK], dtype=tl.int32)
        step = npg * BLOCK * U
        for start in range(pid * BLOCK * U, n, step):
            for u in tl.static_range(U):
                offs = start + u * BLOCK + tl.arange(0, BLOCK)
                acc += tl.load(x_ptr + offs, mask=offs < n, other=0)
        tl.store(out_ptr + pid, tl.sum(acc, axis=0))


    @triton.jit
    def _k_read_nomask(x_ptr, out_ptr, n, BLOCK: tl.constexpr, U: tl.constexpr):
        """Same, but n must be a multiple of BLOCK*U*grid (no masks: pure vector loads)."""
        pid = tl.program_id(0)
        npg = tl.num_programs(0)
        acc = tl.zeros([BLOCK], dtype=tl.int32)
        step = npg * BLOCK * U
        for start in range(pid * BLOCK * U, n, step):
            for u in tl.static_range(U):
                offs = start + u * BLOCK + tl.arange(0, BLOCK)
                acc += tl.load(x_ptr + offs)
        tl.store(out_ptr + pid, tl.sum(acc, axis=0))


    @triton.jit
    def _k_read_oneshot(x_ptr, out_ptr, BLOCK: tl.constexpr):
        """Classic elementwise launch: one tile per CTA, grid = n / BLOCK."""
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        v = tl.load(x_ptr + offs)
        tl.store(out_ptr + pid, tl.sum(v, axis=0))


    def _tbps(nbytes, us):
        return None if not us or us <= 0 else nbytes / (us * 1e-6) / 1e12


    def exp_dram_grid(budget):
        """256 MB read: grid x bytes-in-flight per CTA (BLOCK x U) x warps."""
        out = []
        sms = torch.cuda.get_device_properties(0).multi_processor_count
        nbytes = 256 << 20
        n = nbytes // 4
        x = torch.ones(n, dtype=torch.int32, device="cuda")
        sink = torch.zeros(1 << 16, dtype=torch.int32, device="cuda")
        configs = []
        for blk, U, w in ((1024, 1, 4), (1024, 4, 4), (2048, 2, 8), (4096, 1, 8), (4096, 4, 8), (8192, 2, 8)):
            for mult in (0.5, 1, 2, 4, 8):
                configs.append((int(sms * mult), blk, U, w))
        graphs, keys = [], []
        for grid, blk, U, w in configs:
            nm = n % (grid * blk * U) == 0
            k = _k_read_nomask if nm else _k_read
            graphs.append(LU.capture(lambda k=k, grid=grid, blk=blk, U=U, w=w: k[(grid,)](x, sink, n, BLOCK=blk, U=U,
                                                                                        num_warps=w)))
            keys.append((grid, blk, U, w))
        # oneshot (non-persistent) launches
        for blk, w in ((1024, 4), (4096, 8), (16384, 8)):
            grid = n // blk
            s2 = torch.zeros(grid, dtype=torch.int32, device="cuda")
            graphs.append(LU.capture(lambda blk=blk, w=w, grid=grid, s2=s2: _k_read_oneshot[(grid,)](x, s2, BLOCK=blk,
                                                                                                  num_warps=w)))
            keys.append(("oneshot", blk, 1, w))
        res = LU.cupti_batch(graphs, reps=10)
        rows = {}
        for key, r in zip(keys, res):
            rows.setdefault(key[1:], []).append((key[0], _tbps(nbytes, r["span"])))
        for (blk, U, w), vals in rows.items():
            inflight = 4 * blk * U
            out.append(f"256MB blk={blk} U={U} w={w} inflight/CTA={inflight >> 10}KB TB/s by grid: " +
                       " ".join(f"{g}:{LU.f1(t)}" for g, t in vals))
        # judge-like event view for two representative configs
        for i in (keys.index((sms, 4096, 4, 8)), keys.index((2 * sms, 2048, 2, 8))):
            r = LU.time_graph(graphs[i], reps=20)
            net = r["med"] - LU.empty_us()
            out.append(f"ev {keys[i]} ev={LU.f1(r['med'])}us net={LU.f1(net)}us evTB/s={LU.f1(_tbps(nbytes, net))}")
        del graphs, x
        return out


    def exp_dram_size(budget):
        """TB/s vs total bytes (4..512 MB) for a few grids, cold L2; plus the warm (L2-resident) case for small sizes."""
        out = []
        sms = torch.cuda.get_device_properties(0).multi_processor_count
        xs = torch.ones((512 << 20) // 4, dtype=torch.int32, device="cuda")
        sink = torch.zeros(1 << 16, dtype=torch.int32, device="cuda")
        sizes = [4, 8, 16, 32, 64, 128, 256, 512]
        cfgs = [(sms, 4096, 4, 8), (2 * sms, 2048, 2, 8), (4 * sms, 1024, 4, 4), (8 * sms, 1024, 1, 4)]
        graphs = []
        for grid, blk, U, w in cfgs:
            for mb in sizes:
                n = (mb << 20) // 4
                x = xs[:n]
                k = _k_read_nomask if n % (grid * blk * U) == 0 else _k_read
                graphs.append(LU.capture(lambda k=k, x=x, n=n, grid=grid, blk=blk, U=U, w=w: k[(grid,)](
                    x, sink, n, BLOCK=blk, U=U, num_warps=w)))
        cold = LU.cupti_batch(graphs, reps=8, flush=True)
        for i, (grid, blk, U, w) in enumerate(cfgs):
            rs = cold[i * len(sizes):(i + 1) * len(sizes)]
            out.append(f"grid={grid} blk={blk} U={U} w={w} cold [MB:TB/s]: " + " ".join(
                f"{mb}:{LU.f1(_tbps(mb << 20, r['span']))}" for mb, r in zip(sizes, rs)))
            out.append(f"grid={grid} cold us: " + " ".join(f"{mb}:{LU.f1(r['span'])}" for mb, r in zip(sizes, rs)))
        del graphs
        # warm L2 (no flush): one profiler session, per-kernel durations (sizes that fit L2)
        grid, blk, U, w = cfgs[1]
        wsz = (2, 4, 8, 16, 32)
        gs = []
        for mb in wsz:
            n = (mb << 20) // 4
            x = xs[:n]
            gs.append(LU.capture(lambda x=x, n=n: _k_read_nomask[(grid,)](x, sink, n, BLOCK=blk, U=U, num_warps=w)))

        def body():
            for g in gs:
                for _ in range(12):
                    g.replay()

        evs, _ = LU.cupti_events(body)
        evs = [e for e in evs if "_k_read" in e[0]]
        vals = []
        for i, mb in enumerate(wsz):
            d = sorted(e[2] for e in evs[i * 12 + 2:(i + 1) * 12])
            med = d[len(d) // 2] / 1e3 if d else None
            vals.append(f"{mb}:{LU.f1(_tbps(mb << 20, med))}")
        out.append(f"warm-L2 grid={grid} [MB:TB/s]: " + " ".join(vals))
        del gs, xs
        return out


    def exp_copy(budget):
        """Reference points: torch copy_ (read+write) and bf16 sum, 256 MB, cold."""
        out = []
        a = torch.empty((256 << 20) // 2, dtype=torch.bfloat16, device="cuda").normal_()
        b = torch.empty_like(a)
        g1 = LU.capture(lambda: b.copy_(a))
        g2 = LU.capture(lambda: a.sum(dtype=torch.float32))
        r = LU.cupti_batch([g1, g2], reps=8)
        out.append(f"torch copy_ 256MB->256MB span={LU.f1(r[0]['span'])}us -> {LU.f1(_tbps(512 << 20, r[0]['span']))} "
                   f"TB/s (r+w) | bf16 sum 256MB span={LU.f1(r[1]['span'])}us -> {LU.f1(_tbps(256 << 20, r[1]['span']))} TB/s")
        del a, b, g1, g2
        return out


    EXPERIMENTS = [
        dict(name="dram_grid", fn=exp_dram_grid, est_s=25, risky=False,
             doc="256MB cold read: TB/s by grid x bytes in flight per CTA"),
        dict(name="dram_size", fn=exp_dram_size, est_s=25, risky=False,
             doc="cold TB/s vs total bytes 4..512MB for 4 configs; warm-L2 BW"),
        dict(name="dram_copy", fn=exp_copy, est_s=5, risky=False, doc="torch copy_/sum reference BW"),
    ]
    return dict(locals())


# ===================== H200 LAB (generated by dev/h200_lab/embed.py; measurement only, synthetic data) =====================
import time as _h200lab_time
import types as _h200lab_types

_H200LAB_CFG = {'budget': 150.0, 'max_chars': 12000, 'only': None, 'risky': False, 'prepare_limit': 300.0}
try:
    _H200LAB_HOST_PREPARE = prepare
except NameError:
    _H200LAB_HOST_PREPARE = None
_H200LAB_DONE = []


def _h200lab_run(host_s):
    t0 = _h200lab_time.time()
    ns = {}
    ns["labutil"] = _h200lab_types.SimpleNamespace(**_h200lab_mod_labutil(ns))
    ns["lab"] = _h200lab_types.SimpleNamespace(**_h200lab_mod_lab(ns))
    mods = []
    for key, fn in (('exp_env', _h200lab_mod_exp_env), ('exp_launch', _h200lab_mod_exp_launch), ('exp_dram', _h200lab_mod_exp_dram), ):
        try:
            mods.append(_h200lab_types.SimpleNamespace(**fn(ns)))
        except Exception as e:
            print(f"LAB {key} LOADERR {type(e).__name__}: {str(e)[:200]}", flush=True)
    cfg = _H200LAB_CFG
    budget = min(cfg["budget"], cfg["prepare_limit"] - 20.0 - host_s - (_h200lab_time.time() - t0))
    print(f"LAB hdr host_prepare={host_s:.1f}s lab_budget={budget:.0f}s", flush=True)
    if budget > 5:
        ns["lab"].run(mods, budget, cfg["max_chars"], cfg["only"], allow_risky=cfg["risky"])


def prepare(weights):
    t0 = _h200lab_time.time()
    out = _H200LAB_HOST_PREPARE(weights) if _H200LAB_HOST_PREPARE is not None else weights
    if not _H200LAB_DONE:
        _H200LAB_DONE.append(1)
        try:
            _h200lab_run(_h200lab_time.time() - t0)
        except Exception as e:
            print(f"LAB runner ERR {type(e).__name__}: {str(e)[:200]}", flush=True)
    return out
