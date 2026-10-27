"""Probe (d): DRAM read bandwidth under a cold L2 (Triton streaming-read kernels).

TB/s = bytes / CUPTI kernel duration (no launch overhead); evTB/s uses the judge-like event time minus the empty
graph. Knobs: grid (CTAs; persistent grid-stride loop), BLOCK (int32 elements per tile), U (tiles issued back to
back per loop iteration = bytes in flight per CTA = 4*BLOCK*U), warps.
"""
import torch
import triton
import triton.language as tl

import labutil as LU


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
