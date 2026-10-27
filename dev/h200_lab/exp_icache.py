"""Probe (c): instruction-fetch cost. Does a kernel with very large SASS pay us of icache misses on a cold L2?

Kernels: `big` = NOPS FMAs fully unrolled (straight-line code, ~16 B/instr), `loop` = the same FMA count in a
runtime loop (compact code). Graph [k, k]: CUPTI duration of the 1st launch (cold code: L2 flushed) vs the 2nd
(code now in L2 / L1.5). Lines report per-kernel us and the cold-minus-warm delta.
"""
import time

import torch
import triton
import triton.language as tl

import labutil as LU


@triton.jit
def _k_big(x_ptr, NOPS: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    a = tl.load(x_ptr + offs)
    b = a + 1.0
    for i in tl.static_range(NOPS // 2):
        a = a * (1.0 + i * 1e-7) + (i * 1e-6 + 1e-3)
        b = b * (1.0 - i * 1e-7) + (i * 2e-6 + 1e-3)
    tl.store(x_ptr + offs, a + b)


@triton.jit
def _k_loop(x_ptr, n_outer, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    a = tl.load(x_ptr + offs)
    b = a + 1.0
    c = 1.0 + pid * 1e-9
    for _ in range(n_outer):
        for i in tl.static_range(16):
            a = a * (c + i * 1e-7) + (i * 1e-6 + 1e-3)
            b = b * (c - i * 1e-7) + (i * 2e-6 + 1e-3)
    tl.store(x_ptr + offs, a + b)


def _size(ck):
    """Bytes of SASS: size of the kernel's .text.* section in the cubin (ELF64), else the cubin size."""
    try:
        import struct
        b = ck.asm["cubin"]
        shoff, = struct.unpack_from("<Q", b, 0x28)
        shentsize, shnum, shstrndx = struct.unpack_from("<HHH", b, 0x3A)
        secs = [struct.unpack_from("<IIQQQQIIQQ", b, shoff + i * shentsize) for i in range(shnum)]
        stroff = secs[shstrndx][4]
        tot = 0
        for sh in secs:
            nm = b[stroff + sh[0]:b.index(b"\0", stroff + sh[0])].decode()
            if nm.startswith(".text."):
                tot += sh[5]
        return tot or len(b)
    except Exception:
        try:
            return len(ck.asm["cubin"])
        except Exception:
            return None


def exp_icache(budget):
    out = []
    t_end = time.time() + min(budget, 120) - 5
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    BLOCK = 128
    x = torch.ones(8 * sms * BLOCK, device="cuda")
    for nops in (1024, 4096, 8192):
        if time.time() > t_end:
            out.append(f"nops={nops} SKIP budget")
            break
        t0 = time.time()
        ck = _k_big[(1,)](x, NOPS=nops, BLOCK=BLOCK, num_warps=4)
        torch.cuda.synchronize()
        tc = time.time() - t0
        ckl = _k_loop[(1,)](x, nops // 32, BLOCK=BLOCK, num_warps=4)
        torch.cuda.synchronize()
        cub, cubl = _size(ck), _size(ckl)
        graphs, keys = [], []
        for grid in (1, sms, 4 * sms):
            for kind in ("big", "loop"):
                if kind == "big":
                    f = lambda grid=grid: [_k_big[(grid,)](x, NOPS=nops, BLOCK=BLOCK, num_warps=4) for _ in range(2)]
                else:
                    f = lambda grid=grid: [_k_loop[(grid,)](x, nops // 32, BLOCK=BLOCK, num_warps=4)
                                           for _ in range(2)]
                graphs.append(LU.capture(f))
                keys.append((grid, kind))
        res = LU.cupti_batch(graphs, reps=10, flush=True)
        parts = []
        for (grid, kind), r in zip(keys, res):
            k = r["kern"]
            if len(k) >= 2:
                parts.append(f"{kind}@g{grid}:{LU.f1(k[0][1])}/{LU.f1(k[1][1])}(d={LU.f1(k[0][1] - k[1][1])})")
        out.append(f"nops={nops} compile={tc:.1f}s sass={cub}/{cubl}B 1st/2nd us: " + " ".join(parts))
        del graphs
    del x
    return out


EXPERIMENTS = [
    dict(name="icache", fn=exp_icache, est_s=60, risky=False,
         doc="straight-line 1k/4k/16k-FMA kernel vs loop: cold-code 1st launch vs 2nd launch in one graph"),
]
