# okc: problem=muse_bf16_proj
"""Skinny swap-AB split-K Triton GEMM (+ router hi/lo dual-dot), per-shape dispatch.

x[m,k] @ W[n,k].T for small m: W rows are the MMA's M side, x^T (m padded to 16/32/64/128) the N side.
K is split (unevenly, so the grid can match the SM count) over `split` programs. Reduction: either the
last-arriving program sums FP32 partials from a workspace (deterministic, self-resetting counters), or,
for FP32 outputs, atomic adds into a zeroed output.

TUNE mode (check runs only): prepare() times candidates per (layer, m-bucket) on synthetic inputs like
the judge does (CUDA-graph replay, cold L2), prints the table and uses the winners.
"""
from __future__ import annotations

import time
from typing import Any, TypedDict

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

try:
    import hpc as _hpc

    _HAS_HPC = True
except Exception:
    _hpc = None
    _HAS_HPC = False


class Weights(TypedDict):
    qkv_gate: torch.Tensor  # bfloat16 [2304, 8192]
    o: torch.Tensor  # bfloat16 [8192, 1024]
    pooler: torch.Tensor  # bfloat16 [4096, 8192]
    unpooler: torch.Tensor  # bfloat16 [8192, 4096]
    router: torch.Tensor  # float32 [256, 8192]


class Config(TypedDict):
    m: int
    n: int
    k: int
    layer: str


class Inputs(TypedDict):
    x: torch.Tensor  # bfloat16 [m, k]
    config: Config


TUNE = False  # True re-runs the H200 sweep in prepare() (check runs only)
TUNE_BUDGET_S = 220.0
TUNE_REPS = 11
M_BUCKETS = (1, 8, 16, 32, 64, 128, 256)
WS_BYTES = 64 * 2**20
N_COUNTERS = 1 << 16
HPC_SCALE = 1.0 / 256.0
NUM_SMS = 132


@triton.jit
def _skinny_kernel(
    x_ptr, w_ptr, w2_ptr, out_ptr, ws_ptr, cnt_ptr,
    M, N, nkb, split,
    stride_xm, stride_wn, stride_om,
    BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr, HILO: tl.constexpr,
    EVICT: tl.constexpr, ATOMIC: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    pid_m = tl.program_id(2)
    offs_nl = tl.arange(0, BLOCK_N)
    offs_ml = tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + offs_nl
    offs_m = pid_m * BLOCK_M + offs_ml
    offs_k = tl.arange(0, BLOCK_K)
    kb0 = pid_k * nkb // split
    kb1 = (pid_k + 1) * nkb // split
    k0 = kb0 * BLOCK_K
    w_ptrs = w_ptr + offs_n[:, None] * stride_wn + (k0 + offs_k)[None, :]
    w2_ptrs = w2_ptr + offs_n[:, None] * stride_wn + (k0 + offs_k)[None, :]
    x_ptrs = x_ptr + offs_m[None, :] * stride_xm + (k0 + offs_k)[:, None]
    m_mask = offs_m[None, :] < M

    acc = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
    for _ in range(kb0, kb1):
        xt = tl.load(x_ptrs, mask=m_mask, other=0.0)
        if EVICT:
            w = tl.load(w_ptrs, eviction_policy="evict_first")
        else:
            w = tl.load(w_ptrs)
        acc = tl.dot(w, xt, acc)
        if HILO:
            if EVICT:
                w2 = tl.load(w2_ptrs, eviction_policy="evict_first")
            else:
                w2 = tl.load(w2_ptrs)
            acc = tl.dot(w2, xt, acc)
            w2_ptrs += BLOCK_K
        w_ptrs += BLOCK_K
        x_ptrs += BLOCK_K

    out_ptrs = out_ptr + offs_m[None, :] * stride_om + offs_n[:, None]
    if ATOMIC:
        tl.atomic_add(out_ptrs, acc, mask=m_mask, sem="relaxed", scope="gpu")
    elif split == 1:
        tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty), mask=m_mask)
    else:
        tile = pid_m * tl.num_programs(0) + pid_n
        base = ws_ptr + tile * (split * BLOCK_N * BLOCK_M)
        idx = offs_nl[:, None] * BLOCK_M + offs_ml[None, :]
        tl.store(base + pid_k * (BLOCK_N * BLOCK_M) + idx, acc)
        tl.debug_barrier()
        count = tl.atomic_add(cnt_ptr + tile, 1, sem="acq_rel", scope="gpu")
        if count == split - 1:
            tot = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
            for s in range(split):
                tot += tl.load(base + s * (BLOCK_N * BLOCK_M) + idx, cache_modifier=".cg")
            tl.store(out_ptrs, tot.to(out_ptr.dtype.element_ty), mask=m_mask)
            tl.atomic_xchg(cnt_ptr + tile, 0, sem="relaxed", scope="gpu")


def _block_m(m: int) -> int:
    for b in (16, 32, 64, 128):
        if m <= b:
            return b
    return 128


# cfg = (BLOCK_N, BLOCK_M, BLOCK_K, split, num_warps, num_stages, evict_first, atomic)
def _skinny_ok(m, n, k, cfg):
    bn, bm, bk, split, nw, ns, ev, at = cfg
    if n % bn or k % bk or split > k // bk:
        return False
    m_pad = -(-m // bm) * bm
    if split > 1 and not at and n * m_pad * split * 4 > WS_BYTES:
        return False
    return (n // bn) * (m_pad // bm) <= N_COUNTERS


def _skinny(x, w, w2, cfg, state, out_dtype):
    m, k = x.shape
    n = w.shape[0]
    bn, bm, bk, split, nw, ns, ev, at = cfg
    if at:
        out = torch.zeros((m, n), dtype=torch.float32, device=x.device)
    else:
        out = torch.empty((m, n), dtype=out_dtype, device=x.device)
    _skinny_kernel[(n // bn, split, -(-m // bm))](
        x, w, w if w2 is None else w2, out, state["ws"], state["cnt"],
        m, n, k // bk, split, x.stride(0), w.stride(0), out.stride(0),
        BLOCK_N=bn, BLOCK_M=bm, BLOCK_K=bk, HILO=w2 is not None, EVICT=bool(ev), ATOMIC=bool(at),
        num_warps=nw, num_stages=ns,
    )
    return out


def _n_for(layer, m, n_full):
    return 1024 if layer == "unpooler" and m <= 8 else n_full


def _run(choice, layer, x, n, state):
    kind = choice[0]
    if layer != "router":
        w = state[layer][:n]
        if kind == "skinny":
            return _skinny(x, w, None, choice[1], state, torch.bfloat16)
        return x @ w.T
    if kind == "skinny":
        return _skinny(x, state["router_hi"], state["router_lo"], choice[1], state, torch.float32)
    if kind == "fp32":
        return F.linear(x.float(), state["router"])
    if kind == "hpc":
        return _hpc.gemm_bf16xfp32(x.contiguous(), state["router_w_high"], state["router_w_low"],
                                   state["router_scale"], True, True, state["router_split_flag"])
    acc = torch.mm(x, state["router_hi_t"], out_dtype=torch.float32)
    acc += torch.mm(x, state["router_lo_t"], out_dtype=torch.float32)
    return acc


def _default_choice(layer, m):
    if layer != "router":
        return ("cublas",)
    if m <= 8:
        return ("fp32",)
    if _HAS_HPC and m <= 128:
        return ("hpc",)
    return ("two_mm",)


# ---------------------------------------------------------------- tuning (prepare only, untimed)

def _splits(tiles, nkb):
    """Powers of two plus splits that make the grid a near-multiple of the SM count."""
    cand = {1, 2, 4, 8, 16, 32}
    for c in (1, 2, 3, 4, 6, 8):
        s = round(NUM_SMS * c / tiles)
        if s >= 1:
            cand.add(s)
    return sorted(s for s in cand if s <= nkb and 48 <= tiles * s <= 1600)


def _candidates(layer, m, n, k):
    hilo = layer == "router"
    bm = _block_m(m)
    out = [("cublas",)] if not hilo else [("fp32",), ("two_mm",)] + ([("hpc",)] if _HAS_HPC and m > 8 else [])
    if not hilo and m >= 128:
        return out  # cuBLAS won every m >= 128 BF16 shape in round 1
    if bm <= 32:
        if hilo:
            combos = [(bn, bk, 4, ns, ev, at) for bn, bk in ((16, 256), (32, 128), (32, 256))
                      for ns in (4,) for ev in (0, 1) for at in (0, 1)]
        else:
            combos = [(bn, bk, 4, 4, ev, 0) for bn, bk in ((16, 256), (32, 256), (64, 128), (64, 256), (128, 128))
                      for ev in (0, 1)] + [(64, 128, 4, 3, 0, 0)]
    elif hilo:
        combos = [(bn, 64, nw, ns, 1, at) for bn in (64, 128) for nw in (4, 8) for ns in (3, 4) for at in (0, 1)]
    else:  # m=64 BF16: unscored, keep it small
        combos = [(64, 128, 4, 4, ev, 0) for ev in (0, 1)]
    m_tiles = -(-m // bm)
    for bn, bk, nw, ns, ev, at in combos:
        if n % bn or k % bk:
            continue
        for split in _splits((n // bn) * m_tiles, k // bk):
            if split == 1 and at:
                continue
            cfg = (bn, bm, bk, split, nw, ns, ev, at)
            if _skinny_ok(m, n, k, cfg):
                out.append(("skinny", cfg))
    return out


def _graph_time(fn, flush, reps=TUNE_REPS):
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
    ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(reps)]
    for a, b in ev:
        flush.sum()
        a.record()
        g.replay()
        b.record()
    torch.cuda.synchronize()
    ts = sorted(a.elapsed_time(b) * 1e3 for a, b in ev)
    return ts[len(ts) // 2]


def _rel_err(out, ref):
    return float((out.double() - ref).norm() / ref.norm())


def _fmt(c):
    if c[0] != "skinny":
        return c[0]
    bn, bm, bk, split, nw, ns, ev, at = c[1]
    return f"{bn}/{bm}/{bk}/s{split}/w{nw}/st{ns}{'/ef' if ev else ''}{'/at' if at else ''}"


def _tune(state, weights):
    t0 = time.time()
    dev = weights["router"].device
    flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=dev)
    table, lines, bad = {}, [], []
    # calibration: an (almost) empty graph and pure reads of 8/17/67 MB
    tiny = torch.zeros(1, device=dev)
    cal = [f"empty={_graph_time(lambda: tiny.add_(1), flush):.2f}"]
    for name, n in (("router", 256), ("unpooler", 1024), ("o", 8192), ("pooler", 4096)):
        w = weights[name][:n]
        cal.append(f"sum({name}:{w.numel() * w.element_size() / 2**20:.0f}MiB)={_graph_time(lambda: w.sum(), flush):.2f}")
    lines.append("[cal] " + " ".join(cal))
    gen = torch.Generator(device=dev).manual_seed(1234)
    for layer in ("router", "unpooler", "qkv_gate", "pooler", "o"):
        n_full, k = weights[layer].shape
        for m in M_BUCKETS:
            n = _n_for(layer, m, n_full)
            x = torch.randn((m, k), generator=gen, device=dev).to(torch.bfloat16)
            ref = x.double() @ weights[layer][:n].double().T
            tol = 2e-5 if layer == "router" else 5e-3
            res = []
            for choice in _candidates(layer, m, n, k):
                if time.time() - t0 > TUNE_BUDGET_S and choice[0] == "skinny":
                    break
                try:
                    out = _run(choice, layer, x, n, state)
                    torch.cuda.synchronize()
                    err = _rel_err(out, ref)
                    if not err < tol:
                        bad.append(f"BAD {layer} m{m} {_fmt(choice)} err={err:.2e}")
                        continue
                    res.append((_graph_time(lambda: _run(choice, layer, x, n, state), flush), choice))
                except Exception as e:  # noqa: BLE001
                    bad.append(f"ERR {layer} m{m} {_fmt(choice)} {type(e).__name__}: {str(e)[:60]}")
            res.sort(key=lambda r: r[0])
            base = next((t for t, c in res if c == _default_choice(layer, m)), float("nan"))
            table[(layer, m)] = res[0][1] if res else _default_choice(layer, m)
            lines.append(f"{layer} m{m} base={base:.2f} n={len(res)} | "
                         + " ".join(f"{t:.2f}:{_fmt(c)}" for t, c in res[:5]))
    del flush
    print(f"[tune] {time.time() - t0:.1f}s  torch {torch.__version__} triton {triton.__version__} "
          f"hpc={_HAS_HPC} {torch.cuda.get_device_name()}")
    print("\n".join(lines), flush=True)
    print(f"[tune] {len(bad)} rejected; first: " + " | ".join(bad[:4]), flush=True)
    return table


# ---------------------------------------------------------------- API

# Winners of the in-prepare H200 sweep, check 7832c6defd054f50 (cold L2, graph replay).
TUNED: dict = {
    ('o', 1): ('skinny', (64, 16, 256, 1, 4, 4, 1, 0)),
    ('o', 8): ('skinny', (64, 16, 256, 1, 4, 4, 1, 0)),
    ('o', 16): ('skinny', (64, 16, 256, 1, 4, 4, 0, 0)),
    ('o', 32): ('skinny', (64, 32, 128, 1, 4, 4, 0, 0)),
    ('o', 64): ('skinny', (64, 64, 128, 1, 4, 4, 0, 0)),
    ('o', 128): ('cublas',),
    ('o', 256): ('cublas',),
    ('pooler', 1): ('skinny', (64, 16, 256, 2, 4, 4, 1, 0)),
    ('pooler', 8): ('skinny', (64, 16, 256, 2, 4, 4, 0, 0)),
    ('pooler', 16): ('skinny', (64, 16, 128, 4, 4, 3, 0, 0)),
    ('pooler', 32): ('skinny', (64, 32, 256, 2, 4, 4, 1, 0)),
    ('pooler', 64): ('skinny', (64, 64, 128, 2, 4, 4, 1, 0)),
    ('pooler', 128): ('cublas',),
    ('pooler', 256): ('cublas',),
    ('qkv_gate', 1): ('skinny', (64, 16, 256, 2, 4, 4, 0, 0)),
    ('qkv_gate', 8): ('skinny', (64, 16, 256, 2, 4, 4, 0, 0)),
    ('qkv_gate', 16): ('skinny', (64, 16, 256, 2, 4, 4, 0, 0)),
    ('qkv_gate', 32): ('skinny', (64, 32, 256, 2, 4, 4, 1, 0)),
    ('qkv_gate', 64): ('cublas',),
    ('qkv_gate', 128): ('cublas',),
    ('qkv_gate', 256): ('cublas',),
    ('router', 1): ('skinny', (32, 16, 128, 16, 4, 4, 0, 1)),
    ('router', 8): ('skinny', (32, 16, 128, 33, 4, 4, 0, 1)),
    ('router', 16): ('skinny', (32, 16, 128, 32, 4, 4, 1, 1)),
    ('router', 32): ('skinny', (32, 32, 128, 16, 4, 4, 1, 1)),
    ('router', 64): ('skinny', (64, 64, 64, 32, 4, 4, 1, 1)),
    ('router', 128): ('skinny', (64, 128, 64, 33, 4, 4, 1, 1)),
    ('router', 256): ('skinny', (64, 128, 64, 16, 4, 3, 1, 1)),
    ('unpooler', 1): ('skinny', (64, 16, 256, 4, 4, 4, 0, 0)),
    ('unpooler', 8): ('skinny', (64, 16, 256, 8, 4, 4, 0, 0)),
    ('unpooler', 16): ('skinny', (64, 16, 256, 1, 4, 4, 0, 0)),
    ('unpooler', 32): ('skinny', (64, 32, 256, 1, 4, 4, 0, 0)),
    ('unpooler', 64): ('cublas',),
    ('unpooler', 128): ('cublas',),
    ('unpooler', 256): ('cublas',),
}


def prepare(weights):
    state: dict[str, Any] = {name: w.contiguous() for name, w in weights.items()}
    router = weights["router"]
    dev = router.device
    hi = router.to(torch.bfloat16)
    lo = (router - hi.float()).to(torch.bfloat16)
    state["router_hi"] = hi.contiguous()
    state["router_lo"] = lo.contiguous()
    state["router_hi_t"] = hi.t().contiguous()
    state["router_lo_t"] = lo.t().contiguous()
    if _HAS_HPC:
        state["router_w_high"] = hi.contiguous()
        state["router_w_low"] = ((router - hi.float()) / HPC_SCALE).to(torch.bfloat16).contiguous()
        state["router_scale"] = float(HPC_SCALE)
        state["router_split_flag"] = _hpc.get_gemm_bf16xfp32_workspace(router.shape[0])
    state["ws"] = torch.empty(WS_BYTES // 4, dtype=torch.float32, device=dev)
    state["cnt"] = torch.zeros(N_COUNTERS, dtype=torch.int32, device=dev)
    state["table"] = _tune(state, weights) if TUNE else dict(TUNED)
    # warm every chosen kernel at every bucket so nothing compiles during capture; on a GPU with less
    # shared memory than an H200, step the pipeline depth down, and fall back to the default if needed
    for (layer, m), choice in list(state["table"].items()):
        x = torch.zeros((m, weights[layer].shape[1]), device=dev, dtype=torch.bfloat16)
        n = _n_for(layer, m, weights[layer].shape[0])
        while True:
            try:
                _run(choice, layer, x, n, state)
                break
            except triton.runtime.errors.OutOfResources:
                if choice[0] == "skinny" and choice[1][5] > 2:
                    c = choice[1]
                    choice = ("skinny", c[:5] + (c[5] - 1,) + c[6:])
                else:
                    choice = _default_choice(layer, m)
        state["table"][(layer, m)] = choice
    torch.cuda.synchronize()
    print("[table] " + "; ".join(f"{l}/{m}:{_fmt(c)}" for (l, m), c in sorted(state["table"].items())),
          flush=True)
    return state


def kernel_fn(data, state):
    x, cfg = data["x"], data["config"]
    layer, n = cfg["layer"], cfg["n"]
    m = x.shape[0]
    bucket = next((b for b in M_BUCKETS if m <= b), None)
    choice = state["table"].get((layer, bucket)) if bucket is not None else None
    if choice is None:
        choice = _default_choice(layer, m)
    elif choice[0] == "skinny" and not _skinny_ok(m, n, x.shape[1], choice[1]):
        choice = _default_choice(layer, m)
    return _run(choice, layer, x, n, state)
