# okc: problem=muse_bf16_proj
"""Skinny swap-AB split-K Triton GEMM (+ router hi/lo dual-dot), per-shape dispatch.

TUNE mode (check runs only): prepare() times candidate configs per (layer, m-bucket) on synthetic
inputs exactly like the judge (CUDA-graph replay, cold L2), prints the table, and uses the winners.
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


TUNE = True
TUNE_BUDGET_S = 150.0
M_BUCKETS = (1, 8, 16, 32, 64, 128, 256)
WS_BYTES = 64 * 2**20
N_COUNTERS = 1 << 16
HPC_SCALE = 1.0 / 256.0


@triton.jit
def _skinny_kernel(
    x_ptr, w_ptr, w2_ptr, out_ptr, ws_ptr, cnt_ptr,
    M, N, k_per_split, split,
    stride_xm, stride_wn, stride_om,
    BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr, HILO: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    pid_m = tl.program_id(2)
    offs_nl = tl.arange(0, BLOCK_N)
    offs_ml = tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + offs_nl
    offs_m = pid_m * BLOCK_M + offs_ml
    offs_k = tl.arange(0, BLOCK_K)
    k0 = pid_k * k_per_split
    w_ptrs = w_ptr + offs_n[:, None] * stride_wn + (k0 + offs_k)[None, :]
    w2_ptrs = w2_ptr + offs_n[:, None] * stride_wn + (k0 + offs_k)[None, :]
    x_ptrs = x_ptr + offs_m[None, :] * stride_xm + (k0 + offs_k)[:, None]
    m_mask = offs_m[None, :] < M

    acc = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
    for _ in range(0, k_per_split // BLOCK_K):
        xt = tl.load(x_ptrs, mask=m_mask, other=0.0)
        w = tl.load(w_ptrs)
        acc = tl.dot(w, xt, acc)
        if HILO:
            w2 = tl.load(w2_ptrs)
            acc = tl.dot(w2, xt, acc)
            w2_ptrs += BLOCK_K
        w_ptrs += BLOCK_K
        x_ptrs += BLOCK_K

    out_ptrs = out_ptr + offs_m[None, :] * stride_om + offs_n[:, None]
    if split == 1:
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


def _skinny_ok(m, n, k, cfg):
    bn, bm, bk, split, nw, ns = cfg
    if n % bn or k % split or (k // split) % bk or k // split < bk:
        return False
    m_pad = -(-m // bm) * bm
    if split > 1 and n * m_pad * split * 4 > WS_BYTES:
        return False
    return (n // bn) * (m_pad // bm) <= N_COUNTERS


def _skinny(x, w, w2, cfg, state, out_dtype):
    m, k = x.shape
    n = w.shape[0]
    bn, bm, bk, split, nw, ns = cfg
    out = torch.empty((m, n), dtype=out_dtype, device=x.device)
    _skinny_kernel[(n // bn, split, -(-m // bm))](
        x, w, w if w2 is None else w2, out, state["ws"], state["cnt"],
        m, n, k // split, split, x.stride(0), w.stride(0), out.stride(0),
        BLOCK_N=bn, BLOCK_M=bm, BLOCK_K=bk, HILO=w2 is not None, num_warps=nw, num_stages=ns,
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

def _candidates(layer, m, n, k):
    hilo = layer == "router"
    bm = _block_m(m)
    out = [("cublas",)] if not hilo else [("fp32",), ("two_mm",)] + ([("hpc",)] if _HAS_HPC and m > 8 else [])
    if bm <= 32:
        tiles = [(32, 128), (64, 64), (64, 128), (32, 256)] if hilo else [(32, 256), (64, 128), (64, 256), (128, 128)]
        nws = (4,)
        stages = (3, 4)
    else:
        tiles = [(64, 64), (128, 64)] if hilo else [(64, 64), (128, 64), (64, 128)]
        nws = (4, 8) if bm == 128 else (4,)
        stages = (3, 4)
    for bn, bk in tiles:
        for nw in nws:
            for ns in stages:
                for split in (1, 2, 4, 8, 16, 32):
                    cfg = (bn, bm, bk, split, nw, ns)
                    ctas = (n // bn) * split * -(-m // bm)
                    if _skinny_ok(m, n, k, cfg) and 32 <= ctas <= 4096:
                        out.append(("skinny", cfg))
    return out


def _time_choice(choice, layer, x, n, state, flush, reps=15):
    fn = lambda: _run(choice, layer, x, n, state)  # noqa: E731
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


def _tune(state, weights):
    t0 = time.time()
    dev = weights["router"].device
    flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=dev)
    table, lines, bad = {}, [], []
    gen = torch.Generator(device=dev).manual_seed(1234)
    for layer in ("router", "unpooler", "qkv_gate", "o", "pooler"):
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
                        bad.append(f"BAD {layer} m{m} {choice} err={err:.2e}")
                        continue
                    res.append((_time_choice(choice, layer, x, n, state, flush), choice))
                except Exception as e:  # noqa: BLE001
                    bad.append(f"ERR {layer} m{m} {choice} {type(e).__name__}: {str(e)[:80]}")
            res.sort(key=lambda r: r[0])
            base = next((t for t, c in res if c == _default_choice(layer, m)), float("nan"))
            table[(layer, m)] = res[0][1] if res else _default_choice(layer, m)
            top = " ".join(f"{t:.2f}{'' if c[0] != 'skinny' else ''}{c[1] if c[0] == 'skinny' else c[0]}"
                           for t, c in res[:5])
            lines.append(f"{layer} m{m} base={base:.2f} | {top}")
    del flush
    print(f"[tune] {time.time() - t0:.1f}s  torch {torch.__version__} triton {triton.__version__} "
          f"hpc={_HAS_HPC} {torch.cuda.get_device_name()}")
    print("\n".join(lines), flush=True)
    print(f"[tune] {len(bad)} rejected configs; first: " + " | ".join(bad[:6]), flush=True)
    return table


# ---------------------------------------------------------------- API

TUNED: dict = {}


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
    # warm every chosen kernel at every bucket so nothing compiles during capture
    for (layer, m), choice in state["table"].items():
        x = torch.zeros((m, weights[layer].shape[1]), device=dev, dtype=torch.bfloat16)
        _run(choice, layer, x, _n_for(layer, m, weights[layer].shape[0]), state)
    torch.cuda.synchronize()
    print("[table] " + "; ".join(f"{l}/{m}:{c[1] if c[0] == 'skinny' else c[0]}"
                                 for (l, m), c in sorted(state["table"].items())), flush=True)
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
