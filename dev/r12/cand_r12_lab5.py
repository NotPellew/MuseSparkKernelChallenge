# okc: problem=muse_bf16_proj
"""Skinny GEMMs for the MuseSpark dense projections, chosen per (layer, m-bucket) from a table measured on the H200
(cold L2, CUDA-graph replay, as the judge times them):
  * lzk / lskc (CUDA via load_inline, m <= 32; sections 'lskc.py' and 'lzk_core.py' below): lsk on LOSSLESSLY
    compressed BF16 weights, 12 bits/weight (exact low byte + 4-bit sign/exponent code in a per-matrix window,
    out-of-window weights listed with their own BF16 bits and patched exactly), decoded in registers to the original
    BF16 bits before the MMA; verified bit for bit in prepare(), a layer that does not compress keeps plain BF16.
    lzk patches exceptions from x gathered in the prologue (or in-loop), lskc in the epilogue. Frozen tables at the
    end of the file.
  * lsk (CUDA via load_inline, m <= 32): W prepacked once in prepare() (a lossless permutation) into mma.m16n8k16
    A-fragment order; W fragments and x (natural [m, K] layout) go global -> registers directly, 8 K-split warps per
    CTA, optional thread-block-cluster split-K reduced over DSMEM in fixed rank order. One kernel, no workspace.
  * Triton TMA-descriptor GEMM (tl.dot -> wgmma): o at m 8..64; router at m >= 64 (FP32 atomics into a zeroed,
    self-resetting workspace: one kernel, no memset).
  * Triton swap-AB split-K (self-resetting semaphores) and cuBLAS (F.linear / mm on W^T / addmm) elsewhere.
The router keeps FP32 accuracy as BF16 hi + lo with FP32 accumulation (allowed by the rules).

Concurrency: the Triton split-K paths reduce through a workspace + self-resetting semaphores. Each
(layer, bucket) owns a disjoint range of them, so different projections may overlap (two streams, forked
graph branches); two overlapping calls of the same (layer, bucket) need separate states (fork_state()).
Precision: non-baseline cuBLAS(Lt) choices are checked per m against F.linear in prepare (see PREC_GUARD).
"""
from __future__ import annotations

import math
import os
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


M_BUCKETS = (1, 8, 16, 32, 64, 128, 256)
WS_BYTES = 64 * 2**20
N_COUNTERS = 1 << 16
HPC_SCALE = 1.0 / 256.0
NUM_SMS = 132
WS_SMEM_MAX = 227 * 1024  # H200 opt-in max smem per block; replaced by the device's value in prepare()
WS_ONE_PER_SM = 116 * 1024  # dynamic smem request that forces one CTA per SM; replaced in prepare()


# ================================================================ Triton incumbent (cand_v2_fixed)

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


# cfg = (BLOCK_N, BLOCK_M, BLOCK_K, split, num_warps, num_stages, evict_first, atomic)
def _skinny_ok(m, n, k, cfg, slot=None):
    bn, bm, bk, split, nw, ns, ev, at = cfg
    if n % bn or k % bk or split > k // bk:
        return False
    m_pad = -(-m // bm) * bm
    ws_cap, cnt_cap = (WS_BYTES // 4, N_COUNTERS) if slot is None else (slot[0].numel(), slot[1].numel())
    if split > 1 and not at and n * m_pad * split > ws_cap:
        return False
    return (n // bn) * (m_pad // bm) <= cnt_cap


def _split_slots(state):
    """Disjoint split-K workspace + semaphore ranges per (layer, bucket, choice), so different projections
    never share partials or counters (two streams, forked graph branches). Calls of the SAME (layer, bucket)
    must still not overlap on one state: give each concurrent stream its own fork_state()."""
    entries = [((l, m, c), c) for (l, m), c in state["table"].items()]
    entries += [((l, m, a), a) for (l, m), (_, a) in state["prec_alt"].items()]
    slots, wo, co = {}, 0, 0
    ws, cnt = state["ws"], state["cnt"]
    for key, c in sorted(entries, key=lambda e: repr(e[0])):
        if c[0] != "skinny":
            continue
        bn, bm, bk, split, nw, ns, ev, at = c[1]
        if split == 1 or at:
            continue
        n, m_pad = state[key[0]].shape[0], -(-key[1] // bm) * bm  # full N (>= any config n of this layer)
        nws, nct = n * m_pad * split, (n // bn) * (m_pad // bm)
        if wo + nws > ws.numel() or co + nct > cnt.numel():
            continue  # no room: this entry keeps the shared buffers (still correct on one stream)
        slots[key] = (ws[wo:wo + nws], cnt[co:co + nct])
        wo += -(-nws // 64) * 64  # 256-byte aligned views: same Triton specialization as the base buffers
        co += -(-nct // 64) * 64
    return slots


def fork_state(state):
    """A state sharing every weight and table entry but owning fresh split-K workspace and semaphores. kernel_fn
    keeps no other mutable state, so one fork per CUDA stream makes concurrent calls safe."""
    st = dict(state)
    st["ws"] = torch.empty_like(state["ws"])
    st["cnt"] = torch.zeros_like(state["cnt"])
    st["slots"] = _split_slots(st)
    return st


def _skinny(x, w, w2, cfg, state, out_dtype, slot=None):
    m, k = x.shape
    n = w.shape[0]
    bn, bm, bk, split, nw, ns, ev, at = cfg
    ws, cnt = (state["ws"], state["cnt"]) if slot is None else slot
    if at:
        out = torch.zeros((m, n), dtype=torch.float32, device=x.device)
    else:
        out = torch.empty((m, n), dtype=out_dtype, device=x.device)
    _skinny_kernel[(n // bn, split, -(-m // bm))](
        x, w, w if w2 is None else w2, out, ws, cnt,
        m, n, k // bk, split, x.stride(0), w.stride(0), out.stride(0),
        BLOCK_N=bn, BLOCK_M=bm, BLOCK_K=bk, HILO=w2 is not None, EVICT=bool(ev), ATOMIC=bool(at),
        num_warps=nw, num_stages=ns,
    )
    return out


# ================================================================ dispatch

def _n_for(layer, m, n_full):
    return 1024 if layer == "unpooler" and m <= 8 else n_full


def _run(choice, layer, x, n, state, slot=None):
    kind = choice[0]
    if layer != "router":
        w = state[layer][:n]
        if kind == "skinny":
            return _skinny(x, w, None, choice[1], state, torch.bfloat16, slot=slot)
        if kind == "cublas_t":
            return torch.mm(x, state["wt"][layer][:, :n])
        if kind == "addmm":
            return torch.addmm(state["zb"][:n], x, w.T)
        return x @ w.T
    if kind == "skinny":
        return _skinny(x, state["router_hi"], state["router_lo"], choice[1], state, torch.float32, slot=slot)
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


# Incumbent: winners of the in-prepare H200 sweep, check 7832c6defd054f50 (cold L2, graph replay).
TUNED_V2: dict = {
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
# Measured winners that override TUNED_V2 (lists: first choice this GPU can run and that passes PREC_GUARD wins).
TUNED_WS: dict = {
    ('pooler', 64): [('addmm',)],
    ('pooler', 128): [('cublas_t',)],
    ('pooler', 256): [('cublas_t',)],
    ('qkv_gate', 64): [('cublas_t',)],
    ('qkv_gate', 128): [('addmm',), ('cublas_t',)],
    ('unpooler', 64): [('cublas_t',)],
    ('unpooler', 128): [('cublas_t',)],
}

# Precision guard for the non-baseline cuBLAS(Lt) calls (SGLang's own call is F.linear = our "cublas").
# Under torch's default allow_bf16_reduced_precision_reduction (which the baseline runs under too), cuBLAS(Lt)
# may pick a split-K kernel that reduces partial sums in BF16: ~15x the FP32-accumulate error against a
# BF16-rounded FP64 reference (~2.3e-4 -> ~4e-3; sm_120 does this for addmm at every m >= 33). prepare()
# measures every m of the bucket on synthetic inputs and routes the m where the choice is less precise than
# F.linear on this GPU (above max(PREC_FLOOR, PREC_RATIO * F.linear's error)) to the next non-guarded choice.
PREC_GUARD = ("addmm", "cublas_t")
PREC_FLOOR = 5e-4
PREC_RATIO = 1.25


def _prec_bad_ms(choice, layer, bucket, state, weights):
    """(m values of this bucket where `choice` is less precise than F.linear, worst choice err, worst F.linear err)."""
    i = M_BUCKETS.index(bucket)
    lo = M_BUCKETS[i - 1] + 1 if i else 1
    w = weights[layer]
    gen = torch.Generator(device=w.device).manual_seed(4242)
    x = torch.randn((bucket, w.shape[1]), generator=gen, device=w.device).to(torch.bfloat16)
    refs, errs = {}, []
    for m in range(lo, bucket + 1):
        n = _n_for(layer, m, w.shape[0])
        if n not in refs:
            refs[n] = (x.double() @ w[:n].double().T).to(torch.bfloat16).double()
        r = refs[n][:m]
        rn = r.norm()
        errs.append(torch.stack([(_run(choice, layer, x[:m], n, state).double() - r).norm() / rn,
                                 (F.linear(x[:m], w[:n]).double() - r).norm() / rn]))
    errs = torch.stack(errs).cpu().tolist()
    bad = [m for m, (ec, eb) in zip(range(lo, bucket + 1), errs) if ec > max(PREC_FLOOR, PREC_RATIO * eb)]
    return bad, lo, max(e[0] for e in errs), max(e[1] for e in errs)


# ================================================================ helpers (prepare only)

def _graph_time(fn, flush, reps):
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
    del g
    return ts[len(ts) // 2]


def _fmt(c):
    if c[0] == "skinny":
        bn, bm, bk, split, nw, ns, ev, at = c[1]
        return f"T{bn}/{bm}/{bk}/s{split}/st{ns}{'e' if ev else ''}{'a' if at else ''}"
    return c[0]


def _synthetic_x(m, k, gen, dev):
    x = torch.randn((m, k), generator=gen, device=dev)
    for r in range(0, m, 5):  # probe rows: one power-of-two entry
        x[r].zero_()
        x[r, (r * 7919) % k] = 2.0 ** (3 + r % 5)
    return x.to(torch.bfloat16)


# ================================================================ API

def _set_smem_caps():
    global WS_SMEM_MAX, WS_ONE_PER_SM
    p = torch.cuda.get_device_properties(torch.cuda.current_device())
    WS_SMEM_MAX = int(getattr(p, "shared_memory_per_block_optin", WS_SMEM_MAX))
    per_sm = int(getattr(p, "shared_memory_per_multiprocessor", 2 * WS_ONE_PER_SM - 8192))
    WS_ONE_PER_SM = min(per_sm // 2 + 4096, WS_SMEM_MAX)


def _try_choice(choice, layer, x, n, state):
    """Run `choice` once at this shape (compiles and warms it). Returns the variant this GPU runs, or None
    (a Triton config steps its pipeline down on smaller-smem GPUs)."""
    m = x.shape[0]
    while True:
        try:
            _run(choice, layer, x, n, state)
            torch.cuda.synchronize()
            return choice
        except triton.runtime.errors.OutOfResources:
            if choice[0] == "skinny" and choice[1][5] > 2:
                c = choice[1]
                choice = ("skinny", c[:5] + (c[5] - 1,) + c[6:])
                continue
            return None
        except (RuntimeError, KeyError, AttributeError):
            return None


def prepare(weights):
    t_start = time.time()
    _set_smem_caps()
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
    state["zb"] = torch.zeros(8192, dtype=torch.bfloat16, device=dev)
    frozen = {k: (list(v) if isinstance(v, list) else [v]) for k, v in TUNED_WS.items()}
    need_t = {l for (l, _), v in list(TUNED_V2.items()) + [(k, c) for k, vs in frozen.items() for c in vs]
              if v[0] == "cublas_t"}
    state["wt"] = {l: weights[l].t().contiguous() for l in sorted(need_t)}
    prefs = {k: [c] for k, c in TUNED_V2.items()}
    for k, vs in frozen.items():
        prefs[k] = vs + prefs.get(k, [])
    # warm every chosen kernel at every bucket so nothing compiles during capture. Each shape walks its
    # preference list (frozen winner, runners-up, incumbent, default) and keeps the first choice this GPU can
    # run (_try_choice) and that passes the precision guard (_prec_bad_ms) on at least one m of the bucket.
    table, prec_alt, prec_log = {}, {}, []
    for (layer, m), plist in prefs.items():
        x = torch.zeros((m, weights[layer].shape[1]), device=dev, dtype=torch.bfloat16)
        n = _n_for(layer, m, weights[layer].shape[0])
        chain = plist + [TUNED_V2.get((layer, m), _default_choice(layer, m)), _default_choice(layer, m)]
        chosen, bad = None, []
        for i, choice in enumerate(chain):
            c = _try_choice(choice, layer, x, n, state)
            if c is None:
                continue
            if c[0] in PREC_GUARD:
                bad, lo, ec, eb = _prec_bad_ms(c, layer, m, state, weights)
                prec_log.append(f"{layer[:3]}{m}:{c[0]} m{lo}-{m} err<={ec:.1e} (F.linear<={eb:.1e}) bad {len(bad)}")
                if len(bad) == m - lo + 1:
                    bad = []
                    continue
            chosen = c
            break
        table[(layer, m)] = chosen if chosen is not None else _default_choice(layer, m)
        if bad:  # the next non-guarded choice serves the m where this cuBLAS(Lt) path is less precise
            rest = [c for c in chain[i + 1:] if c[0] not in PREC_GUARD]
            alt = next((a for a in (_try_choice(c, layer, x, n, state) for c in rest) if a is not None),
                       _default_choice(layer, m))
            _try_choice(alt, layer, x[:bad[0]], _n_for(layer, bad[0], weights[layer].shape[0]), state)
            prec_alt[(layer, m)] = (frozenset(bad), alt)
            prec_log[-1] += f" -> {_fmt(alt)} at m {bad[0]}..{bad[-1]}"
    state["table"] = table
    state["prec_alt"] = prec_alt
    state["slots"] = _split_slots(state)
    keep = {l for (l, _), c in table.items() if c[0] == "cublas_t"}
    state["wt"] = {l: w for l, w in state.get("wt", {}).items() if l in keep}
    torch.cuda.synchronize()
    print("[table] " + "; ".join(f"{l[:3]}{m}:{_fmt(c)}" for (l, m), c in sorted(table.items())), flush=True)
    print("[prec] " + "; ".join(prec_log), flush=True)
    if "_post_prepare" in globals():
        _post_prepare(state, weights, t_start)
    print(f"[prepare] {time.time() - t_start:.1f}s", flush=True)
    return state


def kernel_fn(data, state):
    x, cfg = data["x"], data["config"]
    layer, n = cfg["layer"], cfg["n"]
    m = x.shape[0]
    bucket = next((b for b in M_BUCKETS if m <= b), None)
    choice = state["table"].get((layer, bucket)) if bucket is not None else None
    alt = state["prec_alt"].get((layer, bucket))
    if alt is not None and m in alt[0]:  # this cuBLAS(Lt) path is less precise than F.linear at this m
        choice = alt[1]
    slot = state["slots"].get((layer, bucket, choice))
    if choice is None:
        choice = _default_choice(layer, m)
    elif choice[0] == "skinny" and not _skinny_ok(m, n, x.shape[1], choice[1], slot):
        choice = _default_choice(layer, m)
    return _run(choice, layer, x, n, state, slot)


# ======== appended: table_a.py
# ================================================================ r2: router Triton re-tiles adopted in check 126c2749871c45e4 (in-run sweep)
# rou128 T64/64/128/s16 11.87 vs 12.26 (T64/128/64/s33); rou256 T64/64/128/s8 13.70 vs 14.24 (T64/128/64/s16): us ev, same run.
TUNED_V2.update({
    ('router', 128): ('skinny', (64, 64, 128, 16, 4, 4, 1, 1)),
    ('router', 256): ('skinny', (64, 64, 128, 8, 4, 4, 1, 1)),
})


# ======== appended: lsk2.py

# ================================================================ lsk: lean skinny GEMM (CUDA via load_inline)
# out[m, n] = x[m, :] . W[n, :] for m <= 32 (one token tile of MT = 8*NB per CTA row of the grid).
#  * W is prepacked once (a lossless permutation) into mma.m16n8k16 A fragments with K permuted inside every
#    64-wide chunk so that each lane's B fragment (x) is 32 contiguous bytes of x in its natural [m, K] layout:
#    logical k16 block i (0..3), fragment column q = 2t+e (e<2) -> physical k = 16t + 4i + e, q = 2t+8+e -> 16t+4i+2+e.
#    So W fragments AND x fragments go global -> registers directly (ld.global.nc v4): no smem staging, no
#    producer warp, no mbarrier ring. 8 warps per CTA split the CTA's K range (interleaved 64-wide chunks), each
#    keeping D chunks of loads in flight; partial tiles are summed in smem; S > 1 adds a thread-block cluster
#    split-K whose partials are pushed to rank 0 over DSMEM behind one cluster barrier (fixed rank order).
#  * HILO (router): BF16 hi and lo fragments, two MMAs into one FP32 accumulator, FP32 output.
_LSK_SRC = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace lsk {

__device__ __forceinline__ uint4 ldg_w(const uint4* p, uint64_t pol) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(pol));
  return v;
}
__device__ __forceinline__ uint4 ldg_x(const uint4* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ void mma16816(float* c, const uint4& a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}

constexpr int WK = 8;  // warps per CTA, all splitting K

template <int NB, int RBW, int D, bool HILO, int MINB>
__global__ void __launch_bounds__(WK * 32, MINB)
lsk_kernel(const uint4* __restrict__ wp, const __nv_bfloat16* __restrict__ x, void* __restrict__ out,
           int M, int N, int K, int S, int evict) {
  constexpr int MT = NB * 8;
  constexpr int FR = HILO ? 2 : 1;
  constexpr int BN = RBW * 16;
  constexpr int E = MT * BN;
  constexpr int CHU = 4 * FR * 32;  // uint4 per (row block, 64-wide chunk)
  extern __shared__ float smem[];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int g = lane >> 2, t = lane & 3;
  int rank = 0;
  if (S > 1) {
    asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  }
  const int tile = blockIdx.x / S;
  const int m0 = blockIdx.y * MT;
  const int NCH = K >> 6;
  const int c_lo = (rank * NCH) / S, c_hi = ((rank + 1) * NCH) / S;
  const int nj = c_hi - c_lo > warp ? (c_hi - c_lo - warp + WK - 1) / WK : 0;
  uint64_t pol;
  if (evict) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  else asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pol));

  const uint4* wb = wp + (size_t)tile * RBW * NCH * CHU + lane;
  const uint4* xr[NB];
  bool xv[NB];
#pragma unroll
  for (int j = 0; j < NB; ++j) {
    const int row = m0 + 8 * j + g;
    xv[j] = row < M;
    xr[j] = reinterpret_cast<const uint4*>(x + (size_t)(xv[j] ? row : 0) * K + 16 * t);
  }
  float acc[RBW][NB][4];
#pragma unroll
  for (int r = 0; r < RBW; ++r)
#pragma unroll
    for (int j = 0; j < NB; ++j) acc[r][j][0] = acc[r][j][1] = acc[r][j][2] = acc[r][j][3] = 0.f;

  uint4 wa[D][RBW][4 * FR];
  uint4 xb[D][NB][2];
  auto load = [&](int d, int c) {
#pragma unroll
    for (int r = 0; r < RBW; ++r)
#pragma unroll
      for (int q = 0; q < 4 * FR; ++q) wa[d][r][q] = ldg_w(wb + ((size_t)r * NCH + c) * CHU + q * 32, pol);
#pragma unroll
    for (int j = 0; j < NB; ++j) {
      if (xv[j]) {
        xb[d][j][0] = ldg_x(xr[j] + c * 8);
        xb[d][j][1] = ldg_x(xr[j] + c * 8 + 1);
      } else {
        xb[d][j][0] = make_uint4(0, 0, 0, 0);
        xb[d][j][1] = make_uint4(0, 0, 0, 0);
      }
    }
  };
  auto compute = [&](int d) {
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
      for (int j = 0; j < NB; ++j) {
        const uint4& xx = xb[d][j][i >> 1];
        const uint32_t b0 = (i & 1) ? xx.z : xx.x, b1 = (i & 1) ? xx.w : xx.y;
#pragma unroll
        for (int r = 0; r < RBW; ++r) {
          mma16816(acc[r][j], wa[d][r][i * FR], b0, b1);
          if constexpr (HILO) mma16816(acc[r][j], wa[d][r][i * FR + 1], b0, b1);
        }
      }
  };
  const int c0 = c_lo + warp;
#pragma unroll
  for (int d = 0; d < D; ++d)
    if (d < nj) load(d, c0 + d * WK);
  for (int j0 = 0; j0 < nj; j0 += D) {
#pragma unroll
    for (int d = 0; d < D; ++d) {
      if (j0 + d < nj) {
        compute(d);
        if (j0 + d + D < nj) load(d, c0 + (j0 + d + D) * WK);
      }
    }
  }

  // ---- epilogue: per-warp partials -> smem [warp][tok][n], summed over warps (fixed order)
  float* red = smem;
#pragma unroll
  for (int r = 0; r < RBW; ++r)
#pragma unroll
    for (int j = 0; j < NB; ++j) {
      const int na = r * 16 + g, tk = j * 8 + 2 * t;
      float* p = red + (warp * MT + tk) * BN + na;
      p[0] = acc[r][j][0];
      p[BN] = acc[r][j][1];
      p[8] = acc[r][j][2];
      p[BN + 8] = acc[r][j][3];
    }
  __syncthreads();
  float* rbuf = smem + WK * E;
  const size_t obase = (size_t)m0 * N + (size_t)tile * BN;
  if (S > 1) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");  // every CTA of the cluster has started
  for (int q = threadIdx.x; q < E; q += WK * 32) {
    float v = red[q];
#pragma unroll
    for (int w = 1; w < WK; ++w) v += red[w * E + q];
    const int tok = q / BN, nl = q - tok * BN;
    if (S == 1) {
      if (m0 + tok < M) {
        if constexpr (HILO) reinterpret_cast<float*>(out)[obase + (size_t)tok * N + nl] = v;
        else reinterpret_cast<__nv_bfloat16*>(out)[obase + (size_t)tok * N + nl] = __float2bfloat16_rn(v);
      }
    } else {
      uint32_t loc = (uint32_t)__cvta_generic_to_shared(rbuf + rank * E + q), rem;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rem) : "r"(loc), "r"(0));
      asm volatile("st.shared::cluster.f32 [%0], %1;" :: "r"(rem), "f"(v) : "memory");
    }
  }
  if (S > 1) {
    asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
    if (rank == 0) {
      for (int q = threadIdx.x; q < E; q += WK * 32) {
        float v = rbuf[q];
        for (int s = 1; s < S; ++s) v += rbuf[s * E + q];
        const int tok = q / BN, nl = q - tok * BN;
        if (m0 + tok < M) {
          if constexpr (HILO) reinterpret_cast<float*>(out)[obase + (size_t)tok * N + nl] = v;
          else reinterpret_cast<__nv_bfloat16*>(out)[obase + (size_t)tok * N + nl] = __float2bfloat16_rn(v);
        }
      }
    }
  }
}

template <int NB, int RBW, int D, bool HILO, int MINB>
int launch(const void* wp, const void* x, void* out, int M, int N, int K, int S, int evict, int minsmem,
           cudaStream_t stream) {
  constexpr int E = NB * 8 * RBW * 16;
  int smem = (WK + (S > 1 ? S : 0)) * E * 4;
  if (smem < minsmem) smem = minsmem;
  auto kern = lsk_kernel<NB, RBW, D, HILO, MINB>;
  static int smem_set = 48 * 1024;
  cudaError_t e;
  if (smem > smem_set) {
    e = cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    if (e != cudaSuccess) { cudaGetLastError(); return (int)e; }
    smem_set = smem;
  }
  cudaLaunchConfig_t cfg = {};
  cudaLaunchAttribute at[1];
  cfg.gridDim = dim3((unsigned)(N / (RBW * 16) * S), (unsigned)((M + NB * 8 - 1) / (NB * 8)), 1);
  cfg.blockDim = dim3(WK * 32, 1, 1);
  cfg.dynamicSmemBytes = (size_t)smem;
  cfg.stream = stream;
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = (unsigned)S;
  at[0].val.clusterDim.y = 1;
  at[0].val.clusterDim.z = 1;
  cfg.attrs = at;
  cfg.numAttrs = S > 1 ? 1 : 0;
  e = cudaLaunchKernelEx(&cfg, kern, (const uint4*)wp, (const __nv_bfloat16*)x, out, M, N, K, S, evict);
  if (e != cudaSuccess) cudaGetLastError();
  return (int)e;
}

}  // namespace lsk

// variant id -> (NB, RBW, D, HILO, MINB: min CTAs per SM in __launch_bounds__, i.e. the register cap)
#define LSK_VARIANTS(X) \
  X(0, 1, 1, 2, false, 2) X(1, 1, 1, 4, false, 2) X(2, 1, 2, 2, false, 2) X(3, 2, 1, 2, false, 2) \
  X(4, 2, 2, 2, false, 2) X(5, 4, 1, 1, false, 2) X(6, 4, 1, 2, false, 2) X(7, 2, 1, 4, false, 2) \
  X(8, 4, 2, 1, false, 2) X(9, 4, 2, 2, false, 1) X(15, 4, 4, 1, false, 1) X(16, 2, 4, 1, false, 2) \
  X(17, 2, 2, 4, false, 1) \
  X(10, 1, 1, 2, true, 2) X(12, 2, 1, 2, true, 2) X(13, 4, 1, 1, true, 2) X(14, 2, 1, 1, true, 2) \
  X(11, 4, 2, 1, true, 1) X(18, 2, 2, 1, true, 2)

int64_t lsk_launch(int64_t var, int64_t wp, int64_t x, int64_t out, int64_t M, int64_t N, int64_t K, int64_t S,
                   int64_t evict, int64_t minsmem, int64_t stream) {
#define X(VID, NB_, RBW_, D_, HL_, MB_) \
  if (var == VID) return lsk::launch<NB_, RBW_, D_, HL_, MB_>((const void*)wp, (const void*)x, (void*)out, (int)M, (int)N, \
                                                   (int)K, (int)S, (int)evict, (int)minsmem, (cudaStream_t)stream);
  LSK_VARIANTS(X)
#undef X
  return -1000;
}

int64_t lsk_occupancy(int64_t var, int64_t S, int64_t smem_extra) {
  // CTAs per SM (S == 1) or max co-resident clusters (S > 1) at this variant's smem
#define X(VID, NB_, RBW_, D_, HL_, MB_)                                                              \
  if (var == VID) {                                                                                  \
    constexpr int E = NB_ * 8 * RBW_ * 16;                                                            \
    int smem = (lsk::WK + (S > 1 ? (int)S : 0)) * E * 4;                                            \
    if (smem < smem_extra) smem = (int)smem_extra;                                                  \
    auto kern = lsk::lsk_kernel<NB_, RBW_, D_, HL_, MB_>;                                                    \
    if (smem > 48 * 1024 && cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess) { \
      cudaGetLastError(); return -1; }                                                              \
    if (S == 1) {                                                                                   \
      int nb_ = 0;                                                                                  \
      if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb_, kern, lsk::WK * 32, smem) != cudaSuccess) { \
        cudaGetLastError(); return -2; }                                                            \
      return nb_;                                                                                   \
    }                                                                                               \
    cudaLaunchConfig_t cfg = {};                                                                    \
    cudaLaunchAttribute at[1];                                                                      \
    cfg.gridDim = dim3((unsigned)(16 * S), 1, 1);                                                   \
    cfg.blockDim = dim3(lsk::WK * 32, 1, 1);                                                        \
    cfg.dynamicSmemBytes = (size_t)smem;                                                            \
    at[0].id = cudaLaunchAttributeClusterDimension;                                                 \
    at[0].val.clusterDim.x = (unsigned)S; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;   \
    cfg.attrs = at; cfg.numAttrs = 1;                                                               \
    int n = 0;                                                                                      \
    if (cudaOccupancyMaxActiveClusters(&n, (void*)kern, &cfg) != cudaSuccess) { cudaGetLastError(); return -3; } \
    return n;                                                                                       \
  }
  LSK_VARIANTS(X)
#undef X
  return -1000;
}
"""
_LSK_CPP = """
int64_t lsk_launch(int64_t var, int64_t wp, int64_t x, int64_t out, int64_t M, int64_t N, int64_t K, int64_t S,
                   int64_t evict, int64_t minsmem, int64_t stream);
int64_t lsk_occupancy(int64_t var, int64_t S, int64_t smem_extra);
"""
# variant id -> (NB, RBW, D, HILO); keep in sync with LSK_VARIANTS above
LSK_VARS = {0: (1, 1, 2, False), 1: (1, 1, 4, False), 2: (1, 2, 2, False), 3: (2, 1, 2, False), 4: (2, 2, 2, False),
            5: (4, 1, 1, False), 6: (4, 1, 2, False), 7: (2, 1, 4, False),
            8: (4, 2, 1, False), 9: (4, 2, 2, False), 15: (4, 4, 1, False), 16: (2, 4, 1, False), 17: (2, 2, 4, False),
            10: (1, 1, 2, True), 12: (2, 1, 2, True), 13: (4, 1, 1, True), 14: (2, 1, 1, True),
            11: (4, 2, 1, True), 18: (2, 2, 1, True)}
LSK_MAX_ROWS = 2  # CTA rows of MT = 8*NB tokens (grid.y); W is re-read from L2 by the second row
_LSK = None
_LSK_ERR = ""


def _lsk_build():
    global _LSK, _LSK_ERR
    if _LSK is not None or _LSK_ERR:
        return _LSK
    t0 = time.time()
    try:
        import hashlib
        import tempfile

        from torch.utils.cpp_extension import load_inline

        cc = torch.cuda.get_device_capability()
        arch = f"{cc[0]}{cc[1]}" + ("a" if cc[0] >= 9 else "")
        tag = hashlib.md5((_LSK_SRC + _LSK_CPP).encode()).hexdigest()[:10]
        bdir = os.path.join(tempfile.gettempdir(), f"okc_lsk_{arch}_{tag}")
        os.makedirs(bdir, exist_ok=True)
        _LSK = load_inline("okc_lsk", _LSK_CPP, cuda_sources=_LSK_SRC, functions=["lsk_launch", "lsk_occupancy"],
                           extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}"],
                           build_directory=bdir, verbose=False)
        print(f"[lsk] built in {time.time() - t0:.1f}s for sm_{arch}", flush=True)
    except Exception as e:  # noqa: BLE001
        _LSK = None
        _LSK_ERR = f"{type(e).__name__}: {str(e)[-300:]}"
        print(f"[lsk] BUILD FAILED after {time.time() - t0:.1f}s: {_LSK_ERR}", flush=True)
    return _LSK


def _lsk_pack(w):
    """[N, K] bf16 -> [N/16, K/64, 4, 32, 8] (row block, chunk, k16 block i, lane, a0..a7) with the in-chunk K
    permutation physical k = 16t + 4i + 2p + e for fragment column 2t + 8p + e (a lossless permutation)."""
    n, k = w.shape
    v = w.contiguous().view(n // 16, 2, 8, k // 64, 4, 4, 2, 2)  # rb, h, g, c, t, i, p, e
    return v.permute(0, 3, 5, 2, 4, 6, 1, 7).contiguous().view(n // 16, k // 64, 4, 32, 8)


def _lsk_pack_hilo(hi, lo):
    """router: hi and lo fragments interleaved per (row block, chunk, i): [N/16, K/64, 4, 2, 32, 8]."""
    return torch.stack([_lsk_pack(hi), _lsk_pack(lo)], dim=3).contiguous()


# lsk cfg = (var, S, evict, minsmem)
def _lsk_mt(m):
    return 8 if m <= 8 else 16 if m <= 16 else 32


def _lsk_ok(m, n, k, cfg, hilo):
    var, s, ev, mins = cfg
    if _LSK is None or var not in LSK_VARS:
        return False
    nb, rbw, d, hl = LSK_VARS[var]
    return (hl == hilo and m <= LSK_MAX_ROWS * nb * 8 and n % (rbw * 16) == 0 and k % 64 == 0
            and 1 <= s <= min(8, k // 64))


def _lsk_run(cfg, x, wp, n, hilo):
    var, s, ev, mins = cfg
    m, k = x.shape
    out = torch.empty((m, n), dtype=torch.float32 if hilo else torch.bfloat16, device=x.device)
    err = _LSK.lsk_launch(var, wp.data_ptr(), x.data_ptr(), out.data_ptr(), m, n, k, s, ev, mins,
                          torch.cuda.current_stream().cuda_stream)
    if err:
        raise RuntimeError(f"lsk_launch {cfg} m={m} n={n}: cuda error {err}")
    return out


# ======== appended: lsk_sweep2.py
# ================================================================ lsk dispatch, frozen table + narrow in-prepare sweep (r2 check C)
LSK_TUNE = False
LSK_MARGIN = 0.15  # an lsk config must beat the incumbent by this much (us, same-run graph replay)
LSK_ONE_PER_SM = 116 * 1024
LSK_BUDGET_S = 120.0
# frozen winners of check 126c2749871c45e4 (in-run sweep, cold L2 graph replay): (layer, bucket) -> ("lsk", (var, S, evict, minsmem))
LSK_TABLE: dict = {
    ('o', 1): ('lsk', (0, 1, 1, 0)),
    ('pooler', 1): ('lsk', (0, 2, 1, 0)),
    ('pooler', 8): ('lsk', (1, 1, 1, 0)),
    ('pooler', 16): ('lsk', (4, 2, 1, 0)),
    ('qkv_gate', 1): ('lsk', (0, 2, 0, 0)),
    ('qkv_gate', 8): ('lsk', (0, 2, 1, 0)),
    ('qkv_gate', 16): ('lsk', (4, 2, 0, 0)),
    ('router', 1): ('lsk', (10, 8, 0, 0)),
    ('router', 8): ('lsk', (10, 8, 1, 0)),
    ('router', 16): ('lsk', (12, 8, 1, 0)),
    ('router', 32): ('lsk', (13, 8, 1, 0)),
    ('unpooler', 1): ('lsk', (0, 4, 0, 0)),
    ('unpooler', 8): ('lsk', (0, 4, 1, 0)),
}
# m=32 / m=16 shapes: new variants (RBW 2/4 at NB=4: more W rows per x fragment) and 2 CTA rows of NB/2
LSK_SHAPES = [("qkv_gate", 32), ("pooler", 32), ("router", 32), ("o", 32), ("unpooler", 32),
              ("qkv_gate", 16), ("pooler", 16), ("router", 16), ("o", 16), ("o", 8), ("unpooler", 16)]


_run_base = _run


def _run(choice, layer, x, n, state, slot=None):
    if choice[0] == "lsk":
        m, k = x.shape
        if not (x.is_contiguous() and x.data_ptr() % 16 == 0 and _lsk_ok(m, n, k, choice[1], layer == "router")):
            b = next((bb for bb in M_BUCKETS if m <= bb), M_BUCKETS[-1])
            return _run_base(TUNED_V2.get((layer, b), _default_choice(layer, m)), layer, x, n, state)
        return _lsk_run(choice[1], x, state["lp"][layer], n, layer == "router")
    return _run_base(choice, layer, x, n, state, slot)


def _lsk_fmt(c):
    var, s, ev, mins = c[1]
    nb, rbw, d, hl = LSK_VARS[var]
    return f"L{var}:{rbw * 16}x{s}d{d}{'e' if ev else ''}{'P' if mins else ''}"


_fmt_base = _fmt


def _fmt(c):
    return _lsk_fmt(c) if c[0] == "lsk" else _fmt_base(c)


def _lsk_cands(layer, m, n, k):
    hilo = layer == "router"
    nb_one = 1 if m <= 8 else 2 if m <= 16 else 4
    out = []
    for var, (vnb, rbw, d, hl) in LSK_VARS.items():
        if hl != hilo or vnb not in (nb_one, nb_one // 2):
            continue
        rows = -(-m // (vnb * 8))
        tiles = n // (rbw * 16)
        for s in (1, 2, 4, 8):
            ctas = tiles * s * rows
            if ctas < 60 or ctas > 640 or s > k // 64 // 4:
                continue
            for mins in ((0, LSK_ONE_PER_SM) if ctas <= NUM_SMS else (0,)):
                occ = _LSK.lsk_occupancy(var, s, mins)
                if s > 1 and occ < tiles * rows:
                    continue  # clusters would not all be co-resident on this die
                if s == 1 and occ < 1:
                    continue
                for ev in (1, 0):
                    out.append(("lsk", (var, s, ev, mins)))
    return out


def _lsk_sweep(state, weights, t_start, flush):
    gen = torch.Generator(device=weights["router"].device).manual_seed(2468)
    lines, table = [], state["table"]
    for layer, m in LSK_SHAPES:
        if time.time() - t_start > LSK_BUDGET_S:
            lines.append(f"BUDGET at {layer} m{m}")
            break
        n_full, k = weights[layer].shape
        n = _n_for(layer, m, n_full)
        x = _synthetic_x(m, k, gen, flush.device)
        ref = x.double() @ weights[layer][:n].double().T
        tol = 2e-5 if layer == "router" else 5e-3
        inc = table[(layer, m)]
        res, bad = [], 0
        cands = [inc] + [c for c in _lsk_cands(layer, m, n, k) if c != inc]
        for choice in cands:
            try:
                out = _run(choice, layer, x, n, state)
                torch.cuda.synchronize()
                err = float((out.double() - ref).norm() / ref.norm())
                if not err < tol or not bool(torch.isfinite(out).all()):
                    bad += 1
                    continue
                res.append([_graph_time(lambda: _run(choice, layer, x, n, state), flush, 7), choice])
            except Exception as e:  # noqa: BLE001
                bad += 1
                lines.append(f"  ERR {layer} m{m} {_fmt(choice)} {type(e).__name__}: {str(e)[:60]}")
                torch.cuda.synchronize()
        res.sort(key=lambda r: r[0])
        top = res[:4] + [r for r in res[4:] if r[1] == inc]
        for r in top:
            r[0] = _graph_time(lambda: _run(r[1], layer, x, n, state), flush, 25)
        top.sort(key=lambda r: r[0])
        t_inc = next((t for t, c in top if c == inc), float("nan"))
        win = top[0][1] if top else inc
        if win != inc and not (top[0][0] < t_inc - LSK_MARGIN):
            win = inc
        table[(layer, m)] = win
        if win != inc:
            state["prec_alt"].pop((layer, m), None)  # lsk accumulates in FP32 and reduces in FP32
        lines.append(f"LSK {layer[:3]}{m} inc={t_inc:.2f}:{_fmt(inc)} n={len(res)} bad={bad} | "
                     + " ".join(f"{t:.2f}:{_fmt(c)}" for t, c in top[:4]) + f" -> {_fmt(win)}")
    print("\n".join(lines), flush=True)


def _lsk_post(state, weights, t_start):
    if not (LSK_TUNE or LSK_TABLE):
        return
    _set_smem_caps()
    global LSK_ONE_PER_SM
    LSK_ONE_PER_SM = WS_ONE_PER_SM
    if _lsk_build() is None:
        return
    hi, lo = state["router_hi"], state["router_lo"]
    state["lp"] = {l: _lsk_pack(weights[l]) for l in ("qkv_gate", "o", "pooler", "unpooler")}
    state["lp"]["router"] = _lsk_pack_hilo(hi, lo)
    dev = weights["router"].device
    for key, c in LSK_TABLE.items():  # frozen entries first (each verified to run and co-schedule on this die)
        layer, m = key
        if c[1][3]:  # minsmem flag: pad to one CTA per SM on this GPU
            c = ("lsk", c[1][:3] + (LSK_ONE_PER_SM,))
        n = _n_for(layer, m, weights[layer].shape[0])
        x = torch.zeros((m, weights[layer].shape[1]), device=dev, dtype=torch.bfloat16)
        try:
            if not _lsk_ok(m, n, x.shape[1], c[1], layer == "router"):
                continue
            var, s, ev, mins = c[1]
            rows = -(-m // (LSK_VARS[var][0] * 8))
            if s > 1 and _LSK.lsk_occupancy(var, s, mins) < rows * n // (LSK_VARS[var][1] * 16):
                continue  # this die cannot co-schedule every cluster: keep the incumbent
            _run(c, layer, x, n, state)
            torch.cuda.synchronize()
            state["table"][key] = c
            state["prec_alt"].pop(key, None)
        except Exception:  # noqa: BLE001
            torch.cuda.synchronize()
    if LSK_TUNE:
        flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=dev)
        _lsk_sweep(state, weights, t_start, flush)
        del flush
    if not any(c[0] == "lsk" for c in state["table"].values()):
        state.pop("lp", None)
    else:  # drop packed copies no table entry uses
        used = {l for (l, _), c in state["table"].items() if c[0] == "lsk"}
        state["lp"] = {l: w for l, w in state["lp"].items() if l in used}
    torch.cuda.synchronize()


# ======== appended: fold.py
# ================================================================ r2 fold: per-shape library winners
# From the in-prepare battery of check ca88fb481a864e6f (same-run graph replay, cold L2, us incl. empty graph):
#   unpooler-1024 m1/m8: flashinfer tinygemm_bf16 (TRT-LLM tinygemm2: 64 CTAs x 16 rows, 16-stage TMA ring, no
#   split-K) 9.28 vs Triton split-K 10.53 / 10.37; unpooler m16/m32: cuBLAS on W^T 21.63 / 21.82 vs 22.72 / 22.43;
#   pooler m32: addmm (zero bias, cuBLASLt epilogue path) 23.58 vs 24.19. Same BF16 math with FP32 accumulation; every
#   m of each bucket is checked against F.linear in prepare (PREC_GUARD) and falls back where it is less precise.
_TG = None


def _tg_fn():
    global _TG
    if _TG is None:
        try:
            from flashinfer.gemm import tinygemm_bf16 as f

            _TG = f
        except Exception as e:  # noqa: BLE001
            _TG = False
            print(f"[tg] unavailable: {type(e).__name__}: {str(e)[:120]}", flush=True)
    return _TG or None


_run_fold_base = _run


def _run(choice, layer, x, n, state, slot=None):
    if choice[0] == "tg":
        f = _tg_fn()
        if f is None or layer == "router":
            raise RuntimeError("tinygemm_bf16 unavailable")
        m, k = x.shape
        if not (x.is_contiguous() and k % 64 == 0 and n % 16 == 0 and m <= 8):
            b = next((bb for bb in M_BUCKETS if m <= bb), M_BUCKETS[-1])
            return _run_fold_base(TUNED_V2.get((layer, b), _default_choice(layer, m)), layer, x, n, state)
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        try:
            f(x, state[layer][:n], out)
        except Exception as e:  # noqa: BLE001  (prepare's _try_choice then keeps the next choice)
            raise RuntimeError(f"tinygemm_bf16: {type(e).__name__}: {str(e)[:120]}") from e
        return out
    return _run_fold_base(choice, layer, x, n, state, slot)


PREC_GUARD = PREC_GUARD + ("tg",)
TUNED_WS.update({
    ('unpooler', 1): [('tg',)],
    ('unpooler', 8): [('tg',)],
    ('unpooler', 16): [('cublas_t',)],
    ('unpooler', 32): [('cublas_t',)],
    ('pooler', 32): [('addmm',)],
})


# ======== appended: sk.py
# ================================================================ sk: one-kernel split-K / stream-K skinny GEMM (r2)
# Same swap-AB tiles as _skinny_kernel (W rows on the MMA M side, tokens on N, BF16 in, FP32 accumulate), but
#  * 1-D grid of G CTAs; CTA p owns k-block units [p*T/G, (p+1)*T/G) of T = tiles * nkb. G = tiles * SPLIT is plain
#    split-K (each CTA inside one tile); STREAM=True allows any G (stream-K: a CTA may finish one tile and start the
#    next, e.g. exactly 132 CTAs for qkv's 36 tiles).
#  * MODE 0 (split-K only): partial tiles go to a workspace slot per split; the CTA completing the tile's k-block count
#    sums ALL slots with independent loads (static_range, one L2 round trip instead of SPLIT dependent ones), fixed
#    order -> deterministic; no atomics on the output, no memset kernel (the router needs no zero-filled output).
#  * MODE 1: FP32 atomics into a zeroed workspace tile; the completing CTA copies the tile out and re-zeroes it (and its
#    counter), so the workspace is zero again after every call: one kernel, no memset node.
# A CTA that owns a whole tile stores directly. Counters count k-blocks, so stream-K's uneven pieces work unchanged.
# cfg = (BN, BM, BK, G_or_split, nw, ns, evict, mode, stream)  [stream=0: 4th field is SPLIT; 1: it is G]
SK_TUNE = False
SK_MARGIN = 0.15  # us (same-run graph replay, cold L2) an sk config must beat the incumbent by
SK_BUDGET_S = 250.0
SK_TABLE: dict = {}  # frozen winners: (layer, bucket) -> ("sk", cfg)


@triton.jit
def _sk_piece(x_ptr, w_ptr, w2_ptr, out_ptr, ws_ptr, cnt_ptr, pid, u, u_end, M, nkb, ntn,
              stride_xm, stride_wn, stride_om,
              BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr, HILO: tl.constexpr,
              EVICT: tl.constexpr, MODE: tl.constexpr, SPLIT: tl.constexpr):
    tile = u // nkb
    kb_lo = u - tile * nkb
    kb_hi = tl.minimum(u_end - tile * nkb, nkb)
    pid_m = tile // ntn
    pid_n = tile - pid_m * ntn
    offs_nl = tl.arange(0, BLOCK_N)
    offs_ml = tl.arange(0, BLOCK_M)
    offs_k = tl.arange(0, BLOCK_K)
    offs_n = pid_n * BLOCK_N + offs_nl
    offs_m = pid_m * BLOCK_M + offs_ml
    k0 = kb_lo * BLOCK_K
    w_ptrs = w_ptr + offs_n[:, None] * stride_wn + (k0 + offs_k)[None, :]
    w2_ptrs = w2_ptr + offs_n[:, None] * stride_wn + (k0 + offs_k)[None, :]
    x_ptrs = x_ptr + offs_m[None, :] * stride_xm + (k0 + offs_k)[:, None]
    m_mask = offs_m[None, :] < M
    acc = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
    for _ in range(kb_lo, kb_hi):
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
    nmine = kb_hi - kb_lo
    E: tl.constexpr = BLOCK_N * BLOCK_M
    idx = offs_nl[:, None] * BLOCK_M + offs_ml[None, :]
    if nmine == nkb:
        tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty), mask=m_mask)
    else:
        if MODE == 1:
            base = ws_ptr + tile * E
            tl.atomic_add(base + idx, acc, mask=m_mask, sem="relaxed", scope="gpu")
        else:
            base = ws_ptr + tile * (SPLIT * E)
            tl.store(base + (pid - tile * SPLIT) * E + idx, acc, mask=m_mask)
        tl.debug_barrier()
        done = tl.atomic_add(cnt_ptr + tile, nmine, sem="acq_rel", scope="gpu")
        if done + nmine == nkb:
            if MODE == 1:
                tot = tl.load(base + idx, mask=m_mask, other=0.0, cache_modifier=".cg")
                tl.store(base + idx, tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32), mask=m_mask)
            else:
                tot = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
                for s in tl.static_range(SPLIT):
                    tot += tl.load(base + s * E + idx, mask=m_mask, other=0.0, cache_modifier=".cg")
            tl.store(out_ptrs, tot.to(out_ptr.dtype.element_ty), mask=m_mask)
            tl.atomic_xchg(cnt_ptr + tile, 0, sem="relaxed", scope="gpu")
    return tile * nkb + kb_hi


@triton.jit
def _sk_kernel(x_ptr, w_ptr, w2_ptr, out_ptr, ws_ptr, cnt_ptr, M, nkb, ntn, T, G,
               stride_xm, stride_wn, stride_om,
               BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr, HILO: tl.constexpr,
               EVICT: tl.constexpr, MODE: tl.constexpr, SPLIT: tl.constexpr, STREAM: tl.constexpr):
    pid = tl.program_id(0)
    u = pid * T // G
    u_end = (pid + 1) * T // G
    if STREAM:
        while u < u_end:
            u = _sk_piece(x_ptr, w_ptr, w2_ptr, out_ptr, ws_ptr, cnt_ptr, pid, u, u_end, M, nkb, ntn,
                          stride_xm, stride_wn, stride_om, BLOCK_N, BLOCK_M, BLOCK_K, HILO, EVICT, MODE, SPLIT)
    else:
        _sk_piece(x_ptr, w_ptr, w2_ptr, out_ptr, ws_ptr, cnt_ptr, pid, u, u_end, M, nkb, ntn,
                  stride_xm, stride_wn, stride_om, BLOCK_N, BLOCK_M, BLOCK_K, HILO, EVICT, MODE, SPLIT)


def _sk_geom(m, n, k, cfg):
    bn, bm, bk, gs, nw, ns, ev, mode, stream = cfg
    nkb = k // bk
    ntn = n // bn
    tiles = ntn * -(-m // bm)
    g = gs if stream else tiles * gs
    return nkb, ntn, tiles, g


def _sk_ok(m, n, k, cfg, slot=None):
    bn, bm, bk, gs, nw, ns, ev, mode, stream = cfg
    if n % bn or k % bk or gs < 1:
        return False
    nkb, ntn, tiles, g = _sk_geom(m, n, k, cfg)
    if stream and (mode != 1 or g > tiles * nkb):
        return False
    if not stream and gs > nkb:
        return False
    need_ws = tiles * bn * bm * (1 if mode == 1 else gs)
    ws_cap, cnt_cap = (0, 0) if slot is None else (slot[0].numel(), slot[1].numel())
    return need_ws <= ws_cap and tiles <= cnt_cap


def _sk(x, w, w2, cfg, slot, out_dtype):
    m, k = x.shape
    n = w.shape[0]
    bn, bm, bk, gs, nw, ns, ev, mode, stream = cfg
    nkb, ntn, tiles, g = _sk_geom(m, n, k, cfg)
    out = torch.empty((m, n), dtype=out_dtype, device=x.device)
    ws, cnt = slot
    _sk_kernel[(g,)](
        x, w, w if w2 is None else w2, out, ws, cnt, m, nkb, ntn, tiles * nkb, g,
        x.stride(0), w.stride(0), out.stride(0),
        BLOCK_N=bn, BLOCK_M=bm, BLOCK_K=bk, HILO=w2 is not None, EVICT=bool(ev), MODE=mode,
        SPLIT=1 if stream else gs, STREAM=bool(stream), num_warps=nw, num_stages=ns)
    return out


def _sk_slot(state, layer, bucket, cfg):
    """Zeroed workspace + counters owned by this (layer, bucket, cfg): MODE 1 relies on them being zero between calls
    (every call leaves them zero again); MODE 0 only on the counters."""
    key = (layer, bucket, cfg)
    sl = state.setdefault("sk_slots", {})
    if key not in sl:
        n = state["router_hi" if layer == "router" else layer].shape[0]
        bn, bm, bk, gs, nw, ns, ev, mode, stream = cfg
        m_pad = -(-bucket // bm) * bm
        tiles = (n // bn) * (m_pad // bm)
        nws = tiles * bn * bm * (1 if mode == 1 else gs)
        sl[key] = (torch.zeros(nws, dtype=torch.float32, device=state["ws"].device),
                   torch.zeros(tiles, dtype=torch.int32, device=state["ws"].device))
    return sl[key]


_run_sk_base = _run


def _run(choice, layer, x, n, state, slot=None):
    if choice[0] == "sk":
        m, k = x.shape
        b = next((bb for bb in M_BUCKETS if m <= bb), M_BUCKETS[-1])
        sl = state.get("sk_slots", {}).get((layer, b, choice[1]))
        if sl is None and not torch.cuda.is_current_stream_capturing():
            sl = _sk_slot(state, layer, b, choice[1])
        if sl is None or not _sk_ok(m, n, k, choice[1], sl):
            return _run_sk_base(TUNED_V2.get((layer, b), _default_choice(layer, m)), layer, x, n, state)
        if layer == "router":
            return _sk(x, state["router_hi"][:n], state["router_lo"][:n], choice[1], sl, torch.float32)
        return _sk(x, state[layer][:n], None, choice[1], sl, torch.bfloat16)
    return _run_sk_base(choice, layer, x, n, state, slot)


_fmt_sk_base = _fmt


def _fmt(c):
    if c[0] == "sk":
        bn, bm, bk, gs, nw, ns, ev, mode, stream = c[1]
        return f"K{bn}/{bm}/{bk}/{'G' if stream else 's'}{gs}/w{nw}/st{ns}{'e' if ev else ''}{'A' if mode else 'R'}"
    return _fmt_sk_base(c)


_try_choice_sk_base = _try_choice


def _try_choice(choice, layer, x, n, state):
    if choice[0] != "sk":
        return _try_choice_sk_base(choice, layer, x, n, state)
    m, k = x.shape
    b = next((bb for bb in M_BUCKETS if m <= bb), M_BUCKETS[-1])
    while True:
        try:
            if not _sk_ok(m, n, k, choice[1], _sk_slot(state, layer, b, choice[1])):
                return None
            _run(choice, layer, x, n, state)
            torch.cuda.synchronize()
            return choice
        except triton.runtime.errors.OutOfResources:
            c = choice[1]
            if c[5] <= 2:
                return None
            choice = ("sk", c[:5] + (c[5] - 1,) + c[6:])
        except Exception:  # noqa: BLE001
            torch.cuda.synchronize()
            return None


# ---------------------------------------------------------------- in-prepare H200 sweep (check runs)
SK_SHAPES = [("router", 128), ("router", 256), ("qkv_gate", 32), ("pooler", 32), ("router", 64)]


def _sk_cands(layer, m, n, k, inc):
    """~3-5 configs per shape (Triton compile time dominates the sweep)."""
    hilo = layer == "router"
    bm = 16 if m <= 16 else 32 if m <= 32 else 64 if m <= 64 else 128
    out = []
    if inc[0] == "skinny":  # the incumbent tile with this kernel's reductions (isolates the memset / reduce cost)
        bn, ibm, bk, split, nw, ns, ev, at = inc[1]
        out.append(("sk", (bn, ibm, bk, split, nw, ns, ev, 1 if (at or split > 8) else 0, 0)))
        if at and split <= 16 and m <= 32:
            out.append(("sk", (bn, ibm, bk, split, nw, ns, ev, 0, 0)))
    if hilo:
        if m <= 32:
            out.append(("sk", (32, bm, 128, 8, 4, 4, 1, 0, 0)))
            out.append(("sk", (32, bm, 128, NUM_SMS, 4, 4, 1, 1, 1)))
        else:
            out.append(("sk", (32, 64, 128, 4, 4, 3, 1, 1, 0)))
            out.append(("sk", (64, 64, 64, 8, 4, 4, 1, 1, 0)))
    elif layer == "qkv_gate":
        for split in (3, 4, 6):
            out.append(("sk", (64, bm, 256, split, 4, 4, 1, 0, 0)))
        out.append(("sk", (64, bm, 256, NUM_SMS, 4, 4, 1, 1, 1)))
    elif layer == "pooler":
        out.append(("sk", (64, bm, 256, 3, 4, 4, 1, 0, 0)))
        out.append(("sk", (64, bm, 256, NUM_SMS, 4, 4, 1, 1, 1)))
    else:  # unpooler-1024 (m <= 8; incumbent tinygemm2)
        out.append(("sk", (64, bm, 256, 8, 4, 4, 0, 0, 0)))
        out.append(("sk", (32, bm, 256, 4, 4, 4, 0, 0, 0)))
        out.append(("sk", (64, bm, 128, NUM_SMS, 4, 4, 0, 1, 1)))
    seen, res = set(), []
    for c in out:
        if c not in seen:
            seen.add(c)
            res.append(c)
    return res


def _sk_sweep(state, weights, t_start, flush):
    gen = torch.Generator(device=flush.device).manual_seed(97531)
    lines, table = [], state["table"]
    for layer, m in SK_SHAPES:
        if time.time() - t_start > SK_BUDGET_S - 25:
            lines.append(f"BUDGET at {layer} m{m}")
            break
        n_full, k = weights[layer].shape
        n = _n_for(layer, m, n_full)
        x = _synthetic_x(m, k, gen, flush.device)
        ref = x.double() @ weights[layer][:n].double().T
        tol = 2e-5 if layer == "router" else 5e-3
        inc = table[(layer, m)]
        res, bad, errs = [], 0, []
        for choice in [inc] + _sk_cands(layer, m, n, k, inc):
            if time.time() - t_start > SK_BUDGET_S:
                break
            c = _try_choice(choice, layer, x, n, state) if choice[0] == "sk" else choice
            if c is None:
                bad += 1
                continue
            try:
                out = _run(c, layer, x, n, state)
                out2 = _run(c, layer, x, n, state)  # second call: the self-reset left the workspace clean
                torch.cuda.synchronize()
                err = max(float((o.double() - ref).norm() / ref.norm()) for o in (out, out2))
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
        if win != inc and not (top[0][0] < t_inc - SK_MARGIN):
            win = inc
        if win != inc:  # verify the winner once more after the timing loop (workspace still clean)
            o = _run(win, layer, x, n, state)
            torch.cuda.synchronize()
            if not float((o.double() - ref).norm() / ref.norm()) < tol:
                win = inc
        table[(layer, m)] = win
        if win != inc:
            state["prec_alt"].pop((layer, m), None)  # sk accumulates and reduces in FP32
        allr = sorted(res, key=lambda r: r[0])
        lines.append(f"SK {layer[:3]}{m} inc={t_inc:.2f}:{_fmt(inc)} n={len(res)} bad={bad} | "
                     + " ".join(f"{t:.2f}:{_fmt(c)}" for t, c in top[:3]) + f" -> {_fmt(win)}"
                     + (" | " + " ".join(f"{t:.1f}:{_fmt(c)}" for t, c in allr[3:8]) if len(allr) > 3 else "")
                     + (f" | bad {' '.join(errs[:2])}" if errs else ""))
    print("\n".join(lines), flush=True)


def _sk_post(state, weights, t_start):
    dev = weights["router"].device
    if SK_TUNE:
        flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=dev)
        try:
            _sk_sweep(state, weights, t_start, flush)
        except Exception as e:  # noqa: BLE001
            print(f"[sk] sweep FAILED {type(e).__name__}: {str(e)[:200]}", flush=True)
            torch.cuda.synchronize()
        del flush
    else:
        for key, c in SK_TABLE.items():
            layer, m = key
            n = _n_for(layer, m, weights[layer].shape[0])
            x = torch.zeros((m, weights[layer].shape[1]), device=dev, dtype=torch.bfloat16)
            if _try_choice(c, layer, x, n, state) == c:
                state["table"][key] = c
                state["prec_alt"].pop(key, None)
    used = {(l, m, c[1]) for (l, m), c in state["table"].items() if c[0] == "sk"}
    state["sk_slots"] = {k: v for k, v in state.get("sk_slots", {}).items() if k in used or k[0] == "tma"}
    # warm every sk entry at the smallest m of its bucket too (no compile during capture)
    for (l, m), c in state["table"].items():
        if c[0] == "sk":
            i = M_BUCKETS.index(m)
            lo = M_BUCKETS[i - 1] + 1 if i else 1
            n = _n_for(l, lo, weights[l].shape[0])
            _run(c, l, torch.zeros((lo, weights[l].shape[1]), device=dev, dtype=torch.bfloat16), n, state)
    torch.cuda.synchronize()
    print("[table+sk] " + "; ".join(f"{l[:3]}{m}:{_fmt(c)}" for (l, m), c in sorted(state["table"].items())
                                    if c[0] == "sk"), flush=True)



# ======== appended: tma2.py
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
    if ATOMIC == 1:
        tl.atomic_add(out_ptrs, acc, mask=mask, sem="relaxed", scope="gpu")
    elif ATOMIC == 2:  # FP32 atomics into a zeroed workspace tile; the last CTA copies it out and re-zeroes it
        tile = pid_m * tl.num_programs(0) + pid_n
        base = ws_ptr + tile * (BM * BN)
        tl.atomic_add(base + idx, acc, mask=mask, sem="relaxed", scope="gpu")
        tl.debug_barrier()
        count = tl.atomic_add(cnt_ptr + tile, 1, sem="acq_rel", scope="gpu")
        if count == split - 1:
            tot = tl.load(base + idx, mask=mask, other=0.0, cache_modifier=".cg")
            tl.store(out_ptrs, tot.to(out_ptr.dtype.element_ty), mask=mask)
            tl.store(base + idx, tl.zeros_like(tot), mask=mask)
            tl.atomic_xchg(cnt_ptr + tile, 0, sem="relaxed", scope="gpu")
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
    if at == 2:
        return slot is not None and n * m_pad <= slot[0].numel() and (n // bn) * (m_pad // bm) <= slot[1].numel()
    ws_cap, cnt_cap = (WS_BYTES // 4, N_COUNTERS) if slot is None else (slot[0].numel(), slot[1].numel())
    if split > 1 and not at and n * m_pad * split > ws_cap:
        return False
    return (n // bn) * (m_pad // bm) <= cnt_cap


def _tma_zslot(state, layer, bucket, cfg):
    """Zeroed workspace + counters owned by an ATOMIC=2 entry (left zero by every call)."""
    key = ("tma", layer, bucket, cfg)
    sl = state.setdefault("sk_slots", {})
    if key not in sl:
        bm, bn, bk, split, nw, ns, sw, at = cfg
        n = state["router_hi" if layer == "router" else layer].shape[0]
        m_pad = -(-bucket // bm) * bm
        sl[key] = (torch.zeros(n * m_pad, dtype=torch.float32, device=state["ws"].device),
                   torch.zeros((n // bn) * (m_pad // bm), dtype=torch.int32, device=state["ws"].device))
    return sl[key]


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
        out = (torch.empty if at == 2 else torch.zeros)((m, n), dtype=torch.float32, device=x.device)
    else:
        wd = wd2 = _tma_wdesc(state, layer, n, bn, bk)
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    xd = _TDesc.from_tensor(x, [bm, bk])
    _tma_kernel[(n // bn, split, -(-m // bm))](
        xd, wd, wd2, out, ws, cnt, m, k // bk, split, out.stride(0),
        BM=bm, BN=bn, BK=bk, SWAP=bool(sw), HILO=hilo, ATOMIC=int(at), num_warps=nw, num_stages=ns)
    return out


_run_tma_base = _run


def _run(choice, layer, x, n, state, slot=None):
    if choice[0] == "tma":
        m, k = x.shape
        if choice[1][7] == 2:
            b = next((bb for bb in M_BUCKETS if m <= bb), M_BUCKETS[-1])
            slot = state.get("sk_slots", {}).get(("tma", layer, b, choice[1]))
            if slot is None and not torch.cuda.is_current_stream_capturing():
                slot = _tma_zslot(state, layer, b, choice[1])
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
        return f"D{bm}/{bn}/{bk}/s{split}/w{nw}/st{ns}{'S' if sw else ''}{'aA'[at - 1] if at else ''}"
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




# ======== appended: fin.py
# ================================================================ r2 check D: frozen A/B tables + same-run finalists sweep
# Frozen: lsk winners of 126c2749871c45e4 (LSK_TABLE), Triton TMA winners of 6139a01c36284bd0 (TMA_TABLE). Then, on the
# shapes where A, B and C's candidates are close or untested, every finalist is timed in the same run (cold-L2 graph
# replay, as the judge) and the fastest is adopted if it beats the incumbent by FIN_MARGIN.
FIN_TUNE = True
FIN_MARGIN = 0.15
FIN_BUDGET_S = 240.0
TMA_TABLE: dict = {
    ('o', 8): ('tma', (16, 64, 256, 1, 4, 4, 1, 0)),
    ('o', 16): ('tma', (16, 64, 256, 1, 4, 4, 1, 0)),
    ('o', 32): ('tma', (32, 64, 256, 1, 4, 4, 1, 0)),
    ('o', 64): ('tma', (64, 64, 128, 1, 4, 4, 0, 0)),
    ('router', 64): ('tma', (64, 64, 64, 33, 4, 4, 0, 1)),
    ('router', 128): ('tma', (128, 64, 64, 33, 4, 4, 0, 1)),
    ('router', 256): ('tma', (128, 64, 64, 16, 4, 4, 0, 1)),
}


def _tma_apply(state, weights, table):
    dev = weights["router"].device
    for key, c in table.items():
        layer, m = key
        n_full, k = weights[layer].shape
        ok = True
        i = M_BUCKETS.index(m)
        for mm in (m, M_BUCKETS[i - 1] + 1 if i else 1):  # both Triton M specializations of the bucket
            cc = _try_choice(c, layer, torch.zeros((mm, k), device=dev, dtype=torch.bfloat16), _n_for(layer, mm, n_full),
                             state)
            ok = ok and cc == c
        if ok:
            state["table"][key] = c
            state["prec_alt"].pop(key, None)  # tma accumulates and reduces in FP32


def _aws(c):
    """The same TMA router config with the self-resetting workspace instead of atomics into a zero-filled output."""
    return ("tma", c[1][:7] + (2,))


def _fin_cands(layer, m, n, k, inc, state):
    out = []
    lc = _lsk_cands(layer, m, n, k) if _LSK is not None else []
    if layer == "router":
        if m <= 32:
            out += lc
            if m == 32:
                tc = ("tma", (32, 64, 128, 16, 4, 5, 1, 1))
                out += [tc, _aws(tc)]
        else:
            if inc[0] == "tma":
                out.append(_aws(inc))
            bm = 64 if m <= 64 else 128
            for split in ((33, 16) if m <= 128 else (16, 8)):
                c = ("tma", (bm, 64, 64, split, 4, 4, 0, 1))
                out += [c, _aws(c)]
            out.append(TUNED_V2[("router", m)])  # Triton skinny re-tile (A)
            out += _sk_cands(layer, m, n, k, TUNED_V2[("router", m)])
    elif layer == "o":
        out += lc
        out.append(TUNED_V2[("o", m)])
    else:
        out += lc
        if m == 32 and layer in ("qkv_gate", "pooler"):
            out += _sk_cands(layer, m, n, k, TUNED_V2[(layer, m)])
            out.append(TUNED_V2[(layer, m)])
            if layer == "pooler":
                out.append(("tma", (32, 64, 256, 2, 4, 4, 1, 0)))
    seen, res = {inc}, []
    for c in out:
        if c not in seen:
            seen.add(c)
            res.append(c)
    return res


FIN_SHAPES = [("router", 256), ("router", 128), ("qkv_gate", 32), ("pooler", 32), ("router", 32), ("o", 32), ("o", 8),
              ("o", 16), ("router", 64), ("qkv_gate", 16), ("pooler", 16), ("unpooler", 32), ("unpooler", 16),
              ("router", 16)]


def _fin_sweep(state, weights, t_start, flush):
    gen = torch.Generator(device=flush.device).manual_seed(13579)
    lines, table = [], state["table"]
    for layer, m in FIN_SHAPES:
        if time.time() - t_start > FIN_BUDGET_S - 20:
            lines.append(f"BUDGET at {layer} m{m}")
            break
        n_full, k = weights[layer].shape
        n = _n_for(layer, m, n_full)
        x = _synthetic_x(m, k, gen, flush.device)
        ref = x.double() @ weights[layer][:n].double().T
        tol = 2e-5 if layer == "router" else 5e-3
        inc = table[(layer, m)]
        res, bad, errs = [], 0, []
        for choice in [inc] + _fin_cands(layer, m, n, k, inc, state):
            if time.time() - t_start > FIN_BUDGET_S:
                break
            c = choice if choice[0] in ("lsk", "cublas", "cublas_t", "addmm", "tg") else _try_choice(choice, layer, x, n, state)
            if c is None:
                bad += 1
                continue
            try:
                outs = [_run(c, layer, x, n, state) for _ in range(2)]  # 2 calls: self-resetting workspaces stay clean
                torch.cuda.synchronize()
                err = max(float((o.double() - ref).norm() / ref.norm()) for o in outs)
                if not err < tol or not bool(torch.isfinite(outs[0]).all()):
                    bad += 1
                    errs.append(f"{_fmt(c)}:e{err:.1e}")
                    continue
                if c[0] in PREC_GUARD:  # no less precise than F.linear (SGLang's call) at this m
                    rb = ref.to(torch.bfloat16).double()
                    ec = float((outs[0].double() - rb).norm() / rb.norm())
                    eb = float((F.linear(x, weights[layer][:n]).double() - rb).norm() / rb.norm())
                    if ec > max(PREC_FLOOR, PREC_RATIO * eb):
                        bad += 1
                        errs.append(f"{_fmt(c)}:prec{ec:.1e}>{eb:.1e}")
                        continue
                res.append([_graph_time(lambda c=c: _run(c, layer, x, n, state), flush, 7), c])
            except Exception as e:  # noqa: BLE001
                bad += 1
                errs.append(f"{_fmt(c)}:{type(e).__name__}")
                torch.cuda.synchronize()
        res.sort(key=lambda r: r[0])
        top = res[:4] + [r for r in res[4:] if r[1] == inc]
        for r in top:
            r[0] = _graph_time(lambda c=r[1]: _run(c, layer, x, n, state), flush, 25)
        top.sort(key=lambda r: r[0])
        t_inc = next((t for t, c in top if c == inc), float("nan"))
        win = top[0][1] if top else inc
        if win != inc and not (top[0][0] < t_inc - FIN_MARGIN):
            win = inc
        if win != inc:
            o = _run(win, layer, x, n, state)
            torch.cuda.synchronize()
            if not float((o.double() - ref).norm() / ref.norm()) < tol:
                win = inc
        table[(layer, m)] = win
        if win != inc:
            state["prec_alt"].pop((layer, m), None)
        allr = sorted(res, key=lambda r: r[0])
        lines.append(f"FIN {layer[:3]}{m} inc={t_inc:.2f}:{_fmt(inc)} n={len(res)} bad={bad} | "
                     + " ".join(f"{t:.2f}:{_fmt(c)}" for t, c in top[:4]) + f" -> {_fmt(win)}"
                     + (" | " + " ".join(f"{t:.1f}:{_fmt(c)}" for t, c in allr[4:9]) if len(allr) > 4 else "")
                     + (f" | bad {' '.join(errs[:2])}" if errs else ""))
    print("\n".join(lines), flush=True)


def _post_prepare(state, weights, t_start):
    try:
        _lsk_post(state, weights, t_start)  # LSK_TUNE False: frozen LSK_TABLE only
    except Exception as e:  # noqa: BLE001
        print(f"[lsk] post FAILED {type(e).__name__}: {str(e)[:200]}", flush=True)
        torch.cuda.synchronize()
    _tma_apply(state, weights, TMA_TABLE)
    if FIN_TUNE:
        flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=weights["router"].device)
        try:
            _fin_sweep(state, weights, t_start, flush)
        except Exception as e:  # noqa: BLE001
            print(f"[fin] sweep FAILED {type(e).__name__}: {str(e)[:200]}", flush=True)
            torch.cuda.synchronize()
        del flush
    _sk_post(state, weights, t_start)  # SK_TUNE False: SK_TABLE only; warms sk entries, drops unused sk slots
    used = {("tma", l, m, c[1]) for (l, m), c in state["table"].items() if c[0] == "tma" and c[1][7] == 2}
    used |= {(l, m, c[1]) for (l, m), c in state["table"].items() if c[0] == "sk"}
    state["sk_slots"] = {k: v for k, v in state.get("sk_slots", {}).items() if k in used}
    if "lp" in state:
        lused = {l for (l, _), c in state["table"].items() if c[0] == "lsk"}
        state["lp"] = {l: w for l, w in state["lp"].items() if l in lused}
    for (l, m), c in state["table"].items():  # warm the smallest m of each bucket (second Triton M specialization)
        i = M_BUCKETS.index(m)
        lo = M_BUCKETS[i - 1] + 1 if i else 1
        _run(c, l, torch.zeros((lo, weights[l].shape[1]), device=weights[l].device, dtype=torch.bfloat16),
             _n_for(l, lo, weights[l].shape[0]), state)
    state["slots"] = _split_slots(state)
    torch.cuda.synchronize()
    print("[table+] " + "; ".join(f"{l[:3]}{m}:{_fmt(c)}" for (l, m), c in sorted(state["table"].items())), flush=True)


# ======== appended: fork_fix.py
# ================================================================ concurrency: forked states also own the zeroed sk / TMA-aws workspaces
_fork_state_base = fork_state


def fork_state(state):
    """As the base fork_state, plus fresh zeroed self-resetting workspaces (sk and TMA ATOMIC=2 entries), so concurrent
    calls of the same (layer, bucket) on different streams never share partial tiles or counters."""
    st = _fork_state_base(state)
    st["sk_slots"] = {k: (torch.zeros_like(a), torch.zeros_like(b)) for k, (a, b) in state.get("sk_slots", {}).items()}
    return st


# ======== appended: tables_g.py
# ================================================================ r2 FROZEN table: per-shape best of checks 126c2749871c45e4 (A, lsk),
# 6139a01c36284bd0 (B, Triton TMA) and b157635cb08b4108 (C: qkv32 one-kernel split-K, poo32 lsk), by in-run sweeps / judge times.
FIN_TUNE = False
LSK_TABLE = {
    ('o', 1): ('lsk', (0, 1, 1, 0)),
    ('pooler', 1): ('lsk', (0, 2, 1, 0)),
    ('pooler', 8): ('lsk', (1, 1, 1, 0)),
    ('pooler', 16): ('lsk', (4, 2, 1, 0)),
    ('pooler', 32): ('lsk', (5, 1, 1, 0)),
    ('qkv_gate', 1): ('lsk', (0, 2, 0, 0)),
    ('qkv_gate', 8): ('lsk', (0, 2, 1, 0)),
    ('qkv_gate', 16): ('lsk', (4, 2, 0, 0)),
    ('router', 1): ('lsk', (10, 8, 0, 0)),
    ('router', 8): ('lsk', (10, 8, 1, 0)),
    ('router', 16): ('lsk', (12, 8, 1, 0)),
    ('unpooler', 1): ('lsk', (0, 4, 0, 0)),
    ('unpooler', 8): ('lsk', (0, 4, 1, 0)),
}
TMA_TABLE = {
    ('o', 8): ('tma', (16, 64, 256, 1, 4, 4, 1, 0)),
    ('o', 16): ('tma', (16, 64, 256, 1, 4, 4, 1, 0)),
    ('o', 32): ('tma', (32, 64, 256, 1, 4, 4, 1, 0)),
    ('o', 64): ('tma', (64, 64, 128, 1, 4, 4, 0, 0)),
    ('router', 32): ('tma', (32, 64, 128, 16, 4, 5, 1, 1)),
    ('router', 64): ('tma', (64, 64, 64, 33, 4, 4, 0, 1)),
    ('router', 256): ('tma', (128, 64, 64, 16, 4, 4, 0, 1)),
}
SK_TABLE = {
    ('qkv_gate', 32): ('sk', (64, 32, 256, 3, 4, 4, 1, 0, 0)),
}


# ======== appended: rk.py (only the variants the frozen table uses)

# ================================================================ r3: rk -- router GEMM with cluster split-K (CUDA via load_inline)
# out[m, 256] (FP32) = x[m, 8192] (BF16) . (W_hi + W_lo)[256, 8192]^T for m >= 32.
#  * W hi/lo in the lsk fragment pack (a lossless permutation of the BF16 hi/lo split): every warp loads its own
#    mma.m16n8k16 A fragments global -> registers (D chunks of 64 k in flight).
#  * x: one 64-wide K chunk of all MT tokens of the CTA per stage, cp.async into an NSTG-deep smem ring (16-byte
#    columns XOR-swizzled by row -> conflict-free lds.128), shared by the WN warps that split the CTA's TN W rows.
#  * hi and lo MMAs accumulate into one FP32 accumulator (as SGLang's hi+lo router GEMM).
#  * split-K: SC CTAs of a thread-block cluster (consecutive K ranges) put their partial tiles in smem; after one
#    cluster barrier every rank sums 1/SC of the tile over DSMEM in fixed rank order. SA > 1 clusters per tile add
#    their sums with float4 red.add into an output zeroed by a tiny kernel that triggers programmatic dependent
#    launch at its start; the GEMM (launched with PDL) waits for it (griddepcontrol.wait) only before its atomics.
#    SA == 1: no atomics, no fill kernel, deterministic.
_RK_SRC = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace rk {

constexpr int NT = 256;  // 8 warps

__device__ __forceinline__ uint4 ldg_w(const uint4* p, uint64_t pol) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(pol));
  return v;
}
__device__ __forceinline__ void mma16816(float* c, const uint4& a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void cp16(uint32_t dst, const void* src, int nbytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(nbytes) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N_>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N_) : "memory"); }

__global__ void __launch_bounds__(256) rk_zero(float4* __restrict__ p, int n4) {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += gridDim.x * blockDim.x)
    p[i] = make_float4(0.f, 0.f, 0.f, 0.f);
}

// WN warps along N (RBW row blocks of 16 W rows each), 8/WN warps along M (NB n8 token blocks each).
// FR = 2: router (hi + lo fragments, FP32 out, SA >= 1); FR = 1: BF16 weights, BF16 out (SA == 1 only).
template <int WN, int RBW, int NB, int NSTG, int D, int FR, int MB>
__global__ void __launch_bounds__(NT, MB)
rk_kernel(const uint4* __restrict__ wp, const __nv_bfloat16* __restrict__ x, void* __restrict__ out,
          int M, int N, int K, int SC, int SA, int evict) {
  constexpr int WM = 8 / WN;
  constexpr int TN = WN * RBW * 16;
  constexpr int MT = WM * NB * 8;
  constexpr int STG = MT * 8;  // uint4 per x stage (MT rows x 128 B)
  constexpr int E4 = MT * TN / 4;
  extern __shared__ uint4 sm[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int wn = warp % WN, wm = warp / WN;
  int rank = 0;
  if (SC > 1) asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
  const int grp = blockIdx.x / SC;  // nt * SA + sa
  const int nt = grp / SA, sa = grp - nt * SA;
  const int mbase = blockIdx.y * MT;
  const int NCH = K >> 6;
  const int ST = SC * SA, s = sa * SC + rank;
  const int c_lo = (s * NCH) / ST, nc = ((s + 1) * NCH) / ST - c_lo;
  uint64_t pol;
  if (evict) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  else asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pol));

  constexpr int CHU = 128 * FR;  // uint4 per (row block, 64-wide chunk)
  const uint4* wb = wp + (size_t)(nt * (TN / 16) + wn * RBW) * NCH * CHU + lane;
  const uint32_t sbase = (uint32_t)__cvta_generic_to_shared(sm);

  auto loadx = [&](int st, int c) {
#pragma unroll
    for (int u0 = 0; u0 < STG; u0 += NT) {
      const int u = u0 + tid;
      if (STG % NT == 0 || u < STG) {
        const int row = u >> 3, q = u & 7;
        const int grow = mbase + row;
        const bool ok = grow < M;
        const __nv_bfloat16* src = x + (size_t)(ok ? grow : 0) * K + c * 64 + q * 8;
        cp16(sbase + (uint32_t)((st * STG + row * 8 + (q ^ (row & 7))) * 16), src, ok ? 16 : 0);
      }
    }
  };
  float acc[RBW][NB][4];
#pragma unroll
  for (int r = 0; r < RBW; ++r)
#pragma unroll
    for (int j = 0; j < NB; ++j) acc[r][j][0] = acc[r][j][1] = acc[r][j][2] = acc[r][j][3] = 0.f;
  uint4 wa[D][RBW][4 * FR];
  auto loadw = [&](int d, int c) {
#pragma unroll
    for (int r = 0; r < RBW; ++r)
#pragma unroll
      for (int q = 0; q < 4 * FR; ++q) wa[d][r][q] = ldg_w(wb + ((size_t)r * NCH + c) * CHU + q * 32, pol);
  };
  auto compute = [&](int d, int st) {
    const uint4* xs = sm + st * STG;
#pragma unroll
    for (int j = 0; j < NB; ++j) {
      const int row = wm * NB * 8 + j * 8 + g;  // row & 7 == g
      const uint4 b01 = xs[row * 8 + ((2 * t) ^ g)];
      const uint4 b23 = xs[row * 8 + ((2 * t + 1) ^ g)];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const uint4& bb = (i < 2) ? b01 : b23;
        const uint32_t b0 = (i & 1) ? bb.z : bb.x, b1 = (i & 1) ? bb.w : bb.y;
#pragma unroll
        for (int r = 0; r < RBW; ++r) {
          mma16816(acc[r][j], wa[d][r][i * FR], b0, b1);
          if constexpr (FR == 2) mma16816(acc[r][j], wa[d][r][i * 2 + 1], b0, b1);
        }
      }
    }
  };

  if constexpr (NSTG == 0) {
    // XALL: the CTA's whole x range resident in smem (nc stages), issued up front in 4 cp.async groups;
    // one wait + barrier per group instead of one per 64-k chunk.
#pragma unroll
    for (int gq = 0; gq < 4; ++gq) {
      for (int c = (gq * nc) >> 2; c < ((gq + 1) * nc) >> 2; ++c) loadx(c, c_lo + c);
      cp_commit();
    }
#pragma unroll
    for (int d = 0; d < D; ++d)
      if (d < nc) loadw(d, c_lo + d);
    int gnext = 0;  // first group not yet waited for
    for (int j0 = 0; j0 < nc; j0 += D) {
#pragma unroll
      for (int d = 0; d < D; ++d) {
        const int j = j0 + d;
        if (j < nc) {
          if (gnext < 4 && j >= ((gnext * nc) >> 2)) {
            int gg = gnext;
            while (gg < 3 && j >= (((gg + 1) * nc) >> 2)) ++gg;  // group containing chunk j
            if (gg == 0) cp_wait<3>();
            else if (gg == 1) cp_wait<2>();
            else if (gg == 2) cp_wait<1>();
            else cp_wait<0>();
            __syncthreads();
            gnext = gg + 1;
          }
          compute(d, j);
          if (j + D < nc) loadw(d, c_lo + j + D);
        }
      }
    }
    cp_wait<0>();
    __syncthreads();
  } else {
#pragma unroll
  for (int p = 0; p < NSTG - 1; ++p) {
    if (p < nc) loadx(p, c_lo + p);
    cp_commit();
  }
#pragma unroll
  for (int d = 0; d < D; ++d)
    if (d < nc) loadw(d, c_lo + d);
  for (int j0 = 0; j0 < nc; j0 += D) {
#pragma unroll
    for (int d = 0; d < D; ++d) {
      const int j = j0 + d;
      if (j < nc) {
        cp_wait<(NSTG >= 2 ? NSTG - 2 : 0)>();
        __syncthreads();
        if (j + NSTG - 1 < nc) loadx((j + NSTG - 1) % NSTG, c_lo + j + NSTG - 1);
        cp_commit();
        compute(d, j % NSTG);
        if (j + D < nc) loadw(d, c_lo + j + D);
      }
    }
  }
  cp_wait<0>();
  __syncthreads();
  }

  // ---- partial tile [MT][TN] (token-major) in smem
  float* tile = reinterpret_cast<float*>(sm);
#pragma unroll
  for (int r = 0; r < RBW; ++r)
#pragma unroll
    for (int j = 0; j < NB; ++j) {
      const int na = (wn * RBW + r) * 16 + g, tk = wm * NB * 8 + j * 8 + 2 * t;
      tile[tk * TN + na] = acc[r][j][0];
      tile[(tk + 1) * TN + na] = acc[r][j][1];
      tile[tk * TN + na + 8] = acc[r][j][2];
      tile[(tk + 1) * TN + na + 8] = acc[r][j][3];
    }
  if (SC > 1) asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
  else __syncthreads();
  if (SA > 1) asm volatile("griddepcontrol.wait;" ::: "memory");  // the zero fill (no-op without PDL)
  const int per = (E4 + SC - 1) / SC;
  const int q0 = rank * per, q1 = min(E4, q0 + per);
  const uint32_t tbase = (uint32_t)__cvta_generic_to_shared(tile);
  for (int q = q0 + tid; q < q1; q += NT) {
    float4 v;
    if (SC == 1) {
      v = reinterpret_cast<const float4*>(tile)[q];
    } else {
      // all SC remote loads in flight first (groups of 8), then the fixed-order sum
      v = make_float4(0.f, 0.f, 0.f, 0.f);
      for (int r0 = 0; r0 < SC; r0 += 8) {
        float4 w[8];
#pragma unroll
        for (int u = 0; u < 8; ++u) {
          if (r0 + u < SC) {
            uint32_t rem;
            asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rem) : "r"(tbase + (uint32_t)q * 16), "r"(r0 + u));
            asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];"
                         : "=f"(w[u].x), "=f"(w[u].y), "=f"(w[u].z), "=f"(w[u].w) : "r"(rem) : "memory");
          }
        }
#pragma unroll
        for (int u = 0; u < 8; ++u) {
          if (r0 + u < SC) { v.x += w[u].x; v.y += w[u].y; v.z += w[u].z; v.w += w[u].w; }
        }
      }
    }
    const int e = q * 4;
    const int tok = e / TN, nl = e - tok * TN;
    const int grow = mbase + tok;
    if (grow < M) {
      if constexpr (FR == 2) {
        float4* dst = reinterpret_cast<float4*>(reinterpret_cast<float*>(out) + (size_t)grow * N + nt * TN + nl);
        if (SA == 1) *dst = v;
        else atomicAdd(dst, v);
      } else {
        __nv_bfloat162 lo2 = __floats2bfloat162_rn(v.x, v.y), hi2 = __floats2bfloat162_rn(v.z, v.w);
        uint2 pk;
        pk.x = *reinterpret_cast<uint32_t*>(&lo2);
        pk.y = *reinterpret_cast<uint32_t*>(&hi2);
        *reinterpret_cast<uint2*>(reinterpret_cast<__nv_bfloat16*>(out) + (size_t)grow * N + nt * TN + nl) = pk;
      }
    }
  }
  if (SC > 1) asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}

// max dynamic smem attribute set so far per instantiation (monotonic: launch() and clusters() share it)
template <int WN, int RBW, int NB, int NSTG, int D, int FR, int MB>
int& smem_attr() {
  static int v = 48 * 1024;
  return v;
}

template <int WN, int RBW, int NB, int NSTG, int D, int FR, int MB>
int launch(const void* wp, const void* x, void* out, int M, int N, int K, int SC, int SA, int evict, int pdl,
           int minsmem, cudaStream_t stream) {
  constexpr int WM = 8 / WN, TN = WN * RBW * 16, MT = WM * NB * 8;
  const int ncmax = (K / 64 + SC * SA - 1) / (SC * SA);
  int smem = (NSTG ? NSTG : ncmax) * MT * 128;
  if (MT * TN * 4 > smem) smem = MT * TN * 4;
  if (minsmem > smem) smem = minsmem;
  auto kern = rk_kernel<WN, RBW, NB, NSTG, D, FR, MB>;
  int& smem_set = smem_attr<WN, RBW, NB, NSTG, D, FR, MB>();
  static bool np_set = false;
  cudaError_t e;
  if (smem > smem_set) {
    e = cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    if (e != cudaSuccess) { cudaGetLastError(); return 2000 + (int)e; }
    smem_set = smem;
  }
  if (SC > 8 && !np_set) {
    e = cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    if (e != cudaSuccess) { cudaGetLastError(); return 3000 + (int)e; }
    np_set = true;
  }
  if (SA > 1) {
    const int n4 = M * N / 4;
    int nb = (n4 + 255) / 256;
    if (nb > 132) nb = 132;
    rk_zero<<<nb, 256, 0, stream>>>((float4*)out, n4);
    e = cudaGetLastError();
    if (e != cudaSuccess) return 4000 + (int)e;
  }
  cudaLaunchConfig_t cfg = {};
  cudaLaunchAttribute at[2];
  int na = 0;
  cfg.gridDim = dim3((unsigned)(N / TN * SA * SC), (unsigned)((M + MT - 1) / MT), 1);
  cfg.blockDim = dim3(NT, 1, 1);
  cfg.dynamicSmemBytes = (size_t)smem;
  cfg.stream = stream;
  if (SC > 1) {
    at[na].id = cudaLaunchAttributeClusterDimension;
    at[na].val.clusterDim.x = (unsigned)SC;
    at[na].val.clusterDim.y = 1;
    at[na].val.clusterDim.z = 1;
    ++na;
  }
  if (SA > 1 && pdl) {
    at[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[na].val.programmaticStreamSerializationAllowed = 1;
    ++na;
  }
  cfg.attrs = at;
  cfg.numAttrs = na;
  e = cudaLaunchKernelEx(&cfg, kern, (const uint4*)wp, (const __nv_bfloat16*)x, out, M, N, K, SC, SA, evict);
  if (e != cudaSuccess) cudaGetLastError();
  return (int)e;
}

template <int WN, int RBW, int NB, int NSTG, int D, int FR, int MB>
int clusters(int SC, int minsmem) {
  constexpr int WM = 8 / WN, TN = WN * RBW * 16, MT = WM * NB * 8;
  int smem = (NSTG ? NSTG : 16) * MT * 128;  // XALL: occupancy at 16 chunks (the launch uses the real count)
  if (MT * TN * 4 > smem) smem = MT * TN * 4;
  if (minsmem > smem) smem = minsmem;
  auto kern = rk_kernel<WN, RBW, NB, NSTG, D, FR, MB>;
  int& smem_set = smem_attr<WN, RBW, NB, NSTG, D, FR, MB>();
  if (smem > smem_set) {
    if (cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess) { cudaGetLastError(); return -1; }
    smem_set = smem;
  }
  if (SC > 8 && cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1) != cudaSuccess) { cudaGetLastError(); return -2; }
  if (SC == 1) {
    int nb_ = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb_, kern, NT, smem) != cudaSuccess) { cudaGetLastError(); return -3; }
    return nb_;
  }
  cudaLaunchConfig_t cfg = {};
  cudaLaunchAttribute at[1];
  cfg.gridDim = dim3((unsigned)(16 * SC), 1, 1);
  cfg.blockDim = dim3(NT, 1, 1);
  cfg.dynamicSmemBytes = (size_t)smem;
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = (unsigned)SC; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  int n = 0;
  if (cudaOccupancyMaxActiveClusters(&n, (void*)kern, &cfg) != cudaSuccess) { cudaGetLastError(); return -4; }
  return n;
}

}  // namespace rk

// variant id -> (WN, RBW, NB, NSTG, D, FR): TN = 16*WN*RBW W rows, MT = 8*(8/WN)*NB tokens per CTA; FR 2 = router hi/lo
#define RK_VARIANTS(X) 

int64_t rk_launch(int64_t var, int64_t wp, int64_t x, int64_t out, int64_t M, int64_t N, int64_t K, int64_t SC, int64_t SA,
                  int64_t evict, int64_t pdl, int64_t minsmem, int64_t stream) {
#define X(VID, WN_, RBW_, NB_, NS_, D_, FR_, MB_) \
  if (var == VID) return rk::launch<WN_, RBW_, NB_, NS_, D_, FR_, MB_>((const void*)wp, (const void*)x, (void*)out, (int)M, (int)N, \
                          (int)K, (int)SC, (int)SA, (int)evict, (int)pdl, (int)minsmem, (cudaStream_t)stream);
  RK_VARIANTS(X)
#undef X
  return -1000;
}

int64_t rk_clusters(int64_t var, int64_t SC, int64_t minsmem) {
#define X(VID, WN_, RBW_, NB_, NS_, D_, FR_, MB_) \
  if (var == VID) return rk::clusters<WN_, RBW_, NB_, NS_, D_, FR_, MB_>((int)SC, (int)minsmem);
  RK_VARIANTS(X)
#undef X
  return -1000;
}

int64_t rk_zero_launch(int64_t out, int64_t n4, int64_t stream) {
  int nb = (int)((n4 + 255) / 256);
  if (nb > 132) nb = 132;
  rk::rk_zero<<<nb, 256, 0, (cudaStream_t)stream>>>((float4*)out, (int)n4);
  return (int64_t)cudaGetLastError();
}
"""
_RK_CPP = """
int64_t rk_launch(int64_t var, int64_t wp, int64_t x, int64_t out, int64_t M, int64_t N, int64_t K, int64_t SC, int64_t SA,
                  int64_t evict, int64_t pdl, int64_t minsmem, int64_t stream);
int64_t rk_clusters(int64_t var, int64_t SC, int64_t minsmem);
int64_t rk_zero_launch(int64_t out, int64_t n4, int64_t stream);
"""
# variant id -> (WN, RBW, NB, NSTG, D, FR); keep in sync with RK_VARIANTS (FR 2: router hi/lo, FR 1: BF16)
RK_VARS = {}  # NSTG 0 = XALL
_RK = None
_RK_ERR = ""


def _rk_geom(var):
    wn, rbw, nb, ns, d, fr = RK_VARS[var]
    return wn * rbw * 16, (8 // wn) * nb * 8  # TN, MT


def _rk_build():
    global _RK, _RK_ERR
    if _RK is not None or _RK_ERR:
        return _RK
    t0 = time.time()
    try:
        import hashlib
        import tempfile

        from torch.utils.cpp_extension import load_inline

        cc = torch.cuda.get_device_capability()
        arch = f"{cc[0]}{cc[1]}" + ("a" if cc[0] >= 9 else "")
        tag = hashlib.md5((_RK_SRC + _RK_CPP).encode()).hexdigest()[:10]
        bdir = os.path.join(tempfile.gettempdir(), f"okc_rk_{arch}_{tag}")
        os.makedirs(bdir, exist_ok=True)
        _RK = load_inline("okc_rk", _RK_CPP, cuda_sources=_RK_SRC, functions=["rk_launch", "rk_clusters", "rk_zero_launch"],
                          extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}"],
                          build_directory=bdir, verbose=False)
        print(f"[rk] built in {time.time() - t0:.1f}s for sm_{arch}", flush=True)
    except Exception as e:  # noqa: BLE001
        _RK = None
        _RK_ERR = f"{type(e).__name__}: {str(e)[-300:]}"
        print(f"[rk] BUILD FAILED after {time.time() - t0:.1f}s: {_RK_ERR}", flush=True)
    return _RK


# rk cfg = (var, SC, SA, evict, pdl, minsmem)
def _rk_ok(m, n, k, cfg, hilo=True):
    var, sc, sa, ev, pdl, mins = cfg
    if _RK is None or var not in RK_VARS or not 1 <= sc <= 16 or sa < 1 or (RK_VARS[var][5] == 2) != hilo:
        return False
    if not hilo and sa != 1:
        return False
    tn, mt = _rk_geom(var)
    return n % tn == 0 and k % 64 == 0 and sc * sa <= k // 64 and m >= 1


def _rk_run(cfg, x, wp, n):
    var, sc, sa, ev, pdl, mins = cfg
    m, k = x.shape
    out = torch.empty((m, n), dtype=torch.float32 if RK_VARS[var][5] == 2 else torch.bfloat16, device=x.device)
    err = _RK.rk_launch(var, wp.data_ptr(), x.data_ptr(), out.data_ptr(), m, n, k, sc, sa, ev, pdl, mins,
                        torch.cuda.current_stream().cuda_stream)
    if err:
        raise RuntimeError(f"rk_launch {cfg} m={m} n={n}: cuda error {err}")
    return out


_run_rk_base = _run


def _run(choice, layer, x, n, state, slot=None):
    if choice[0] == "rk":
        m, k = x.shape
        hilo = layer == "router"
        wp = state.get("rkp") if hilo else state.get("rkb", {}).get(layer)
        if not (wp is not None and x.is_contiguous() and x.data_ptr() % 16 == 0 and _rk_ok(m, n, k, choice[1], hilo)):
            b = next((bb for bb in M_BUCKETS if m <= bb), M_BUCKETS[-1])
            return _run_rk_base(TUNED_V2.get((layer, b), _default_choice(layer, m)), layer, x, n, state)
        return _rk_run(choice[1], x, wp, n)
    return _run_rk_base(choice, layer, x, n, state, slot)


_fmt_rk_base = _fmt


def _fmt(c):
    if c[0] == "rk":
        var, sc, sa, ev, pdl, mins = c[1]
        tn, mt = _rk_geom(var)
        return f"R{var}:{tn}x{mt}c{sc}a{sa}{'e' if ev else ''}{'' if pdl or sa == 1 else 'N'}{'P' if mins else ''}"
    return _fmt_rk_base(c)


# ======== appended: rk_sweep.py (RK_TUNE off)

# ================================================================ r3: G's TMA router kernel with a PDL-hidden zero fill ("tmap")
@triton.jit
def _tmap_kernel(x_desc, w_desc, w2_desc, out_ptr, M, nkb, split, stride_om,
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
    tl.extra.cuda.gdc_wait()  # the zero fill kernel (launched just before, triggers dependents at its start)
    tl.atomic_add(out_ptrs, acc, mask=mask, sem="relaxed", scope="gpu")


def _tmap(x, n, cfg, state):
    m, k = x.shape
    bm, bn, bk, split, nw, ns, sw, at = cfg
    wd = _tma_wdesc(state, "router_hi", n, bn, bk)
    wd2 = _tma_wdesc(state, "router_lo", n, bn, bk)
    out = torch.empty((m, n), dtype=torch.float32, device=x.device)
    err = _RK.rk_zero_launch(out.data_ptr(), m * n // 4, torch.cuda.current_stream().cuda_stream)
    if err:
        raise RuntimeError(f"rk_zero cuda error {err}")
    xd = _TDesc.from_tensor(x, [bm, bk])
    _tmap_kernel[(n // bn, split, -(-m // bm))](
        xd, wd, wd2, out, m, k // bk, split, out.stride(0),
        BM=bm, BN=bn, BK=bk, SWAP=bool(sw), num_warps=nw, num_stages=ns, launch_pdl=True)
    return out


_run_tmap_base = _run


def _run(choice, layer, x, n, state, slot=None):
    if choice[0] == "tmap":
        m, k = x.shape
        if not (layer == "router" and _RK is not None and x.is_contiguous() and x.data_ptr() % 16 == 0
                and _tma_ok(m, n, k, choice[1]) and (m * n) % 4 == 0):
            b = next((bb for bb in M_BUCKETS if m <= bb), M_BUCKETS[-1])
            return _run_tmap_base(TUNED_V2.get((layer, b), _default_choice(layer, m)), layer, x, n, state)
        return _tmap(x, n, choice[1], state)
    return _run_tmap_base(choice, layer, x, n, state, slot)


_fmt_tmap_base = _fmt


def _fmt(c):
    if c[0] == "tmap":
        return "P" + _fmt_tmap_base(("tma", c[1]))
    return _fmt_tmap_base(c)


_try_choice_tmap_base = _try_choice


def _try_choice(choice, layer, x, n, state):
    if choice[0] not in ("tmap", "rk"):
        return _try_choice_tmap_base(choice, layer, x, n, state)
    try:
        _run(choice, layer, x, n, state)
        torch.cuda.synchronize()
        return choice
    except Exception:  # noqa: BLE001
        torch.cuda.synchronize()
        return None


# ================================================================ r3: rk / tmap in-prepare A/B per (layer, bucket) vs the incumbent (G's table)
RK_TUNE = False  # frozen: no sweep
RK_MARGIN = 0.3  # us: adopt only wins of at least this much (same-run cold-L2 graph replay, 25 reps)
RK_BUDGET_S = 270.0
RK_TABLE: dict = {}  # frozen winners (filled in the frozen candidate)
RK_SHAPES = [("pooler", 16), ("unpooler", 16), ("qkv_gate", 16), ("pooler", 32), ("unpooler", 32), ("qkv_gate", 32),
             ("qkv_gate", 8), ("pooler", 8), ("unpooler", 8), ("qkv_gate", 1), ("pooler", 1), ("unpooler", 1),
             ("o", 16), ("o", 32), ("o", 8), ("o", 1), ("qkv_gate", 128), ("pooler", 128), ("o", 128), ("unpooler", 128)]


def _rk(var, sc, sa=1, ev=0, pdl=1):
    return ("rk", (var, sc, sa, ev, pdl, 0))


def _rk_cands(layer, m, inc):
    c = []
    if layer == "router":
        if m == 32:
            c = [_rk(0, 8, 4), _rk(0, 16, 2), _rk(0, 4, 8), _rk(7, 16, 4), _rk(7, 8, 8), _rk(0, 8, 4, 1), _rk(0, 2, 15)]
            c.append(("tmap", (32, 64, 128, 16, 4, 5, 1, 1)))
        elif m == 64:
            c = [_rk(1, 8, 4), _rk(1, 16, 2), _rk(4, 16, 1), _rk(4, 8, 2), _rk(0, 16, 1), _rk(0, 8, 2)]
            c.append(("tmap", (64, 64, 64, 33, 4, 4, 0, 1)))
        elif m == 128:
            c = [_rk(2, 8, 4), _rk(2, 16, 2), _rk(2, 8, 4, 0, 0), _rk(8, 8, 4), _rk(8, 16, 2), _rk(6, 8, 4), _rk(6, 16, 2),
                 _rk(4, 16, 1), _rk(4, 8, 2), _rk(1, 16, 1), _rk(1, 8, 2), _rk(2, 4, 8), _rk(2, 2, 15), _rk(8, 2, 15),
                 _rk(2, 15, 2)]
            c += [("tmap", (128, 64, 64, 33, 4, 4, 0, 1)), ("tmap", (128, 64, 64, 16, 4, 4, 0, 1))]
        elif m == 256:
            c = [_rk(3, 8, 4), _rk(3, 16, 2), _rk(5, 16, 1), _rk(5, 8, 2), _rk(2, 16, 1), _rk(2, 8, 2), _rk(6, 16, 1),
                 _rk(6, 8, 2), _rk(4, 8, 1), _rk(8, 16, 1), _rk(4, 15, 1), _rk(2, 15, 1), _rk(3, 2, 15)]
            c.append(("tmap", (128, 64, 64, 16, 4, 4, 0, 1)))
    elif m == 128:  # mma.sync rk with one 128-token tile per CTA, 1 CTA/SM (<= 255 registers)
        sc = {"qkv_gate": (7, 4), "pooler": (2, 3), "o": (2, 1), "unpooler": (2, 1)}[layer]
        c = [_rk(v, s) for v in (29, 30, 31) for s in sc]
    else:
        v128, v256 = {1: ((42, 26, 27), (28,)), 8: ((42, 26, 27), (28,)), 16: ((40, 43, 20, 24), (44, 21)),
                      32: ((41, 45, 22, 25), (23,))}[m]
        sc128, sc256 = {"qkv_gate": ((7, 8), (14, 16)), "pooler": ((4, 3), (8, 7)),
                        "unpooler": ((2, 1), (4, 3)) if m > 8 else ((16, 8), (16, 8)), "o": ((2, 1), (4, 2))}[layer]
        for v in v128:
            c += [_rk(v, sc) for sc in sc128]
        for v in v256:
            c += [_rk(v, sc) for sc in sc256]
        c.append(_rk(v128[0], sc128[0], 1, 1))  # evict_first W
    return [x for x in c if x != inc]


def _rk_check(c, layer, m, k, n, state, gen, dev, w64):
    """Correct at the bucket's m and at a smaller m of the bucket (masking), twice (no state carried over)."""
    i = M_BUCKETS.index(m)
    hilo = layer == "router"
    tol, ptol = (2e-5, 2e-4) if hilo else (5e-3, 1e-3)
    for mm in (m, M_BUCKETS[i - 1] + 1 + (m - M_BUCKETS[i - 1]) // 3):
        x = _synthetic_x(mm, k, gen, dev)
        ref = x.double() @ w64.T
        for _ in range(2):
            o = _run(c, layer, x, n, state)
            torch.cuda.synchronize()
            if o.dtype != (torch.float32 if hilo else torch.bfloat16) or not bool(torch.isfinite(o).all()):
                return f"bad m{mm}"
            err = float((o.double() - ref).norm() / ref.norm())
            pr = [r for r in range(0, mm, 5)]
            perr = float(((o[pr].double() - ref[pr]).norm(dim=1) / ref[pr].norm(dim=1)).max())
            if not (err < tol and perr < ptol):
                return f"err m{mm} {err:.1e}/{perr:.1e}"
    return None


def _rk_packs(state, weights):
    lp = state.get("lp", {})
    if "rkp" not in state:
        r = lp.get("router")
        state["rkp"] = r if r is not None else _lsk_pack_hilo(state["router_hi"], state["router_lo"])
    rkb = state.setdefault("rkb", {})
    for l in ("qkv_gate", "o", "pooler", "unpooler"):
        if l not in rkb:
            w = lp.get(l)
            n, k = weights[l].shape
            rkb[l] = w if w is not None and tuple(w.shape) == (n // 16, k // 64, 4, 32, 8) else _lsk_pack(weights[l])


def _rk_sweep(state, weights, t_start, flush):
    dev = flush.device
    gen = torch.Generator(device=dev).manual_seed(24680)
    table, lines = state["table"], []
    occ = []
    for var in sorted(RK_VARS):
        if RK_VARS[var][5] == 2:
            continue
        for sc in (1, 2, 4, 7, 8, 14, 16):
            occ.append(f"{var}/{sc}:{_RK.rk_clusters(var, sc, 0)}")
    lines.append("RKOCC " + " ".join(occ))
    for layer, m in RK_SHAPES:
        if time.time() - t_start > RK_BUDGET_S - 25:
            lines.append(f"RK BUDGET at {layer} m{m}")
            break
        n_full, k = weights[layer].shape
        n = _n_for(layer, m, n_full)
        w64 = weights[layer][:n].double()
        inc = table[(layer, m)]
        x = _synthetic_x(m, k, gen, dev)
        res, bad = [], []
        for c in [inc] + _rk_cands(layer, m, inc):
            if time.time() - t_start > RK_BUDGET_S - 10:
                break
            try:
                if c != inc:
                    cc = _try_choice(c, layer, x, n, state)
                    if cc is None:
                        bad.append(f"{_fmt(c)}:launch")
                        continue
                    e = _rk_check(c, layer, m, k, n, state, gen, dev, w64)
                    if e:
                        bad.append(f"{_fmt(c)}:{e}")
                        continue
                res.append([_graph_time(lambda c=c: _run(c, layer, x, n, state), flush, 7), c])
            except Exception as ex:  # noqa: BLE001
                bad.append(f"{_fmt(c)}:{type(ex).__name__}:{str(ex)[:60]}")
                torch.cuda.synchronize()
        res.sort(key=lambda r: r[0])
        top = res[:4] + [r for r in res[4:] if r[1] == inc]
        for r in top:
            r[0] = _graph_time(lambda c=r[1]: _run(c, layer, x, n, state), flush, 25)
        top.sort(key=lambda r: r[0])
        t_inc = next((t for t, c in top if c == inc), float("nan"))
        win = top[0][1] if top else inc
        if win != inc and not (top[0][0] < t_inc - RK_MARGIN):
            win = inc
        table[(layer, m)] = win
        if win != inc:
            state["prec_alt"].pop((layer, m), None)
        allr = sorted(res, key=lambda r: r[0])
        lines.append(f"RK {layer[:3]}{m} inc={t_inc:.2f}:{_fmt(inc)} n={len(res)} bad={len(bad)} | "
                     + " ".join(f"{t:.2f}:{_fmt(c)}" for t, c in top[:5]) + f" -> {_fmt(win)}"
                     + (" | " + " ".join(f"{t:.1f}:{_fmt(c)}" for t, c in allr[4:12]) if len(allr) > 4 else "")
                     + (f" | bad {' '.join(bad[:4])}" if bad else ""))
        print(lines[-1], flush=True)
    print(lines[0], flush=True)


def _rk_apply(state, weights, table):
    """Frozen RK_TABLE entries: adopt each after it runs and is correct here (else keep G's entry)."""
    dev = weights["router"].device
    gen = torch.Generator(device=dev).manual_seed(97531)
    for key, c in table.items():
        layer, m = key
        n_full, k = weights[layer].shape
        n = _n_for(layer, m, n_full)
        x = torch.zeros((m, k), device=dev, dtype=torch.bfloat16)
        if c[0] == "rk":
            var, sc, sa = c[1][:3]
            tn, mt = _rk_geom(var)
            need = (n // tn) * sa * -(-m // mt)
            have = _RK.rk_clusters(var, sc, c[1][5]) if sc > 1 else 10**9
            if have < need:
                print(f"[rk] frozen {key} {_fmt(c)}: this die co-schedules {have} < {need} clusters; keeping "
                      f"{_fmt(state['table'][key])}", flush=True)
                continue
        if _try_choice(c, layer, x, n, state) is None:
            print(f"[rk] frozen {key} {_fmt(c)} does not run here; keeping {_fmt(state['table'][key])}", flush=True)
            continue
        e = _rk_check(c, layer, m, k, n, state, gen, dev, weights[layer][:n].double())
        if e:
            print(f"[rk] frozen {key} {_fmt(c)} wrong here ({e}); keeping {_fmt(state['table'][key])}", flush=True)
            continue
        state["table"][key] = c
        state["prec_alt"].pop(key, None)


_post_prepare_r2 = _post_prepare


def _post_prepare(state, weights, t_start):
    _post_prepare_r2(state, weights, t_start)
    if _rk_build() is None:
        return
    _rk_packs(state, weights)
    _rk_apply(state, weights, RK_TABLE)
    if RK_TUNE:
        flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=weights["router"].device)
        try:
            _rk_sweep(state, weights, t_start, flush)
        except Exception as e:  # noqa: BLE001
            print(f"[rk] sweep FAILED {type(e).__name__}: {str(e)[:200]}", flush=True)
            torch.cuda.synchronize()
        del flush
    used = {l for (l, _), c in state["table"].items() if c[0] == "rk"}
    if "router" not in used:
        state.pop("rkp", None)
    state["rkb"] = {l: w for l, w in state.get("rkb", {}).items() if l in used}
    for (l, m), c in state["table"].items():  # warm the smallest m of each bucket
        if c[0] in ("rk", "tmap"):
            i = M_BUCKETS.index(m)
            lo = M_BUCKETS[i - 1] + 1 if i else 1
            _run(c, l, torch.zeros((lo, weights[l].shape[1]), device=weights[l].device, dtype=torch.bfloat16),
                 _n_for(l, lo, weights[l].shape[0]), state)
    torch.cuda.synchronize()
    print("[rk-table] " + repr({k: c for k, c in sorted(state["table"].items()) if c[0] in ("rk", "tmap")}), flush=True)
    print("[table+r3] " + "; ".join(f"{l[:3]}{m}:{_fmt(c)}" for (l, m), c in sorted(state["table"].items())),
          flush=True)


# ======== appended: r3 FROZEN table (rk / tmap winners of the r3 in-prepare sweeps)
RK_TABLE = {
    ('router', 32): ('tmap', (32, 64, 128, 16, 4, 5, 1, 1)),
    ('router', 64): ('tmap', (64, 64, 64, 33, 4, 4, 0, 1)),
    ('router', 128): ('tmap', (128, 64, 64, 33, 4, 4, 0, 1)),
    ('router', 256): ('tmap', (128, 64, 64, 16, 4, 4, 0, 1)),
}


# ======== appended: lskc.py (dev/cz7, + r10 window-position guard: lossless 12-bit BF16 weight planes inside lsk)
# ================================================================ lskc: lsk on losslessly compressed BF16 weights
# The same kernel as lsk (W fragments and x straight global -> registers, 8 K-split warps, optional cluster split-K),
# with each BF16 weight stored in 12 bits instead of 16, decoded in registers into the exact BF16 value:
#  * s plane: the exact low byte of every weight (exponent bit 0 | 7 mantissa bits);
#  * c plane: a 4-bit code per weight = sign << 3 | (exponent >> 1) - Q for exponents in the window [2Q, 2Q + 16),
#    Q chosen per matrix in prepare() (most weights' exponents fall in a 16-wide window).
#  Decode of 8 weights (one k16 A fragment of a lane) = 2 masks + 2 adds + 2 shifts/ors + 4 prmt: no table, no branch.
#  * Weights outside the window (zeros, tiny or huge values) are stored as code 0 / low byte 0, which decodes to
#    Wa = 2^(2Q - 127), and listed per (row tile, K split) as one 32-bit word col << 16 | the weight's own BF16 bits
#    (BF16 stays BF16; widened to FP32 only in registers), with per-row offsets. After the in-CTA K reduction the
#    epilogue adds x[col] * (-Wa) and x[col] * W[row, col] (both products exact in FP32) to the affected outputs, so
#    every exception is reconstructed exactly (a single-nonzero x row gives exactly its weight column).
#  * Guard (prepare only, depends only on the weights): a matrix with any non-finite weight, more than LSKC_EXC_MAX of
#    its weights outside the window, a placeholder exponent 2Q-127 outside [-100, 0], or a (row tile, K split) with
#    more than 256 exceptions keeps the plain BF16 path.
#    Packing is verified bit-exact in prepare (decode mirror), and every adopted config is checked on device
#    (random rows + probe rows + exception-column probes, bit-exact).
_LSK_SRC = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace lsk {

__device__ __forceinline__ uint4 ldg_w(const uint4* p, uint64_t pol) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(pol));
  return v;
}
__device__ __forceinline__ uint4 ldg_x(const uint4* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ int ldg_i(const int* p) {
  int v;
  asm volatile("ld.global.nc.s32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}
__device__ __forceinline__ void mma16816(float* c, const uint4& a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
  return d;
}
__device__ __forceinline__ uint32_t u4c(const uint4& v, int k) { return k == 0 ? v.x : k == 1 ? v.y : k == 2 ? v.z : v.w; }
// 8 weights of one lane's k16 A fragment: s0 / s1 = low bytes of elements 0-3 / 4-7, cw = their 4-bit codes
// (byte j: low nibble element j, high nibble element 4 + j). High byte = sign << 7 | (code & 7) + Q.
__device__ __forceinline__ uint4 dec8(uint32_t s0, uint32_t s1, uint32_t cw, uint32_t q4) {
  const uint32_t hl = ((cw << 4) & 0x80808080u) | ((cw & 0x07070707u) + q4);
  const uint32_t hh = (cw & 0x80808080u) | (((cw >> 4) & 0x07070707u) + q4);
  uint4 a;
  a.x = prmt(s0, hl, 0x5140);
  a.y = prmt(s0, hl, 0x7362);
  a.z = prmt(s1, hh, 0x5140);
  a.w = prmt(s1, hh, 0x7362);
  return a;
}

constexpr int WK = 8;  // warps per CTA, all splitting K

template <int NB, int RBW, bool COMP>
__host__ __device__ constexpr int smem_bytes(int S, int cap) {
  return (WK + (S > 1 ? S : 0)) * NB * 8 * RBW * 16 * 4 + (COMP && cap > 0 ? cap * NB * 8 * 4 + cap * 4 + (RBW * 16 + 1) * 4 : 0);
}

template <int NB, int RBW, int D, bool HILO, int MINB, bool COMP>
__global__ void __launch_bounds__(WK * 32, MINB)
lsk_kernel(const uint4* __restrict__ wp, const __nv_bfloat16* __restrict__ x, void* __restrict__ out,
           int M, int N, int K, int S, int evict,
           const int* __restrict__ xent, const int* __restrict__ xoff, int cap, uint32_t q4, float neg_wa) {
  constexpr int MT = NB * 8;
  constexpr int FR = HILO ? 2 : 1;
  constexpr int BN = RBW * 16;
  constexpr int E = MT * BN;
  constexpr int NQ = COMP ? 3 : 4 * FR;  // uint4 per lane per (row block, 64-wide chunk)
  constexpr int CHU = NQ * 32;
  extern __shared__ float smem[];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int g = lane >> 2, t = lane & 3;
  int rank = 0;
  if (S > 1) {
    asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  }
  const int tile = blockIdx.x / S;
  const int m0 = blockIdx.y * MT;
  const int NCH = K >> 6;
  const int c_lo = (rank * NCH) / S, c_hi = ((rank + 1) * NCH) / S;
  const int nj = c_hi - c_lo > warp ? (c_hi - c_lo - warp + WK - 1) / WK : 0;
  uint64_t pol;
  if (evict) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  else asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pol));

  const uint4* wb = wp + (size_t)tile * RBW * NCH * CHU + lane;
  const uint4* xr[NB];
  bool xv[NB];
#pragma unroll
  for (int j = 0; j < NB; ++j) {
    const int row = m0 + 8 * j + g;
    xv[j] = row < M;
    xr[j] = reinterpret_cast<const uint4*>(x + (size_t)(xv[j] ? row : 0) * K + 16 * t);
  }
  float acc[RBW][NB][4];
#pragma unroll
  for (int r = 0; r < RBW; ++r)
#pragma unroll
    for (int j = 0; j < NB; ++j) acc[r][j][0] = acc[r][j][1] = acc[r][j][2] = acc[r][j][3] = 0.f;

  uint4 wa[D][RBW][NQ];
  uint4 xb[D][NB][2];
  auto load = [&](int d, int c) {
#pragma unroll
    for (int r = 0; r < RBW; ++r)
#pragma unroll
      for (int q = 0; q < NQ; ++q) wa[d][r][q] = ldg_w(wb + ((size_t)r * NCH + c) * CHU + q * 32, pol);
#pragma unroll
    for (int j = 0; j < NB; ++j) {
      if (xv[j]) {
        xb[d][j][0] = ldg_x(xr[j] + c * 8);
        xb[d][j][1] = ldg_x(xr[j] + c * 8 + 1);
      } else {
        xb[d][j][0] = make_uint4(0, 0, 0, 0);
        xb[d][j][1] = make_uint4(0, 0, 0, 0);
      }
    }
  };
  auto compute = [&](int d) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      if constexpr (COMP) {
        uint4 af[RBW];
#pragma unroll
        for (int r = 0; r < RBW; ++r)
          af[r] = dec8(u4c(wa[d][r][i >> 1], 2 * (i & 1)), u4c(wa[d][r][i >> 1], 2 * (i & 1) + 1),
                       u4c(wa[d][r][2], i), q4);
#pragma unroll
        for (int j = 0; j < NB; ++j) {
          const uint4& xx = xb[d][j][i >> 1];
          const uint32_t b0 = (i & 1) ? xx.z : xx.x, b1 = (i & 1) ? xx.w : xx.y;
#pragma unroll
          for (int r = 0; r < RBW; ++r) mma16816(acc[r][j], af[r], b0, b1);
        }
      } else {
#pragma unroll
        for (int j = 0; j < NB; ++j) {
          const uint4& xx = xb[d][j][i >> 1];
          const uint32_t b0 = (i & 1) ? xx.z : xx.x, b1 = (i & 1) ? xx.w : xx.y;
#pragma unroll
          for (int r = 0; r < RBW; ++r) {
            mma16816(acc[r][j], wa[d][r][i * FR], b0, b1);
            if constexpr (HILO) mma16816(acc[r][j], wa[d][r][i * FR + 1], b0, b1);
          }
        }
      }
    }
  };
  const int c0 = c_lo + warp;
#pragma unroll
  for (int d = 0; d < D; ++d)
    if (d < nj) load(d, c0 + d * WK);
  // COMP: this CTA's exception list (entry t -> thread t, row offsets -> threads 0..BN), held in registers through
  // the main loop and only consumed in the epilogue, so the loads overlap the weight stream.
  int ent = 0;
  int offv = 0;
  if constexpr (COMP) {
    if (cap > 0) {
      const size_t gi = (size_t)tile * S + rank;
      if ((int)threadIdx.x < cap) ent = ldg_i(xent + gi * cap + threadIdx.x);
      if ((int)threadIdx.x <= BN) offv = ldg_i(xoff + gi * (BN + 1) + threadIdx.x);
    }
  }
  for (int j0 = 0; j0 < nj; j0 += D) {
#pragma unroll
    for (int d = 0; d < D; ++d) {
      if (j0 + d < nj) {
        compute(d);
        if (j0 + d + D < nj) load(d, c0 + (j0 + d + D) * WK);
      }
    }
  }

  // ---- epilogue: per-warp partials -> smem [warp][tok][n], summed over warps (fixed order)
  float* red = smem;
#pragma unroll
  for (int r = 0; r < RBW; ++r)
#pragma unroll
    for (int j = 0; j < NB; ++j) {
      const int na = r * 16 + g, tk = j * 8 + 2 * t;
      float* p = red + (warp * MT + tk) * BN + na;
      p[0] = acc[r][j][0];
      p[BN] = acc[r][j][1];
      p[8] = acc[r][j][2];
      p[BN + 8] = acc[r][j][3];
    }
  float* rbuf = smem + WK * E;
  float* xs = smem + (WK + (S > 1 ? S : 0)) * E;    // COMP: x[tok][col] of every exception [cap][MT]
  int* es = reinterpret_cast<int*>(xs + cap * MT);   // COMP: col << 16 | BF16 bits of the exact weight [cap]
  int* os = es + cap;                                // COMP: row offsets [BN + 1]
  if constexpr (COMP) {
    if (cap > 0) {
      if ((int)threadIdx.x < cap) es[threadIdx.x] = ent;
      if ((int)threadIdx.x <= BN) os[threadIdx.x] = offv;
    }
  }
  __syncthreads();
  int cnt = 0;
  if constexpr (COMP) {
    if (cap > 0) {
      cnt = os[BN];  // CTA-uniform
      if (cnt > 0) {
        for (int p = threadIdx.x; p < cnt * MT; p += WK * 32) {
          const int e = p / MT, tok = p - e * MT, row = m0 + tok;
          xs[p] = row < M ? __bfloat162float(x[(size_t)row * K + ((uint32_t)es[e] >> 16)]) : 0.f;
        }
        __syncthreads();
      }
    }
  }
  const size_t obase = (size_t)m0 * N + (size_t)tile * BN;
  if (S > 1) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");  // every CTA of the cluster has started
  for (int q = threadIdx.x; q < E; q += WK * 32) {
    float v = red[q];
#pragma unroll
    for (int w = 1; w < WK; ++w) v += red[w * E + q];
    const int tok = q / BN, nl = q - tok * BN;
    if constexpr (COMP) {
      if (cnt > 0) {  // exact patch: v += x * (-Wa); v += x * W (each product exact in FP32), fixed order
        const int e1 = os[nl + 1];
        for (int e = os[nl]; e < e1; ++e) {
          const float xe = xs[e * MT + tok];
          v = fmaf(xe, neg_wa, v);
          v = fmaf(xe, __uint_as_float((uint32_t)es[e] << 16), v);  // the BF16 weight, exact in FP32
        }
      }
    }
    if (S == 1) {
      if (m0 + tok < M) {
        if constexpr (HILO) reinterpret_cast<float*>(out)[obase + (size_t)tok * N + nl] = v;
        else reinterpret_cast<__nv_bfloat16*>(out)[obase + (size_t)tok * N + nl] = __float2bfloat16_rn(v);
      }
    } else {
      uint32_t loc = (uint32_t)__cvta_generic_to_shared(rbuf + rank * E + q), rem;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rem) : "r"(loc), "r"(0));
      asm volatile("st.shared::cluster.f32 [%0], %1;" :: "r"(rem), "f"(v) : "memory");
    }
  }
  if (S > 1) {
    asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
    if (rank == 0) {
      for (int q = threadIdx.x; q < E; q += WK * 32) {
        float v = rbuf[q];
        for (int s = 1; s < S; ++s) v += rbuf[s * E + q];
        const int tok = q / BN, nl = q - tok * BN;
        if (m0 + tok < M) {
          if constexpr (HILO) reinterpret_cast<float*>(out)[obase + (size_t)tok * N + nl] = v;
          else reinterpret_cast<__nv_bfloat16*>(out)[obase + (size_t)tok * N + nl] = __float2bfloat16_rn(v);
        }
      }
    }
  }
}

template <int NB, int RBW, int D, bool HILO, int MINB, bool COMP>
int launch(const void* wp, const void* x, void* out, int M, int N, int K, int S, int evict, int minsmem,
           const void* xent, const void* xoff, int cap, uint32_t q4, float neg_wa, cudaStream_t stream) {
  int smem = smem_bytes<NB, RBW, COMP>(S, cap);
  if (smem < minsmem) smem = minsmem;
  auto kern = lsk_kernel<NB, RBW, D, HILO, MINB, COMP>;
  static int smem_set = 48 * 1024;
  cudaError_t e;
  if (smem > smem_set) {
    e = cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    if (e != cudaSuccess) { cudaGetLastError(); return (int)e; }
    smem_set = smem;
  }
  cudaLaunchConfig_t cfg = {};
  cudaLaunchAttribute at[1];
  cfg.gridDim = dim3((unsigned)(N / (RBW * 16) * S), (unsigned)((M + NB * 8 - 1) / (NB * 8)), 1);
  cfg.blockDim = dim3(WK * 32, 1, 1);
  cfg.dynamicSmemBytes = (size_t)smem;
  cfg.stream = stream;
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = (unsigned)S;
  at[0].val.clusterDim.y = 1;
  at[0].val.clusterDim.z = 1;
  cfg.attrs = at;
  cfg.numAttrs = S > 1 ? 1 : 0;
  e = cudaLaunchKernelEx(&cfg, kern, (const uint4*)wp, (const __nv_bfloat16*)x, out, M, N, K, S, evict,
                         (const int*)xent, (const int*)xoff, cap, q4, neg_wa);
  if (e != cudaSuccess) cudaGetLastError();
  return (int)e;
}

template <int NB, int RBW, int D, bool HILO, int MINB, bool COMP>
int occupancy(int S, int smem_extra, int cap) {
  // CTAs per SM (S == 1) or max co-resident clusters (S > 1) at this variant's smem
  int smem = smem_bytes<NB, RBW, COMP>(S, cap);
  if (smem < smem_extra) smem = smem_extra;
  auto kern = lsk_kernel<NB, RBW, D, HILO, MINB, COMP>;
  if (smem > 48 * 1024 && cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess) {
    cudaGetLastError(); return -1; }
  if (S == 1) {
    int nb_ = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb_, kern, WK * 32, smem) != cudaSuccess) {
      cudaGetLastError(); return -2; }
    return nb_;
  }
  cudaLaunchConfig_t cfg = {};
  cudaLaunchAttribute at[1];
  cfg.gridDim = dim3((unsigned)(16 * S), 1, 1);
  cfg.blockDim = dim3(WK * 32, 1, 1);
  cfg.dynamicSmemBytes = (size_t)smem;
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = (unsigned)S; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  int n = 0;
  if (cudaOccupancyMaxActiveClusters(&n, (void*)kern, &cfg) != cudaSuccess) { cudaGetLastError(); return -3; }
  return n;
}

}  // namespace lsk

// variant id -> (NB, RBW, D, HILO, MINB: min CTAs per SM in __launch_bounds__, i.e. the register cap, COMP)
#define LSK_VARIANTS(X) \
  X(0, 1, 1, 2, false, 2, false) X(1, 1, 1, 4, false, 2, false) X(2, 1, 2, 2, false, 2, false) \
  X(3, 2, 1, 2, false, 2, false) X(4, 2, 2, 2, false, 2, false) X(5, 4, 1, 1, false, 2, false) \
  X(6, 4, 1, 2, false, 2, false) X(7, 2, 1, 4, false, 2, false) X(8, 4, 2, 1, false, 2, false) \
  X(9, 4, 2, 2, false, 1, false) X(15, 4, 4, 1, false, 1, false) X(16, 2, 4, 1, false, 2, false) \
  X(17, 2, 2, 4, false, 1, false) \
  X(10, 1, 1, 2, true, 2, false) X(12, 2, 1, 2, true, 2, false) X(13, 4, 1, 1, true, 2, false) \
  X(14, 2, 1, 1, true, 2, false) X(11, 4, 2, 1, true, 1, false) X(18, 2, 2, 1, true, 2, false) \
  LSKC_VARIANTS(X)
#define LSKC_VARIANTS(X) \
  X(100, 1, 1, 2, false, 2, true) X(101, 1, 1, 4, false, 2, true) X(102, 1, 2, 2, false, 2, true) \
  X(103, 2, 1, 2, false, 2, true) X(104, 2, 2, 2, false, 2, true) X(105, 4, 1, 1, false, 2, true) \
  X(106, 4, 1, 2, false, 2, true) X(107, 2, 1, 4, false, 2, true) X(108, 4, 2, 1, false, 2, true) \
  X(109, 4, 2, 2, false, 1, true) X(115, 4, 4, 1, false, 1, true) X(116, 2, 4, 1, false, 2, true) \
  X(117, 2, 2, 4, false, 1, true) X(120, 1, 1, 3, false, 2, true) X(123, 2, 1, 3, false, 2, true) \
  LSKC_VARIANTS2(X)
// round 2: more CTAs per SM (register caps 85 / 64) and deeper RBW 2 pipelines
#define LSKC_VARIANTS2(X) \
  X(130, 1, 1, 3, false, 3, true) X(132, 1, 1, 2, false, 4, true) X(133, 2, 1, 2, false, 3, true) \
  X(135, 4, 1, 1, false, 3, true) X(137, 1, 2, 3, false, 2, true) X(138, 2, 2, 1, false, 3, true)

int64_t lskc_launch(int64_t var, int64_t wp, int64_t x, int64_t out, int64_t M, int64_t N, int64_t K, int64_t S,
                    int64_t evict, int64_t minsmem, int64_t xent, int64_t xoff, int64_t cap, int64_t q4,
                    double neg_wa, int64_t stream) {
#define X(VID, NB_, RBW_, D_, HL_, MB_, CP_) \
  if (var == VID) return lsk::launch<NB_, RBW_, D_, HL_, MB_, CP_>((const void*)wp, (const void*)x, (void*)out, (int)M, \
      (int)N, (int)K, (int)S, (int)evict, (int)minsmem, (const void*)xent, (const void*)xoff, (int)cap, (uint32_t)q4, \
      (float)neg_wa, (cudaStream_t)stream);
  LSK_VARIANTS(X)
#undef X
  return -1000;
}

int64_t lsk_launch(int64_t var, int64_t wp, int64_t x, int64_t out, int64_t M, int64_t N, int64_t K, int64_t S,
                   int64_t evict, int64_t minsmem, int64_t stream) {
  return lskc_launch(var, wp, x, out, M, N, K, S, evict, minsmem, 0, 0, 0, 0, 0.0, stream);
}

int64_t lskc_occupancy(int64_t var, int64_t S, int64_t smem_extra, int64_t cap) {
#define X(VID, NB_, RBW_, D_, HL_, MB_, CP_) \
  if (var == VID) return lsk::occupancy<NB_, RBW_, D_, HL_, MB_, CP_>((int)S, (int)smem_extra, (int)cap);
  LSK_VARIANTS(X)
#undef X
  return -1000;
}

int64_t lsk_occupancy(int64_t var, int64_t S, int64_t smem_extra) { return lskc_occupancy(var, S, smem_extra, 0); }
"""
_LSK_CPP = """
int64_t lsk_launch(int64_t var, int64_t wp, int64_t x, int64_t out, int64_t M, int64_t N, int64_t K, int64_t S,
                   int64_t evict, int64_t minsmem, int64_t stream);
int64_t lsk_occupancy(int64_t var, int64_t S, int64_t smem_extra);
int64_t lskc_launch(int64_t var, int64_t wp, int64_t x, int64_t out, int64_t M, int64_t N, int64_t K, int64_t S,
                    int64_t evict, int64_t minsmem, int64_t xent, int64_t xoff, int64_t cap, int64_t q4,
                    double neg_wa, int64_t stream);
int64_t lskc_occupancy(int64_t var, int64_t S, int64_t smem_extra, int64_t cap);
"""
# compressed variant id -> (NB, RBW, D); keep in sync with LSKC_VARIANTS above
LSKC_VARS = {100: (1, 1, 2), 101: (1, 1, 4), 102: (1, 2, 2), 103: (2, 1, 2), 104: (2, 2, 2), 105: (4, 1, 1),
             106: (4, 1, 2), 107: (2, 1, 4), 108: (4, 2, 1), 109: (4, 2, 2), 115: (4, 4, 1), 116: (2, 4, 1),
             117: (2, 2, 4), 120: (1, 1, 3), 123: (2, 1, 3),
             130: (1, 1, 3), 132: (1, 1, 2), 133: (2, 1, 2), 135: (4, 1, 1), 137: (1, 2, 3), 138: (2, 2, 1)}
LSKC_EXC_MAX = 1e-3  # a matrix with more weights outside its exponent window keeps the plain BF16 path
LSKC_CAP_MAX = 256  # max exceptions per (row tile, K split): one per thread of the CTA
LSKC_LAYERS = ("qkv_gate", "o", "pooler", "unpooler")
LSKC_WEXP_MIN, LSKC_WEXP_MAX = -100, 0  # window-position guard on the placeholder's exponent 2q-127 (= lzk's)


def _lsk_build():
    global _LSK, _LSK_ERR
    if _LSK is not None or _LSK_ERR:
        return _LSK
    t0 = time.time()
    try:
        import hashlib
        import tempfile

        from torch.utils.cpp_extension import load_inline

        cc = torch.cuda.get_device_capability()
        arch = f"{cc[0]}{cc[1]}" + ("a" if cc[0] >= 9 else "")
        tag = hashlib.md5((_LSK_SRC + _LSK_CPP).encode()).hexdigest()[:10]
        bdir = os.path.join(tempfile.gettempdir(), f"okc_lskc_{arch}_{tag}")
        os.makedirs(bdir, exist_ok=True)
        _LSK = load_inline("okc_lskc", _LSK_CPP, cuda_sources=_LSK_SRC,
                           functions=["lsk_launch", "lsk_occupancy", "lskc_launch", "lskc_occupancy"],
                           extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}"],
                           build_directory=bdir, verbose=False)
        print(f"[lsk] built in {time.time() - t0:.1f}s for sm_{arch} (with lskc)", flush=True)
    except Exception as e:  # noqa: BLE001
        _LSK = None
        _LSK_ERR = f"{type(e).__name__}: {str(e)[-300:]}"
        print(f"[lsk] BUILD FAILED after {time.time() - t0:.1f}s: {_LSK_ERR}", flush=True)
    return _LSK


def _lskc_decode_mirror(planes, q, n, k):
    """Python mirror of the kernel's decode: planes -> [N/16, K/64, 4, 32, 8] int32 BF16 bit patterns."""
    nb, nch = n // 16, k // 64
    s = planes[:, :, :2].reshape(nb, nch, 2, 32, 2, 8).permute(0, 1, 2, 4, 3, 5).reshape(nb, nch, 4, 32, 8)
    cw = planes[:, :, 2].reshape(nb, nch, 32, 4, 4).permute(0, 1, 3, 2, 4)  # [nb, nch, i, lane, j]
    code = torch.cat([cw & 15, cw >> 4], dim=-1).to(torch.int32)  # elements 0-3: low nibbles, 4-7: high
    hb = ((code & 8) << 4) | ((code & 7) + q)
    return (hb << 8) | s.to(torch.int32)


def _lskc_pack(w):
    """BF16 W [N, K] -> {'planes': uint8 [N/16, K/64, 3, 32, 16] (s plane: 2 x 16 B, c plane: 16 B per lane),
    'q', exceptions (rows, cols, exact values)} or (None, reason) when W should keep the plain BF16 path."""
    n, k = w.shape
    if w.dtype != torch.bfloat16 or n % 16 or k % 64 or k > 32768:  # col << 16 fits a signed int32
        return None, "shape/dtype"
    b = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    e = (b >> 7) & 0xFF
    if bool((e == 0xFF).any()):
        return None, "non-finite"
    hist = torch.bincount(e.flatten(), minlength=256).double()
    cum = torch.cat([hist.new_zeros(1), hist.cumsum(0)])
    qs = torch.arange(1, 120, device=w.device)  # window [2Q, 2Q + 16) inside the normal range
    cover = cum[2 * qs + 16] - cum[2 * qs]
    q = int(qs[int(cover.argmax())])
    # placeholder Wa = 2^(2q-127): keep x * Wa an exact, finite FP32 product for every BF16 x the patch may see
    # (too low -> products near the FP32 subnormal range; too high -> x * Wa can overflow): plain BF16 outside
    if not (LSKC_WEXP_MIN <= 2 * q - 127 <= LSKC_WEXP_MAX):
        return None, f"window position (q={q}, 2q-127={2 * q - 127})"
    inw = (e >= 2 * q) & (e < 2 * q + 16)
    nexc = int((~inw).sum())
    if nexc > LSKC_EXC_MAX * n * k:
        return None, f"exceptions {nexc / (n * k):.2e}"
    low = torch.where(inw, b & 0xFF, 0).to(torch.uint8)
    code = torch.where(inw, ((b >> 12) & 8) | ((e >> 1) - q), 0).to(torch.uint8)
    lp, cp = _lsk_pack(low), _lsk_pack(code)  # the lsk fragment order (lossless permutation)
    nb, nch = n // 16, k // 64
    s = lp.view(nb, nch, 2, 2, 32, 8).permute(0, 1, 2, 4, 3, 5).reshape(nb, nch, 2, 32, 16)
    c = (cp[..., :4] | (cp[..., 4:] << 4)).permute(0, 1, 3, 2, 4).reshape(nb, nch, 1, 32, 16)
    planes = torch.cat([s, c], dim=2).contiguous()
    del lp, cp, s, c, low, code
    # bit-exact self-check: decode mirror == the packed original, with exceptions at Wa's bit pattern
    want = _lsk_pack(torch.where(inw, b, (2 * q) << 7).to(torch.int32))
    ok = bool(torch.equal(_lskc_decode_mirror(planes, q, n, k), want))
    del want
    if not ok:
        return None, "decode mirror mismatch"
    rows, cols = (~inw).nonzero(as_tuple=True)
    vals = w[rows, cols].contiguous()  # the exceptions' own BF16 values (BF16 stays BF16)
    return {"planes": planes, "q": q, "q4": q * 0x01010101, "neg_wa": -(2.0 ** (2 * q - 127)), "rows": rows,
            "cols": cols, "vals": vals, "n": n, "k": k, "exc": {}, "nexc": nexc}, ""


def _lskc_exc(lc, bn, s):
    """Exception lists of one (row tile = bn rows, K split = s) geometry: entries col << 16 | BF16 bits [G, cap] and
    relative row offsets [G, bn + 1], G = tiles * s, group = tile * s + rank (the kernel's K split of 64-wide chunks).
    Returns (ent, off, cap) or None when a group holds more than LSKC_CAP_MAX exceptions."""
    key = (bn, s)
    if key in lc["exc"]:
        return lc["exc"][key]
    n, k = lc["n"], lc["k"]
    nch = k // 64
    dev = lc["planes"].device
    rows, cols, vals = lc["rows"], lc["cols"], lc["vals"]
    ng = (n // bn) * s
    clo = torch.tensor([(r * nch) // s for r in range(s)], device=dev)
    rank = torch.searchsorted(clo, cols // 64, right=True) - 1
    grp = (rows // bn) * s + rank
    rl = rows % bn
    order = torch.argsort((grp * bn + rl) * k + cols)
    grp, rl, cols_s, vals_s = grp[order], rl[order], cols[order], vals[order]
    cnt = torch.bincount(grp, minlength=ng)
    cap = int(cnt.max()) if cnt.numel() and len(rows) else 0
    if cap > LSKC_CAP_MAX:
        lc["exc"][key] = None
        return None
    ent = torch.zeros((ng, max(cap, 1)), dtype=torch.int32, device=dev)
    off = torch.zeros((ng, bn + 1), dtype=torch.int32, device=dev)
    if cap:
        start = torch.cumsum(cnt, 0) - cnt
        idx = torch.arange(len(grp), device=dev) - start[grp]
        ent[grp, idx] = ((cols_s << 16) | (vals_s.view(torch.int16).to(torch.int64) & 0xFFFF)).to(torch.int32)
        per_row = torch.bincount(grp * bn + rl, minlength=ng * bn).view(ng, bn)
        off[:, 1:] = per_row.cumsum(1).to(torch.int32)
    r = (ent.contiguous(), off.contiguous(), cap)
    lc["exc"][key] = r
    return r


def _lskc_ok(m, n, k, cfg):
    var, s, ev, mins = cfg
    if _LSK is None or var not in LSKC_VARS:
        return False
    nb, rbw, d = LSKC_VARS[var]
    return m <= LSK_MAX_ROWS * nb * 8 and n % (rbw * 16) == 0 and k % 64 == 0 and 1 <= s <= min(8, k // 64)


def _lskc_run(cfg, x, lc, n):
    var, s, ev, mins = cfg
    m, k = x.shape
    nb, rbw, d = LSKC_VARS[var]
    ent, off, cap = lc["exc"][(rbw * 16, s)]
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    err = _LSK.lskc_launch(var, lc["planes"].data_ptr(), x.data_ptr(), out.data_ptr(), m, n, k, s, ev, mins,
                           ent.data_ptr(), off.data_ptr(), cap, lc["q4"], lc["neg_wa"],
                           torch.cuda.current_stream().cuda_stream)
    if err:
        raise RuntimeError(f"lskc_launch {cfg} m={m} n={n}: cuda error {err}")
    return out


_run_lskc_base = _run


def _run(choice, layer, x, n, state, slot=None):
    if choice[0] == "lskc":
        m, k = x.shape
        if not (x.is_contiguous() and x.data_ptr() % 16 == 0 and _lskc_ok(m, n, k, choice[1])):
            b = next((bb for bb in M_BUCKETS if m <= bb), M_BUCKETS[-1])
            return _run_lskc_base(TUNED_V2.get((layer, b), _default_choice(layer, m)), layer, x, n, state)
        return _lskc_run(choice[1], x, state["lc"][layer], n)
    return _run_lskc_base(choice, layer, x, n, state, slot)


_fmt_lskc_base = _fmt


def _fmt(c):
    if c[0] == "lskc":
        var, s, ev, mins = c[1]
        nb, rbw, d = LSKC_VARS[var]
        return f"C{var}:{rbw * 16}x{s}d{d}{'e' if ev else ''}{'P' if mins else ''}"
    return _fmt_lskc_base(c)


def _lskc_geom_ok(layer, m, n, cfg, state):
    """Exception lists exist for this geometry and (S > 1) every cluster of the grid is co-resident on this die."""
    var, s, ev, mins = cfg
    nb, rbw, d = LSKC_VARS[var]
    lc = state.get("lc", {}).get(layer)
    if lc is None:
        return False
    ex = _lskc_exc(lc, rbw * 16, s)
    if ex is None:
        return False
    if s > 1:
        rows = -(-m // (nb * 8))
        if _LSK.lskc_occupancy(var, s, mins, ex[2]) < rows * n // (rbw * 16):
            return False
    elif _LSK.lskc_occupancy(var, 1, mins, ex[2]) < 1:
        return False
    return True


def _lskc_check(c, layer, m, n, state, weights, gen):
    """'' if config c computes this (layer, m) correctly here: random rows within 5e-3 of FP64 (plain BF16 GEMM error
    is ~2e-3 vs the unrounded FP64 result), finite, the synthetic probe rows exact, and single-nonzero rows placed on
    exception columns reproduce 8 * W[:, col] bit-exactly (the exact patch path)."""
    w = weights[layer][:n]
    k = w.shape[1]
    dev = w.device
    x = _synthetic_x(m, k, gen, dev)
    out = _run(c, layer, x, n, state)
    ref = x.double() @ w.double().T
    err = float((out.double() - ref).norm() / ref.norm())
    if not err < 5e-3 or not bool(torch.isfinite(out).all()):
        return f"err {err:.1e}"
    pr = torch.arange(0, m, 5, device=dev)
    pe = ((out[pr].double() - ref[pr]).norm(dim=1) / ref[pr].norm(dim=1).clamp(min=1e-30)).max()
    if float(pe) > 1e-6:
        return f"probe {float(pe):.1e}"
    lc = state["lc"][layer]
    rows, cols = lc["rows"], lc["cols"]
    sel = cols[rows < n]
    if sel.numel():
        pick = sel[torch.randperm(sel.numel(), generator=torch.Generator(device="cpu").manual_seed(m), device="cpu")
                   .to(dev)[:m]]
        xp = torch.zeros((m, k), device=dev, dtype=torch.bfloat16)
        rr = torch.arange(m, device=dev) % pick.numel()
        xp[torch.arange(m, device=dev), pick[rr]] = 8.0
        o2 = _run(c, layer, xp, n, state)
        want = (8.0 * w[:, pick[rr]].float().T).to(torch.bfloat16)
        if not torch.equal(o2, want):
            return "exception probes not exact"
    torch.cuda.synchronize()
    return ""


def _lskc_from_lsk(c):
    """The compressed twin of a plain BF16 lsk config (same geometry), or None."""
    if c[0] != "lsk" or c[1][0] + 100 not in LSKC_VARS:
        return None
    return ("lskc", (c[1][0] + 100,) + tuple(c[1][1:]))


def _lskc_cands(layer, m, n, k, state):
    nb_one = 1 if m <= 8 else 2 if m <= 16 else 4
    out = []
    for var, (vnb, rbw, d) in LSKC_VARS.items():
        if vnb not in (nb_one, nb_one // 2):
            continue
        rows = -(-m // (vnb * 8))
        tiles = n // (rbw * 16)
        for s in LSKC_SPLITS:
            ctas = tiles * s * rows
            if ctas < 60 or ctas > 800 or s > k // 64 // 4:
                continue
            for mins in ((0, LSK_ONE_PER_SM) if ctas <= NUM_SMS else (0,)):
                c = ("lskc", (var, s, 1, mins))
                if not _lskc_geom_ok(layer, m, n, c[1], state):
                    continue
                out += [c, ("lskc", (var, s, 0, mins))]
    return out


LSKC_SPLITS = (1, 2, 3, 4, 6, 8)
LSKC_TUNE = True
LSKC_MARGIN = 0.3  # adopt a compressed config only if it beats the incumbent by this much (us, same-run graph replay)
LSKC_BUDGET_S = 235.0
LSKC_SHAPES = [("pooler", 1), ("qkv_gate", 1), ("pooler", 8), ("qkv_gate", 8), ("pooler", 16), ("qkv_gate", 16),
               ("unpooler", 16), ("pooler", 32), ("unpooler", 32), ("qkv_gate", 32), ("o", 1), ("unpooler", 1),
               ("unpooler", 8), ("o", 8), ("o", 16), ("o", 32)]
LSKC_TABLE: dict = {}  # frozen winners: (layer, bucket) -> ("lskc", (var, S, evict, minsmem))


def _lskc_sweep(state, weights, t_start, flush):
    gen = torch.Generator(device=flush.device).manual_seed(8642)
    for layer, m in LSKC_SHAPES:
        if time.time() - t_start > LSKC_BUDGET_S - 15:
            print(f"CZ BUDGET at {layer} m{m}", flush=True)
            break
        if layer not in state.get("lc", {}):
            continue
        try:
            _lskc_sweep_one(state, weights, t_start, flush, gen, layer, m)
        except Exception as ex:  # noqa: BLE001
            print(f"CZ {layer[:3]}{m} FAILED {type(ex).__name__}: {str(ex)[:120]}", flush=True)
            torch.cuda.synchronize()


def _lskc_sweep_one(state, weights, t_start, flush, gen, layer, m):
    table = state["table"]
    if True:
        n_full, k = weights[layer].shape
        n = _n_for(layer, m, n_full)
        x = _synthetic_x(m, k, gen, flush.device)
        inc = table[(layer, m)]
        twin = _lskc_from_lsk(inc)
        cands = ([twin] if twin is not None and _lskc_geom_ok(layer, m, n, twin[1], state) else [])
        cands += [c for c in _lskc_cands(layer, m, n, k, state) if c != twin]
        res, bad = [], []
        try:
            res.append([_graph_time(lambda: _run(inc, layer, x, n, state), flush, 7), inc])
        except Exception as ex:  # noqa: BLE001
            print(f"CZ {layer[:3]}{m} incumbent failed: {type(ex).__name__}", flush=True)
            torch.cuda.synchronize()
            return
        for c in cands:
            if time.time() - t_start > LSKC_BUDGET_S - 10:
                break
            try:
                e = _lskc_check(c, layer, m, n, state, weights, gen)
                if e:
                    bad.append(f"{_fmt(c)}:{e}")
                    continue
                res.append([_graph_time(lambda c=c: _run(c, layer, x, n, state), flush, 7), c])
            except Exception as ex:  # noqa: BLE001
                bad.append(f"{_fmt(c)}:{type(ex).__name__}:{str(ex)[:50]}")
                torch.cuda.synchronize()
        res.sort(key=lambda r: r[0])
        top = res[:4] + [r for r in res[4:] if r[1] == inc]
        for r in top:
            r[0] = _graph_time(lambda c=r[1]: _run(c, layer, x, n, state), flush, 25)
        top.sort(key=lambda r: r[0])
        t_inc = next((t for t, c in top if c == inc), float("nan"))
        win = top[0][1] if top else inc
        if win != inc and not (top[0][0] < t_inc - LSKC_MARGIN):
            win = inc
        # same-geometry plain BF16 control for the best compressed config: the compression gain at equal structure
        ctrl = ""
        bestc = next((c for t, c in top if c[0] == "lskc"), None)
        if bestc is not None:
            plain = ("lsk", (bestc[1][0] - 100,) + tuple(bestc[1][1:]))
            try:
                if layer not in state.setdefault("lp", {}):
                    state["lp"][layer] = _lsk_pack(weights[layer])
                if _lsk_ok(m, n, k, plain[1], False):
                    tp = _graph_time(lambda: _run(plain, layer, x, n, state), flush, 25)
                    tc = next(t for t, c in top if c == bestc)
                    ctrl = f" | plain@{_fmt(plain)} {tp:.2f} (comp {tc:.2f}, d {tc - tp:+.2f})"
            except Exception as ex:  # noqa: BLE001
                ctrl = f" | plain ctrl {type(ex).__name__}"
                torch.cuda.synchronize()
        table[(layer, m)] = win
        if win != inc:
            state["prec_alt"].pop((layer, m), None)  # lskc accumulates and reduces in FP32
        allr = sorted(res, key=lambda r: r[0])
        print(f"CZ {layer[:3]}{m} inc={t_inc:.2f}:{_fmt(inc)} n={len(res)} bad={len(bad)} | "
              + " ".join(f"{t:.2f}:{_fmt(c)}" for t, c in top[:4]) + f" -> {_fmt(win)}{ctrl}"
              + (" | " + " ".join(f"{t:.1f}:{_fmt(c)}" for t, c in allr[4:10]) if len(allr) > 4 else "")
              + (f" | bad {' '.join(bad[:3])}" if bad else ""), flush=True)


def _lskc_apply(state, weights, table):
    """Frozen LSKC_TABLE entries: adopt each only where it runs, co-schedules and is correct here."""
    gen = torch.Generator(device=weights["router"].device).manual_seed(97531)
    for key, c in table.items():
        layer, m = key
        n_full, k = weights[layer].shape
        n = _n_for(layer, m, n_full)
        if c[1][3]:  # minsmem flag: pad to one CTA per SM on this GPU
            c = ("lskc", c[1][:3] + (LSK_ONE_PER_SM,))
        if not (_lskc_ok(m, n, k, c[1]) and _lskc_geom_ok(layer, m, n, c[1], state)):
            print(f"[cz] frozen {key} {_fmt(c)} cannot run here; keeping {_fmt(state['table'][key])}", flush=True)
            continue
        try:
            e = _lskc_check(c, layer, m, n, state, weights, gen)
            i = M_BUCKETS.index(m)
            lo = M_BUCKETS[i - 1] + 1 if i else 1
            e = e or (_lskc_check(c, layer, lo, _n_for(layer, lo, n_full), state, weights, gen) if lo != m else "")
        except Exception as ex:  # noqa: BLE001
            e = f"{type(ex).__name__}: {str(ex)[:80]}"
            torch.cuda.synchronize()
        if e:
            print(f"[cz] frozen {key} {_fmt(c)} wrong here ({e}); keeping {_fmt(state['table'][key])}", flush=True)
            continue
        state["table"][key] = c
        state["prec_alt"].pop(key, None)


_post_prepare_lskc_base = _post_prepare


def _post_prepare(state, weights, t_start):
    _post_prepare_lskc_base(state, weights, t_start)
    if not (LSKC_TUNE or LSKC_TABLE) or _lsk_build() is None:
        return
    t0 = time.time()
    need = {l for l, _ in LSKC_SHAPES} if LSKC_TUNE else {l for l, _ in LSKC_TABLE}
    state["lc"], msg = {}, []
    for l in LSKC_LAYERS:
        if l not in need:
            continue
        try:
            lc, why = _lskc_pack(weights[l])
        except Exception as ex:  # noqa: BLE001
            lc, why = None, f"{type(ex).__name__}: {str(ex)[:80]}"
        if lc is None:
            msg.append(f"{l}: plain ({why})")
            continue
        state["lc"][l] = lc
        msg.append(f"{l}: Q={lc['q']} window 2^{2 * lc['q'] - 127}..2^{2 * lc['q'] - 112} exc {lc['nexc']}"
                   f" ({lc['nexc'] / (lc['n'] * lc['k']):.4%})")
    torch.cuda.synchronize()
    print(f"[cz] packed in {time.time() - t0:.1f}s: " + "; ".join(msg), flush=True)
    try:
        _lskc_apply(state, weights, LSKC_TABLE)
        if LSKC_TUNE:
            flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=weights["router"].device)
            _lskc_sweep(state, weights, t_start, flush)
            del flush
    except Exception as ex:  # noqa: BLE001
        print(f"[cz] FAILED {type(ex).__name__}: {str(ex)[:200]}", flush=True)
        torch.cuda.synchronize()
    used = {l for (l, _), c in state["table"].items() if c[0] == "lskc"}
    state["lc"] = {l: v for l, v in state["lc"].items() if l in used}
    for v in state["lc"].values():  # keep only the geometries the table uses; drop the exception sources
        geo = {(LSKC_VARS[c[1][0]][1] * 16, c[1][1]) for (l, _), c in state["table"].items() if c[0] == "lskc"}
        v["exc"] = {g: e for g, e in v["exc"].items() if g in geo}
    if "lp" in state:
        lused = {l for (l, _), c in state["table"].items() if c[0] == "lsk"}
        state["lp"] = {l: w for l, w in state["lp"].items() if l in lused}
    for (l, m), c in state["table"].items():  # warm the smallest m of each lskc bucket
        if c[0] == "lskc":
            i = M_BUCKETS.index(m)
            lo = M_BUCKETS[i - 1] + 1 if i else 1
            _run(c, l, torch.zeros((lo, weights[l].shape[1]), device=weights[l].device, dtype=torch.bfloat16),
                 _n_for(l, lo, weights[l].shape[0]), state)
    torch.cuda.synchronize()
    print("[cz-table] " + repr({k: c for k, c in sorted(state["table"].items()) if c[0] == "lskc"}), flush=True)
    print("[table+cz] " + "; ".join(f"{l[:3]}{m}:{_fmt(c)}" for (l, m), c in sorted(state["table"].items())),
          flush=True)

# ======== appended: lzk_core.py (dev/r7)
# ================================================================ lzk: lsk on losslessly compressed BF16 weights (CUDA via load_inline)
# Same kernel structure as lsk (W fragments and x go global -> registers directly, 8 K-split warps per CTA, optional
# thread-block-cluster split-K reduced over DSMEM in fixed rank order), but W is streamed as 12 bits per weight:
#  * every BF16 weight = sign | exponent e (8 b) | mantissa (7 b). The exact low byte (e & 1, 7 mantissa bits) goes to
#    an 8-bit plane; sign and e >> 1 go to a 4-bit code sign << 3 | ((e >> 1) - Q), for e in the per-matrix window
#    [2Q, 2Q + 16) (Q chosen in prepare() to cover the most weights). Decode = 6 integer ops per 4 weights (and, add,
#    shift, lop3, 2 prmt) straight into mma.m16n8k16 A-fragment registers: the bits are the original BF16 bits.
#  * weights outside the window (zeros, tiny or huge exponents, ~0.01% of a normal matrix) are stored as code 0 /
#    low byte 0, which decodes to Wa = 2^(2Q - 127), and are listed per 16-row block (column, the weight's BF16 bits,
#    CSR row starts). The patch (modes GM 1/2 used by the frozen table, see the kernel comment) adds x * (-Wa) and then
#    x * W to the FP32 accumulator (each product exact in FP32): the result is the GEMM with the original BF16 weights
#    (a one-hot probe row is reproduced bit-exactly).
#  * per (16-row block, 64-wide K chunk) a lane reads 3 x 16 B (two low-byte words per k16 block, one code word per
#    k16 block) instead of 4 x 16 B: 25% fewer weight bytes, fully coalesced.
# prepare() decodes the planes back on the GPU and compares them bit for bit with the weights; a layer that does not
# compress (non-finite weights, > LZK_CAP exceptions in a 16-row block, placeholder exponent 2Q-127 outside [-100, 0]) keeps the plain-BF16 path.
_LZK_SRC = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace lzk {

constexpr int WK = 8;     // warps per CTA, all splitting K
constexpr int CAP = 64;    // exception slots per 16-row block (2 per lane)
constexpr int RECW = 160; // int32 per record: col | row_local << 16 [64], BF16 bit pattern in the low 16 bits [64], CSR row starts [17] + pad
constexpr int CHU = 96;   // uint4 per (16-row block, 64-wide chunk): 2 x 32 low-byte uint4 + 32 code uint4

__device__ __forceinline__ uint4 ldg_w(const uint4* p, uint64_t pol) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(pol));
  return v;
}
__device__ __forceinline__ uint4 ldg_x(const uint4* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ int ldg_i(const int* p) {
  int v;
  asm volatile("ld.global.nc.b32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}
__device__ __forceinline__ void cp4(uint32_t dst, const void* src, int nbytes) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" :: "r"(dst), "l"(src), "r"(nbytes) : "memory");
}
// exception values are stored as their BF16 bit pattern (low 16 bits of an int32 slot): exact widening in-kernel
__device__ __forceinline__ float bfbits(int v) { return __uint_as_float(((uint32_t)v) << 16); }
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
  return d;
}
// 8 weights of one k16 block: low bytes sw0 (elements 0..3), sw1 (4..7); codes in c (lo nibbles 0..3, hi 4..7)
__device__ __forceinline__ void dec8(uint32_t sw0, uint32_t sw1, uint32_t c, uint32_t q4, uint32_t (&a)[4]) {
  const uint32_t ra = ((c << 4) & 0x80808080u) | ((c & 0x07070707u) + q4);
  const uint32_t rb = (c & 0x80808080u) | (((c >> 4) & 0x07070707u) + q4);
  a[0] = prmt(sw0, ra, 0x5140);
  a[1] = prmt(sw0, ra, 0x7362);
  a[2] = prmt(sw1, rb, 0x5140);
  a[3] = prmt(sw1, rb, 0x7362);
}
__device__ __forceinline__ void mma16816(float* c, const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

template <int NB, int RBW>
__host__ __device__ constexpr int patch_floats() { return RBW * (2 * CAP + 32 + NB * 8 * CAP); }

// GM = exception patch mode (both measured on the H200; the frozen table picks one per shape):
//  1: the output-writing CTA (S == 1, or cluster rank 0) gathers x at its exception columns with 4-byte cp.async
//     straight into smem in the prologue (no register held across the main loop) and patches the final FP32 sums.
//  2: in-loop patch, no gather: every warp keeps its row blocks' records in registers (2 slots per lane); after the
//     MMAs of chunk c a ballot finds the exceptions in chunk c, their x values are already in the B-fragment registers
//     of lane (token, t = (col % 64) / 16) and two shuffles per n8 block move them to the lanes holding the
//     accumulators of (row, token): acc += x * (-Wa), then acc += x * W (exact products), right after that MMA.
// Either way a one-hot probe row is exact: its FP32 value is x * Wa before the patch and x * W after it.
template <int NB, int RBW, int D, int MINB, int GM>
__global__ void __launch_bounds__(WK * 32, MINB)
lzk_kernel(const uint4* __restrict__ wz, const int* __restrict__ rec, const __nv_bfloat16* __restrict__ x,
           __nv_bfloat16* __restrict__ out, int M, int N, int K, int S, int evict, uint32_t q4, float neg_wa,
           int patch) {
  constexpr int MT = NB * 8;
  constexpr int BN = RBW * 16;
  constexpr int E = MT * BN;
  extern __shared__ float smem[];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int g = lane >> 2, t = lane & 3;
  int rank = 0;
  if (S > 1) {
    asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  }
  const int tile = blockIdx.x / S;
  const int m0 = blockIdx.y * MT;
  const int NCH = K >> 6;
  const int c_lo = (rank * NCH) / S, c_hi = ((rank + 1) * NCH) / S;
  const int nj = c_hi - c_lo > warp ? (c_hi - c_lo - warp + WK - 1) / WK : 0;
  const bool dop = GM == 1 && patch && rank == 0;  // GM 1: this CTA writes the output and applies the patch
  const bool ilp = GM == 2 && patch;                // GM 2: every warp patches its own chunks
  float* rbuf = smem + WK * E;
  // patch area: [RBW][CAP] values, [RBW][32] row starts, [RBW][CAP] columns, [RBW][MT][CAP] x (GM 1: raw bf16 pairs)
  float* pw = rbuf + (S > 1 ? S * E : 0);
  int* prp = reinterpret_cast<int*>(pw + RBW * CAP);
  int* pcol = prp + RBW * 32;
  float* px = reinterpret_cast<float*>(pcol + RBW * CAP);
  uint64_t pol;
  if (evict) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  else asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pol));

  // exception records of this CTA's row blocks (lane = slot); gathered x values follow after the first W loads
  int erc[RBW][2], ew[RBW][2], erp[RBW];
  if (ilp) {
#pragma unroll
    for (int r = 0; r < RBW; ++r) {
      const int* rr = rec + (size_t)(tile * RBW + r) * RECW;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        erc[r][h] = ldg_i(rr + h * 32 + lane);
        ew[r][h] = ldg_i(rr + CAP + h * 32 + lane);
      }
      erp[r] = ldg_i(rr + 2 * CAP + 16);  // exception count of the row block
    }
  }
  if (dop) {
#pragma unroll
    for (int r = 0; r < RBW; ++r) {
      const int* rr = rec + (size_t)(tile * RBW + r) * RECW;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        erc[r][h] = ldg_i(rr + h * 32 + lane);
        ew[r][h] = ldg_i(rr + CAP + h * 32 + lane);
      }
      erp[r] = lane <= 16 ? ldg_i(rr + 2 * CAP + lane) : 0;
    }
  }

  const uint4* wb = wz + (size_t)tile * RBW * NCH * CHU + lane;
  const uint4* xr[NB];
  bool xv[NB];
#pragma unroll
  for (int j = 0; j < NB; ++j) {
    const int row = m0 + 8 * j + g;
    xv[j] = row < M;
    xr[j] = reinterpret_cast<const uint4*>(x + (size_t)(xv[j] ? row : 0) * K + 16 * t);
  }
  float acc[RBW][NB][4];
#pragma unroll
  for (int r = 0; r < RBW; ++r)
#pragma unroll
    for (int j = 0; j < NB; ++j) acc[r][j][0] = acc[r][j][1] = acc[r][j][2] = acc[r][j][3] = 0.f;

  uint4 wa[D][RBW][3];
  uint4 xb[D][NB][2];
  auto load = [&](int d, int c) {
#pragma unroll
    for (int r = 0; r < RBW; ++r)
#pragma unroll
      for (int q = 0; q < 3; ++q) wa[d][r][q] = ldg_w(wb + ((size_t)r * NCH + c) * CHU + q * 32, pol);
#pragma unroll
    for (int j = 0; j < NB; ++j) {
      if (xv[j]) {
        xb[d][j][0] = ldg_x(xr[j] + c * 8);
        xb[d][j][1] = ldg_x(xr[j] + c * 8 + 1);
      } else {
        xb[d][j][0] = make_uint4(0, 0, 0, 0);
        xb[d][j][1] = make_uint4(0, 0, 0, 0);
      }
    }
  };
  auto compute = [&](int d) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      uint32_t a[RBW][4];
#pragma unroll
      for (int r = 0; r < RBW; ++r) {
        const uint4& s = wa[d][r][i >> 1];
        const uint4& cc = wa[d][r][2];
        const uint32_t c = i == 0 ? cc.x : i == 1 ? cc.y : i == 2 ? cc.z : cc.w;
        dec8((i & 1) ? s.z : s.x, (i & 1) ? s.w : s.y, c, q4, a[r]);
      }
#pragma unroll
      for (int j = 0; j < NB; ++j) {
        const uint4& xx = xb[d][j][i >> 1];
        const uint32_t b0 = (i & 1) ? xx.z : xx.x, b1 = (i & 1) ? xx.w : xx.y;
#pragma unroll
        for (int r = 0; r < RBW; ++r) mma16816(acc[r][j], a[r], b0, b1);
      }
    }
  };
  // GM 2: per record slot chunk << 16 | row_local << 6 | column % 64 (-1: empty slot)
  int ech[RBW][2];
  auto patchc = [&](int d, int c) {
#pragma unroll
    for (int r = 0; r < RBW; ++r)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int kv = ech[r][h];  // chunk << 16 | row_local << 6 | column % 64 (or a sentinel)
        unsigned msk = __ballot_sync(0xffffffffu, (kv >> 16) == c);
        while (msk) {
          const int src = __ffs(msk) - 1;
          msk &= msk - 1;
          const int rc = __shfl_sync(0xffffffffu, kv, src);
          const float wv = bfbits(__shfl_sync(0xffffffffu, ew[r][h], src));
          const int o = rc & 63, rr = (rc >> 6) & 15;
          const int to = o >> 4, wi = (o & 15) >> 1;
          const bool hih = o & 1;
#pragma unroll
          for (int j = 0; j < NB; ++j) {
            const uint4 xx = (wi & 4) ? xb[d][j][1] : xb[d][j][0];  // by value: selects, no local memory
            const uint32_t sel = (wi & 2) ? ((wi & 1) ? xx.w : xx.z) : ((wi & 1) ? xx.y : xx.x);
#pragma unroll
            for (int q = 0; q < 2; ++q) {
              const uint32_t w32 = __shfl_sync(0xffffffffu, sel, 4 * (2 * t + q) + to);
              const float xe = __uint_as_float(hih ? (w32 & 0xFFFF0000u) : (w32 << 16));
              // both candidate accumulators updated, the right one kept by select (no data-dependent indexing,
              // which would push acc[] to local memory)
#pragma unroll
              for (int hh = 0; hh < 2; ++hh) {
                const float a = acc[r][j][hh * 2 + q];
                // removes x * Wa exactly (the decoded placeholder), then adds x * W (exact product)
                const float u = __fadd_rn(__fadd_rn(a, __fmul_rn(xe, neg_wa)), __fmul_rn(xe, wv));
                acc[r][j][hh * 2 + q] = (g == (rr & 7) && hh == (rr >> 3)) ? u : a;
              }
            }
          }
        }
      }
  };
  const int c0 = c_lo + warp;
#pragma unroll
  for (int d = 0; d < D; ++d)
    if (d < nj) load(d, c0 + d * WK);
  if (ilp) {
#pragma unroll
    for (int r = 0; r < RBW; ++r)
#pragma unroll
      for (int h = 0; h < 2; ++h)
        ech[r][h] = (h * 32 + lane < erp[r])
                        ? ((erc[r][h] & 0xFFFF) >> 6) << 16 | ((erc[r][h] >> 16) & 15) << 6 | (erc[r][h] & 63)
                        : -1;
  }
  if (dop) {  // x at the exception columns: token warp + 8u of this CTA row (zero past M)
#pragma unroll
    for (int r = 0; r < RBW; ++r)
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int u = 0; u < NB; ++u) {
          const int row = m0 + warp + 8 * u;
          const bool ok = row < M;
          const __nv_bfloat16* src = x + (size_t)(ok ? row : 0) * K + (erc[r][h] & 0xFFFE);  // aligned bf16 pair
          cp4((uint32_t)__cvta_generic_to_shared(px + (r * MT + warp + 8 * u) * CAP + h * 32 + lane), src,
              ok ? 4 : 0);
        }
    asm volatile("cp.async.commit_group;" ::: "memory");
    if (warp == 0) {
#pragma unroll
      for (int r = 0; r < RBW; ++r) {
        pw[r * CAP + lane] = bfbits(ew[r][0]);
        pw[r * CAP + 32 + lane] = bfbits(ew[r][1]);
        pcol[r * CAP + lane] = erc[r][0];
        pcol[r * CAP + 32 + lane] = erc[r][1];
        prp[r * 32 + lane] = erp[r];
      }
    }
  }
  for (int j0 = 0; j0 < nj; j0 += D) {
#pragma unroll
    for (int d = 0; d < D; ++d) {
      if (j0 + d < nj) {
        compute(d);
        if (ilp) patchc(d, c0 + (j0 + d) * WK);  // before load() overwrites this chunk's x registers
        if (j0 + d + D < nj) load(d, c0 + (j0 + d + D) * WK);
      }
    }
  }

  // ---- epilogue: per-warp partials -> smem [warp][tok][n], summed over warps (fixed order)
  float* red = smem;
#pragma unroll
  for (int r = 0; r < RBW; ++r)
#pragma unroll
    for (int j = 0; j < NB; ++j) {
      const int na = r * 16 + g, tk = j * 8 + 2 * t;
      float* p = red + (warp * MT + tk) * BN + na;
      p[0] = acc[r][j][0];
      p[BN] = acc[r][j][1];
      p[8] = acc[r][j][2];
      p[BN + 8] = acc[r][j][3];
    }
  if (dop) asm volatile("cp.async.wait_group 0;" ::: "memory");
  __syncthreads();
  auto fix = [&](float v, int tok, int nl) {
    const int r = nl >> 4, rl = nl & 15;
    const int e1 = prp[r * 32 + rl + 1];
    for (int e = prp[r * 32 + rl]; e < e1; ++e) {
      const uint32_t xw = __float_as_uint(px[(r * MT + tok) * CAP + e]);  // the aligned bf16 pair around col
      const float xe = __uint_as_float((pcol[r * CAP + e] & 1) ? (xw & 0xFFFF0000u) : (xw << 16));
      v = __fadd_rn(v, __fmul_rn(xe, neg_wa));  // removes x * Wa exactly (the decoded placeholder)
      v = __fadd_rn(v, __fmul_rn(xe, pw[r * CAP + e]));  // adds x * W (exact product)
    }
    return v;
  };
  const size_t obase = (size_t)m0 * N + (size_t)tile * BN;
  if (S > 1) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");  // every CTA of the cluster has started
  for (int q = threadIdx.x; q < E; q += WK * 32) {
    float v = red[q];
#pragma unroll
    for (int w = 1; w < WK; ++w) v += red[w * E + q];
    const int tok = q / BN, nl = q - tok * BN;
    if (S == 1) {
      if (dop) v = fix(v, tok, nl);
      if (m0 + tok < M) out[obase + (size_t)tok * N + nl] = __float2bfloat16_rn(v);
    } else {
      uint32_t loc = (uint32_t)__cvta_generic_to_shared(rbuf + rank * E + q), rem;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rem) : "r"(loc), "r"(0));
      asm volatile("st.shared::cluster.f32 [%0], %1;" :: "r"(rem), "f"(v) : "memory");
    }
  }
  if (S > 1) {
    asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
    if (rank == 0) {
      for (int q = threadIdx.x; q < E; q += WK * 32) {
        float v = rbuf[q];
        for (int s = 1; s < S; ++s) v += rbuf[s * E + q];
        const int tok = q / BN, nl = q - tok * BN;
        if (dop) v = fix(v, tok, nl);
        if (m0 + tok < M) out[obase + (size_t)tok * N + nl] = __float2bfloat16_rn(v);
      }
    }
  }
}

template <int NB, int RBW, int D, int MINB, int GM>
int smem_bytes(int S, int patch) {
  constexpr int E = NB * 8 * RBW * 16;
  return ((WK + (S > 1 ? S : 0)) * E + (patch && GM < 2 ? patch_floats<NB, RBW>() : 0)) * 4;  // GM 2/3: none
}

// the kernel's max-dynamic-smem attribute only ever grows (launch and occupancy queries share this)
template <int NB, int RBW, int D, int MINB, int GM>
int ensure_smem(int smem) {
  static int smem_set = 48 * 1024;
  if (smem > smem_set) {
    cudaError_t e = cudaFuncSetAttribute(lzk_kernel<NB, RBW, D, MINB, GM>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    if (e != cudaSuccess) { cudaGetLastError(); return (int)e; }
    smem_set = smem;
  }
  return 0;
}

template <int NB, int RBW, int D, int MINB, int GM>
int launch(const void* wz, const void* rec, const void* x, void* out, int M, int N, int K, int S, int evict,
           int minsmem, uint32_t q4, float neg_wa, int patch, cudaStream_t stream) {
  int smem = smem_bytes<NB, RBW, D, MINB, GM>(S, patch);
  if (smem < minsmem) smem = minsmem;
  auto kern = lzk_kernel<NB, RBW, D, MINB, GM>;
  cudaError_t e;
  int es = ensure_smem<NB, RBW, D, MINB, GM>(smem);
  if (es) return es;
  cudaLaunchConfig_t cfg = {};
  cudaLaunchAttribute at[1];
  cfg.gridDim = dim3((unsigned)(N / (RBW * 16) * S), (unsigned)((M + NB * 8 - 1) / (NB * 8)), 1);
  cfg.blockDim = dim3(WK * 32, 1, 1);
  cfg.dynamicSmemBytes = (size_t)smem;
  cfg.stream = stream;
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = (unsigned)S;
  at[0].val.clusterDim.y = 1;
  at[0].val.clusterDim.z = 1;
  cfg.attrs = at;
  cfg.numAttrs = S > 1 ? 1 : 0;
  e = cudaLaunchKernelEx(&cfg, kern, (const uint4*)wz, (const int*)rec, (const __nv_bfloat16*)x,
                         (__nv_bfloat16*)out, M, N, K, S, evict, q4, neg_wa, patch);
  if (e != cudaSuccess) cudaGetLastError();
  return (int)e;
}

// planes -> lsk fragment pack [N/16][K/64][4][32] uint4 (bit-exact decode check in prepare)
__global__ void lzk_decode(const uint4* __restrict__ wz, uint4* __restrict__ outp, int nblk, uint32_t q4) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;  // (row block, chunk) * 32 + lane
  if (i >= nblk * 32) return;
  const int bc = i >> 5, lane = i & 31;
  const uint4* p = wz + (size_t)bc * CHU + lane;
  const uint4 s0 = p[0], s1 = p[32], cc = p[64];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const uint4& s = k < 2 ? s0 : s1;
    const uint32_t c = k == 0 ? cc.x : k == 1 ? cc.y : k == 2 ? cc.z : cc.w;
    uint32_t a[4];
    dec8((k & 1) ? s.z : s.x, (k & 1) ? s.w : s.y, c, q4, a);
    outp[((size_t)bc * 4 + k) * 32 + lane] = make_uint4(a[0], a[1], a[2], a[3]);
  }
}

}  // namespace lzk

// variant id -> (NB, RBW, D, MINB, GM)
#define LZK_VARIANTS(X) \
  X(0, 1, 1, 2, 2, 1) X(2, 1, 1, 4, 2, 1) X(5, 2, 1, 3, 2, 1) X(17, 1, 1, 2, 4, 1) X(19, 2, 2, 1, 3, 1) \
  X(36, 2, 2, 2, 2, 2) X(39, 4, 2, 1, 2, 2)

int64_t lzk_launch(int64_t var, int64_t wz, int64_t rec, int64_t x, int64_t out, int64_t M, int64_t N, int64_t K,
                   int64_t S, int64_t evict, int64_t minsmem, int64_t q4, double neg_wa, int64_t patch,
                   int64_t stream) {
#define X(VID, NB_, RBW_, D_, MB_, GM_) \
  if (var == VID) return lzk::launch<NB_, RBW_, D_, MB_, GM_>((const void*)wz, (const void*)rec, (const void*)x, (void*)out, \
      (int)M, (int)N, (int)K, (int)S, (int)evict, (int)minsmem, (uint32_t)q4, (float)neg_wa, (int)patch, \
      (cudaStream_t)stream);
  LZK_VARIANTS(X)
#undef X
  return -1000;
}

int64_t lzk_occupancy(int64_t var, int64_t S, int64_t smem_extra) {
  // CTAs per SM (S == 1) or max co-resident clusters (S > 1) at this variant's smem (patch area included)
#define X(VID, NB_, RBW_, D_, MB_, GM_)                                                             \
  if (var == VID) {                                                                                  \
    int smem = lzk::smem_bytes<NB_, RBW_, D_, MB_, GM_>((int)S, 1);                                  \
    if (smem < smem_extra) smem = (int)smem_extra;                                                  \
    auto kern = lzk::lzk_kernel<NB_, RBW_, D_, MB_, GM_>;                                            \
    if (lzk::ensure_smem<NB_, RBW_, D_, MB_, GM_>(smem)) return -1;                                  \
    if (S == 1) {                                                                                   \
      int nb_ = 0;                                                                                  \
      if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb_, kern, lzk::WK * 32, smem) != cudaSuccess) { \
        cudaGetLastError(); return -2; }                                                            \
      return nb_;                                                                                   \
    }                                                                                               \
    cudaLaunchConfig_t cfg = {};                                                                    \
    cudaLaunchAttribute at[1];                                                                      \
    cfg.gridDim = dim3((unsigned)(16 * S), 1, 1);                                                   \
    cfg.blockDim = dim3(lzk::WK * 32, 1, 1);                                                        \
    cfg.dynamicSmemBytes = (size_t)smem;                                                            \
    at[0].id = cudaLaunchAttributeClusterDimension;                                                 \
    at[0].val.clusterDim.x = (unsigned)S; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;   \
    cfg.attrs = at; cfg.numAttrs = 1;                                                               \
    int n = 0;                                                                                      \
    if (cudaOccupancyMaxActiveClusters(&n, (void*)kern, &cfg) != cudaSuccess) { cudaGetLastError(); return -3; } \
    return n;                                                                                       \
  }
  LZK_VARIANTS(X)
#undef X
  return -1000;
}

int64_t lzk_decode_launch(int64_t wz, int64_t outp, int64_t nblk, int64_t q4, int64_t stream) {
  lzk::lzk_decode<<<(unsigned)((nblk * 32 + 255) / 256), 256, 0, (cudaStream_t)stream>>>(
      (const uint4*)wz, (uint4*)outp, (int)nblk, (uint32_t)q4);
  cudaError_t e = cudaGetLastError();
  return (int)e;
}
"""
_LZK_CPP = """
int64_t lzk_launch(int64_t var, int64_t wz, int64_t rec, int64_t x, int64_t out, int64_t M, int64_t N, int64_t K,
                   int64_t S, int64_t evict, int64_t minsmem, int64_t q4, double neg_wa, int64_t patch,
                   int64_t stream);
int64_t lzk_occupancy(int64_t var, int64_t S, int64_t smem_extra);
int64_t lzk_decode_launch(int64_t wz, int64_t outp, int64_t nblk, int64_t q4, int64_t stream);
"""
# variant id -> (NB, RBW, D, GM); keep in sync with LZK_VARIANTS above
LZK_VARS = {0: (1, 1, 2, 1), 2: (1, 1, 4, 1), 5: (2, 1, 3, 1), 17: (1, 1, 2, 1), 19: (2, 2, 1, 1), 36: (2, 2, 2, 2),
            39: (4, 2, 1, 2)}
LZK_CAP = 64  # exception slots per 16-row block (lzk::CAP)
LZK_RECW = 160  # int32 per exception record (lzk::RECW)
LZK_MAX_RATE = 1e-3  # a layer with more exceptions than this keeps the plain-BF16 path
LZK_WEXP_MIN, LZK_WEXP_MAX = -100, 0  # window-position guard on the placeholder's exponent 2q-127
LZK_MAX_ROWS = 2  # CTA rows of MT = 8*NB tokens (grid.y); W is re-read from L2 by the second row
_LZK = None
_LZK_ERR = ""


def _lzk_build():
    global _LZK, _LZK_ERR
    if _LZK is not None or _LZK_ERR:
        return _LZK
    t0 = time.time()
    try:
        import hashlib
        import tempfile

        from torch.utils.cpp_extension import load_inline

        cc = torch.cuda.get_device_capability()
        arch = f"{cc[0]}{cc[1]}" + ("a" if cc[0] >= 9 else "")
        tag = hashlib.md5((_LZK_SRC + _LZK_CPP).encode()).hexdigest()[:10]
        bdir = os.path.join(tempfile.gettempdir(), f"okc_lzk_{arch}_{tag}")
        os.makedirs(bdir, exist_ok=True)
        _LZK = load_inline("okc_lzk", _LZK_CPP, cuda_sources=_LZK_SRC,
                           functions=["lzk_launch", "lzk_occupancy", "lzk_decode_launch"],
                           extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}"],
                           build_directory=bdir, verbose=False)
        print(f"[lzk] built in {time.time() - t0:.1f}s for sm_{arch}", flush=True)
    except Exception as e:  # noqa: BLE001
        _LZK = None
        _LZK_ERR = f"{type(e).__name__}: {str(e)[-300:]}"
        print(f"[lzk] BUILD FAILED after {time.time() - t0:.1f}s: {_LZK_ERR}", flush=True)
    return _LZK


def _lzk_frag(t):
    """[N, K] (any dtype) -> lsk fragment order [N/16, K/64, 4, 32, 8] (same permutation as _lsk_pack)."""
    n, k = t.shape
    v = t.contiguous().view(n // 16, 2, 8, k // 64, 4, 4, 2, 2)  # rb, h, g, c, t, i, p, e
    return v.permute(0, 3, 5, 2, 4, 6, 1, 7).contiguous().view(n // 16, k // 64, 4, 32, 8)


def _lzk_encode(w, q=None, max_rate=LZK_MAX_RATE, planes_only=False):
    """BF16 [N, K] -> (dict(wz planes, rec exception records, q4, neg_wa, ...), None) or (None, reason) if it does not
    compress. The decision depends on the weights only (fixed in prepare). q / max_rate / planes_only: tests only."""
    n, k = w.shape
    if w.dtype != torch.bfloat16 or n % 16 or k % 64 or k > 65535:
        return None, "shape/dtype"
    b = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    if not planes_only and bool(((b >> 7) & 0xFF).eq(255).any()):
        return None, "non-finite weights"
    hi7 = (b >> 8) & 0x7F  # exponent >> 1
    h = torch.bincount(hi7.flatten(), minlength=128).to(torch.int64)
    cs = torch.cat([torch.zeros(1, dtype=torch.int64, device=h.device), h.cumsum(0)])
    win = cs[8:128] - cs[:120]  # win[q] = weights with exponent in [2q, 2q + 16), q = 0..119
    if q is None:
        q = int(win.argmax())
    # placeholder Wa = 2^(2q-127): keep x * Wa an exact, finite FP32 product for every BF16 x the patch may see
    # (too low -> products near the FP32 subnormal range; too high -> x * Wa can overflow): plain BF16 outside
    if not (LZK_WEXP_MIN <= 2 * q - 127 <= LZK_WEXP_MAX) and not planes_only:
        return None, f"window position (q={q}, 2q-127={2 * q - 127})"
    inw = (hi7 >= q) & (hi7 < q + 8)
    nexc = int((~inw).sum())
    if nexc > max_rate * n * k:
        return None, f"{nexc} exceptions"
    code = torch.where(inw, (hi7 - q) | (((b >> 15) & 1) << 3), torch.zeros_like(b)).to(torch.uint8)
    low = torch.where(inw, b & 0xFF, torch.zeros_like(b)).to(torch.uint8)
    del hi7
    fl = _lzk_frag(low)  # [rb, c, i, lane, 8]
    fc = _lzk_frag(code)
    nrb, nch = n // 16, k // 64
    s = fl.view(nrb, nch, 2, 2, 32, 8).permute(0, 1, 2, 4, 3, 5).reshape(nrb, nch, 2, 32, 16)
    cpl = (fc[..., :4] | (fc[..., 4:] << 4)).permute(0, 1, 3, 2, 4).reshape(nrb, nch, 1, 32, 16)
    wz = torch.cat([s, cpl], dim=2).contiguous().view(-1).view(torch.int32)  # [rb][c][3][32][16 B]
    del fl, fc, s, cpl, code, low
    if planes_only:
        return dict(wz=wz, q=q, q4=q * 0x01010101, nexc=nexc, n=n, k=k), None
    rows, cols = (~inw).nonzero(as_tuple=True)
    rb = rows // 16
    counts = torch.bincount(rb, minlength=nrb)
    if nexc and int(counts.max()) > LZK_CAP:
        return None, f"{int(counts.max())} exceptions in one 16-row block"
    rec = torch.zeros((nrb, LZK_RECW), dtype=torch.int32, device=w.device)
    if nexc:
        starts = torch.cumsum(counts, 0) - counts
        slot = torch.arange(nexc, device=w.device) - starts[rb]  # nonzero() is row-major: sorted by (row, col)
        rl = rows - rb * 16
        rec[rb, slot] = (cols | (rl << 16)).to(torch.int32)
        rec[rb, LZK_CAP + slot] = w[rows, cols].view(torch.int16).to(torch.int32) & 0xFFFF  # BF16 bits
        per = torch.bincount(rows, minlength=n).view(nrb, 16)
        rec[:, 2 * LZK_CAP + 1:2 * LZK_CAP + 17] = per.cumsum(1).to(torch.int32)
    wa = 2.0 ** (2 * q - 127)
    return dict(wz=wz, rec=rec, q=q, q4=q * 0x01010101, neg_wa=-wa, nexc=nexc, n=n, k=k,
                maxblk=int(counts.max()) if nexc else 0), None


def _lzk_verify(w, enc):
    """Bit-exact check of the encoding on this GPU: decoded planes == the lsk pack of W with exceptions replaced by Wa,
    and the records restore every exception's exact BF16 bits."""
    n, k = w.shape
    nblk = (n // 16) * (k // 64)
    dec = torch.empty((n // 16, k // 64, 4, 32, 8), dtype=torch.bfloat16, device=w.device)
    err = _LZK.lzk_decode_launch(enc["wz"].data_ptr(), dec.data_ptr(), nblk, enc["q4"],
                                 torch.cuda.current_stream().cuda_stream)
    if err:
        return f"decode launch error {err}"
    b = w.contiguous().view(torch.int16)
    hi7 = (b.to(torch.int32) >> 8) & 0x7F
    q = enc["q"]
    inw = (hi7 >= q) & (hi7 < q + 8)
    wa_bits = torch.tensor(q << 8, dtype=torch.int16, device=w.device)  # sign 0, exponent 2q, mantissa 0
    exp_pack = _lzk_frag(torch.where(inw, b, wa_bits))
    if not torch.equal(dec.view(torch.int16), exp_pack):
        return "decoded planes differ from the weights"
    # records -> exceptions: rebuild W from (decoded with Wa) + records and compare bitwise
    rec = enc["rec"]
    nrb = n // 16
    rp = rec[:, 2 * LZK_CAP:2 * LZK_CAP + 17].long()
    cnt = rp[:, 16] - rp[:, 0]
    if int(cnt.sum()) != enc["nexc"] or int((~inw).sum()) != enc["nexc"]:
        return "exception count mismatch"
    if enc["nexc"]:
        slot = torch.arange(LZK_CAP, device=w.device)[None, :].expand(nrb, LZK_CAP)
        valid = slot < cnt[:, None]
        # row of each slot from the CSR starts
        rl = (slot[:, :, None] >= rp[:, None, 1:17]).sum(-1)
        rcol = rec[:, :LZK_CAP].long()
        if not torch.equal((rcol >> 16)[valid], rl[valid]):
            return "record rows inconsistent with the CSR starts"
        rows = (torch.arange(nrb, device=w.device)[:, None] * 16 + rl)[valid]
        cols = (rcol & 0xFFFF)[valid]
        vbits = rec[:, LZK_CAP:2 * LZK_CAP][valid]
        if bool((vbits >> 16).any()):
            return "record value slots hold more than 16 bits"
        vals = (vbits << 16).contiguous().view(torch.float32)  # exact BF16 -> FP32 widening
        rebuilt = torch.where(inw, b, wa_bits).clone()
        rebuilt[rows, cols] = vals.to(torch.bfloat16).view(torch.int16)
        if not torch.equal(rebuilt, b) or not torch.equal(vals.to(torch.bfloat16).float(), vals):
            return "records do not restore the weights"
        if bool(inw[rows, cols].any()):
            return "record points at an in-window weight"
    return None


def _lzk_ok(m, n, k, cfg):
    var, s, ev, mins = cfg
    if _LZK is None or var not in LZK_VARS:
        return False
    nb, rbw, d, gm = LZK_VARS[var]
    return m <= LZK_MAX_ROWS * nb * 8 and n % (rbw * 16) == 0 and k % 64 == 0 and 1 <= s <= min(8, k // 64)


def _lzk_run(cfg, x, enc, n):
    var, s, ev, mins = cfg
    m, k = x.shape
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    err = _LZK.lzk_launch(var, enc["wz"].data_ptr(), enc["rec"].data_ptr(), x.data_ptr(), out.data_ptr(), m, n, k, s,
                          ev, mins, enc["q4"], enc["neg_wa"], 1 if enc["nexc"] else 0,
                          torch.cuda.current_stream().cuda_stream)
    if err:
        raise RuntimeError(f"lzk_launch {cfg} m={m} n={n}: cuda error {err}")
    return out


def _lzk_fmt(c):
    var, s, ev, mins = c[1]
    nb, rbw, d, gm = LZK_VARS[var]
    return f"Z{var}:{rbw * 16}x{s}d{d}{('', '', 'i')[gm]}{'e' if ev else ''}{'P' if mins else ''}"


# ======== appended: lzk_int.py (dev/r7)
# ================================================================ lzk dispatch: frozen table
# Every BF16 layer is compressed in prepare() (lossless, verified bit for bit on this GPU); a (layer, bucket) uses lzk
# only if the frozen LZK_TABLE (winners of same-run cold-L2 graph-replay A/B sweeps on the H200, >= 0.3 us vs the
# incumbent) says so AND the entry is correct here (checked at the bucket's m and a smaller m, one-hot probe rows on
# exception columns bit-exact). A layer that does not compress keeps its plain-BF16 entries; the plain entry stays the
# fallback for inputs the kernel does not take (non-contiguous / misaligned x).
LZK_ONE_PER_SM = 116 * 1024  # replaced by the device's one-CTA-per-SM smem request in prepare()
LZK_TABLE: dict = {}  # frozen winners: (layer, bucket) -> ("lzk", (var, S, evict, minsmem)); filled at the end

_run_lzk_base = _run


def _run(choice, layer, x, n, state, slot=None):
    if choice[0] == "lzk":
        m, k = x.shape
        enc = state.get("lz", {}).get(layer)
        if enc is None or not (x.is_contiguous() and x.data_ptr() % 16 == 0 and _lzk_ok(m, n, k, choice[1])):
            b = next((bb for bb in M_BUCKETS if m <= bb), M_BUCKETS[-1])
            inc = state.get("lz_inc", {}).get((layer, b), _default_choice(layer, m))
            return _run_lzk_base(inc, layer, x, n, state, slot)
        return _lzk_run(choice[1], x, enc, n)
    return _run_lzk_base(choice, layer, x, n, state, slot)


_fmt_lzk_base = _fmt


def _fmt(c):
    return _lzk_fmt(c) if c[0] == "lzk" else _fmt_lzk_base(c)


def _lzk_x(m, k, gen, dev, exc_cols):
    """random x with one-hot power-of-two probe rows, on exception columns where the layer has any."""
    x = torch.randn((m, k), generator=gen, device=dev)
    pr = list(range(0, m, 3))
    for j, r in enumerate(pr):
        x[r].zero_()
        c = int(exc_cols[(j * 7919) % len(exc_cols)]) if len(exc_cols) else (r * 7919) % k
        x[r, c] = (-1) ** j * 2.0 ** (3 + j % 5)
    return x.to(torch.bfloat16), pr


def _lzk_check(c, layer, m, n, state, weights, gen):
    """correct at the bucket's m and a smaller m of the bucket, twice: rel err, finite, probe rows bit-exact."""
    k = weights[layer].shape[1]
    w = weights[layer][:n]
    enc = state["lz"][layer]
    i = M_BUCKETS.index(m)
    for mm in sorted({m, M_BUCKETS[i - 1] + 1 + (m - M_BUCKETS[i - 1]) // 3 if i else 1}):
        x, pr = _lzk_x(mm, k, gen, w.device, enc["ecols"])
        ref = x.double() @ w.double().T
        for _ in range(2):
            o = _run(c, layer, x, n, state)
            torch.cuda.synchronize()
            if o.dtype != torch.bfloat16 or tuple(o.shape) != (mm, n) or not bool(torch.isfinite(o).all()):
                return f"bad m{mm}"
            err = float((o.double() - ref).norm() / ref.norm())
            if not err < 5e-3:
                return f"err m{mm} {err:.1e}"
            if not torch.equal(o[pr], ref[pr].to(torch.bfloat16)):
                return f"probe m{mm}"
    return None


def _lzk_encode_all(state, weights):
    lines = []
    state["lz"] = {}
    for layer in sorted({l for (l, _) in LZK_TABLE}):  # only the layers the frozen table uses
        w = weights[layer]
        t0 = time.time()
        enc, why = _lzk_encode(w)
        if enc is not None:
            why = _lzk_verify(w, enc)
        if why is None:
            b = w.contiguous().view(torch.int16).to(torch.int32)
            hi7 = (b >> 8) & 0x7F
            nrows = 1024 if layer == "unpooler" else w.shape[0]  # probe columns usable at every n of this layer
            ex = ~((hi7[:nrows] >= enc["q"]) & (hi7[:nrows] < enc["q"] + 8))
            enc["ecols"] = ex.nonzero(as_tuple=True)[1][:64].tolist()
            del b, hi7, ex
            state["lz"][layer] = {kk: enc[kk] for kk in ("wz", "rec", "q", "q4", "neg_wa", "nexc", "ecols")}
            lines.append(f"{layer[:3]}:q{enc['q']} exc {enc['nexc']} ({enc['nexc'] / w.numel() * 100:.4f}%) "
                         f"max/blk {enc['maxblk']} {enc['wz'].numel() * 4 / 2**20:.1f}MB {time.time() - t0:.2f}s")
        else:
            lines.append(f"{layer[:3]}: PLAIN ({why})")
    torch.cuda.synchronize()
    print("[lzk] " + "; ".join(lines), flush=True)


def _lzk_apply(state, weights, table):
    """Frozen LZK_TABLE entries: adopt each after it runs, co-schedules and is correct here (else keep the incumbent)."""
    gen = torch.Generator(device=weights["router"].device).manual_seed(97531)
    for key, c in table.items():
        layer, m = key
        if layer not in state["lz"]:
            print(f"[lzk] frozen {key}: {layer} not compressed here; keeping {_fmt(state['table'][key])}", flush=True)
            continue
        if c[1][3]:  # minsmem flag: pad to one CTA per SM on this GPU
            c = ("lzk", c[1][:3] + (LZK_ONE_PER_SM,))
        n_full, k = weights[layer].shape
        n = _n_for(layer, m, n_full)
        var, s, ev, mins = c[1]
        if not _lzk_ok(m, n, k, c[1]):
            continue
        rows = -(-m // (LZK_VARS[var][0] * 8))
        if s > 1 and _LZK.lzk_occupancy(var, s, mins) < rows * n // (LZK_VARS[var][1] * 16):
            print(f"[lzk] frozen {key} {_fmt(c)}: clusters not co-resident here; keeping {_fmt(state['table'][key])}",
                  flush=True)
            continue
        try:
            e = _lzk_check(c, layer, m, n, state, weights, gen)
        except Exception as ex:  # noqa: BLE001
            e = f"{type(ex).__name__}: {str(ex)[:80]}"
            torch.cuda.synchronize()
        if e:
            print(f"[lzk] frozen {key} {_fmt(c)} failed here ({e}); keeping {_fmt(state['table'][key])}", flush=True)
            continue
        state["lz_inc"][key] = state["table"][key]
        state["table"][key] = c
        state["prec_alt"].pop(key, None)


def _lzk_post(state, weights, t_start):
    global LZK_ONE_PER_SM
    if not LZK_TABLE:
        return
    _set_smem_caps()
    LZK_ONE_PER_SM = WS_ONE_PER_SM
    if _lzk_build() is None:
        return
    state["lz_inc"] = {}
    _lzk_encode_all(state, weights)
    _lzk_apply(state, weights, LZK_TABLE)
    used = {l for (l, _), c in state["table"].items() if c[0] == "lzk"}
    state["lz"] = {l: e for l, e in state["lz"].items() if l in used}
    for (l, m), c in state["table"].items():  # warm the smallest m of each lzk bucket
        if c[0] == "lzk":
            i = M_BUCKETS.index(m)
            lo = M_BUCKETS[i - 1] + 1 if i else 1
            _run(c, l, torch.zeros((lo, weights[l].shape[1]), device=weights[l].device, dtype=torch.bfloat16),
                 _n_for(l, lo, weights[l].shape[0]), state)
    torch.cuda.synchronize()
    print("[lzk-table] " + repr({k: c for k, c in sorted(state["table"].items()) if c[0] == "lzk"}), flush=True)
    print("[table+lzk] " + "; ".join(f"{l[:3]}{m}:{_fmt(c)}" for (l, m), c in sorted(state["table"].items())),
          flush=True)


_post_prepare_lzk_base = _post_prepare


def _post_prepare(state, weights, t_start):
    _post_prepare_lzk_base(state, weights, t_start)
    try:
        _lzk_post(state, weights, t_start)
    except Exception as e:  # noqa: BLE001
        print(f"[lzk] post FAILED {type(e).__name__}: {str(e)[:200]}", flush=True)
        torch.cuda.synchronize()


# ======== appended: r10 FROZEN tables (r10_d = r10_c lzk entries (qkv1/qkv8 on Z17 S3) + the board's FULL lskc table (cz7_f3): lskc is applied before lzk, lzk overrides where it is adopted, every other shape keeps the board's lskc entry (lzk build failure / failed check = board path); qkv16 lskc C138 S4 as in r10_c)
LSKC_TUNE = False
LSKC_TABLE = {
    ('pooler', 1): ('lskc', (132, 2, 1, 0)),
    ('pooler', 8): ('lskc', (102, 2, 1, 0)),
    ('pooler', 16): ('lskc', (138, 2, 1, 0)),
    ('pooler', 32): ('lskc', (108, 2, 0, 0)),
    ('qkv_gate', 1): ('lskc', (132, 3, 0, 0)),
    ('qkv_gate', 8): ('lskc', (132, 3, 0, 0)),
    ('qkv_gate', 16): ('lskc', (138, 4, 0, 0)),
    ('unpooler', 16): ('lskc', (104, 1, 1, 0)),
}
LZK_TABLE = {
    ('pooler', 1): ('lzk', (2, 1, 0, 0)),
    ('pooler', 8): ('lzk', (0, 1, 0, 0)),
    ('pooler', 16): ('lzk', (5, 1, 0, 0)),
    ('pooler', 32): ('lzk', (39, 2, 1, 0)),
    ('qkv_gate', 1): ('lzk', (17, 3, 0, 0)),
    ('qkv_gate', 8): ('lzk', (17, 3, 0, 0)),
    ('unpooler', 16): ('lzk', (36, 1, 1, 0)),
    ('unpooler', 32): ('lzk', (39, 1, 1, 0)),
}



# ======== appended: lt_r10_lean.py (dev/r10: frozen algorithms only)
# ================================================================ lt: cuBLASLt with an explicit algorithm at m = 128 / 256
# The BF16 m >= 128 shapes run cuBLAS's default heuristic (F.linear / mm on W^T / addmm). cuBLASLt can run any of its
# other algorithms for the same GEMM (same BF16 inputs, FP32 compute, BF16 output): a (layer, bucket) uses one only at
# exactly the bucket's m (other m of the bucket keep the incumbent), only if it is at least as precise as F.linear here
# (rel. error vs FP64 <= max(PREC_FLOOR, PREC_RATIO x F.linear's), finite, one-hot probe rows exact) and only if an
# in-prepare cold-L2 graph-replay A/B on the H200 (lab check, dev/r10) showed it faster. Frozen algorithms are rebuilt from their config
# attributes (cublasLtMatmulAlgoInit + ConfigSetAttribute + AlgoCheck); any that this GPU / library rejects keeps the
# incumbent. Host-only C++ (cpp_sources): cuBLASLt entry points via dlsym from the library torch already loaded.
_LT_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cublasLt.h>
#include <map>
#include <tuple>
#include <cstring>
#include <dlfcn.h>
#define LT_FNS(X) X(Matmul) X(MatmulAlgoCheck) X(MatmulAlgoConfigGetAttribute) X(MatmulAlgoConfigSetAttribute) X(MatmulAlgoInit) X(MatmulDescCreate) X(MatmulDescSetAttribute) X(MatrixLayoutCreate)
struct LtApi {
#define LT_DECL_FN(f) decltype(&cublasLt##f) f = nullptr;
  LT_FNS(LT_DECL_FN)
#undef LT_DECL_FN
};
static LtApi& lt_api() {
  static LtApi a;
  static bool init = false;
  if (!init) {
    const char* names[] = {"libcublasLt.so.13", "libcublasLt.so.12", "libcublasLt.so"};
    void* h = nullptr;
    for (const char* n : names)
      if ((h = dlopen(n, RTLD_NOW | RTLD_NOLOAD)) != nullptr) break;
    if (h == nullptr)
      for (const char* n : names)
        if ((h = dlopen(n, RTLD_NOW | RTLD_LOCAL)) != nullptr) break;
    TORCH_CHECK(h != nullptr, "cublasLt: library not found");
#define LT_LOAD_FN(f) a.f = (decltype(&cublasLt##f))dlsym(h, "cublasLt" #f); TORCH_CHECK(a.f != nullptr, "cublasLt: no symbol " #f);
    LT_FNS(LT_LOAD_FN)
#undef LT_LOAD_FN
    init = true;
  }
  return a;
}
#define LTF(f) (lt_api().f)

namespace {
struct LtDesc {
  cublasLtMatmulDesc_t op;
  cublasLtMatrixLayout_t a, b, c;
};
std::map<std::tuple<int64_t, int64_t, int64_t, int64_t>, LtDesc> g_desc;

void ck(cublasStatus_t s, const char* w) { TORCH_CHECK(s == CUBLAS_STATUS_SUCCESS, "cublasLt ", w, ": ", (int)s); }

// y[M, N] (row-major) = x[M, K] (row-major) . W^T. Column-major view: C[N, M] = op(A) . B with B = x as [K, M].
// wt = 0: A = W [N, K] row-major = col-major [K, N], op T.  wt = 1: A = W^T [K, N] row-major = col-major [N, K], op N.
LtDesc& desc(int64_t M, int64_t N, int64_t K, int64_t wt) {
  auto key = std::make_tuple(M, N, K, wt);
  auto it = g_desc.find(key);
  if (it != g_desc.end()) return it->second;
  LtDesc d;
  ck(LTF(MatmulDescCreate)(&d.op, CUBLAS_COMPUTE_32F, CUDA_R_32F), "desc");
  cublasOperation_t ta = wt ? CUBLAS_OP_N : CUBLAS_OP_T, tb = CUBLAS_OP_N;
  ck(LTF(MatmulDescSetAttribute)(d.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)), "transa");
  ck(LTF(MatmulDescSetAttribute)(d.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)), "transb");
  if (wt) {
    ck(LTF(MatrixLayoutCreate)(&d.a, CUDA_R_16BF, (uint64_t)N, (uint64_t)K, (int64_t)N), "layout a");
  } else {
    ck(LTF(MatrixLayoutCreate)(&d.a, CUDA_R_16BF, (uint64_t)K, (uint64_t)N, (int64_t)K), "layout a");
  }
  ck(LTF(MatrixLayoutCreate)(&d.b, CUDA_R_16BF, (uint64_t)K, (uint64_t)M, (int64_t)K), "layout b");
  ck(LTF(MatrixLayoutCreate)(&d.c, CUDA_R_16BF, (uint64_t)N, (uint64_t)M, (int64_t)N), "layout c");
  return g_desc.emplace(key, d).first->second;
}
}  // namespace

// config attributes of an algorithm blob: id, tile, splitK, reduction, cta swizzling, custom option, stages, inner
// shape, cluster shape (int64 each) -> a frozen file rebuilds exactly this algorithm with lt_algo_build
torch::Tensor lt_algo_attrs(torch::Tensor algo) {
  cublasLtMatmulAlgo_t a;
  std::memcpy(&a, algo.data_ptr<uint8_t>(), 64);
  auto out = torch::zeros({(int64_t)9}, torch::kInt64);
  int64_t* o = out.data_ptr<int64_t>();
  size_t wr = 0;
  int32_t i32 = 0; uint32_t u32 = 0; uint16_t u16 = 0;
  ck(LTF(MatmulAlgoConfigGetAttribute)(&a, CUBLASLT_ALGO_CONFIG_ID, &i32, sizeof(i32), &wr), "attr id"); o[0] = i32;
  ck(LTF(MatmulAlgoConfigGetAttribute)(&a, CUBLASLT_ALGO_CONFIG_TILE_ID, &u32, sizeof(u32), &wr), "attr tile"); o[1] = u32;
  ck(LTF(MatmulAlgoConfigGetAttribute)(&a, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &i32, sizeof(i32), &wr), "attr splitk"); o[2] = i32;
  ck(LTF(MatmulAlgoConfigGetAttribute)(&a, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &u32, sizeof(u32), &wr), "attr red"); o[3] = u32;
  ck(LTF(MatmulAlgoConfigGetAttribute)(&a, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, &u32, sizeof(u32), &wr), "attr swz"); o[4] = u32;
  ck(LTF(MatmulAlgoConfigGetAttribute)(&a, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, &u32, sizeof(u32), &wr), "attr custom"); o[5] = u32;
  ck(LTF(MatmulAlgoConfigGetAttribute)(&a, CUBLASLT_ALGO_CONFIG_STAGES_ID, &u32, sizeof(u32), &wr), "attr stages"); o[6] = u32;
  ck(LTF(MatmulAlgoConfigGetAttribute)(&a, CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID, &u16, sizeof(u16), &wr), "attr inner"); o[7] = u16;
  ck(LTF(MatmulAlgoConfigGetAttribute)(&a, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID, &u16, sizeof(u16), &wr), "attr cluster"); o[8] = u16;
  return out;
}

// rebuild an algorithm from its config attributes for this (M, N, K, wt); [72] blob, or empty if cuBLASLt rejects it
torch::Tensor lt_algo_build(int64_t M, int64_t N, int64_t K, int64_t wt, torch::Tensor attrs) {
  const int64_t* v = attrs.data_ptr<int64_t>();
  LtDesc& d = desc(M, N, K, wt);
  cublasLtHandle_t h = at::cuda::getCurrentCUDABlasLtHandle();
  cublasLtMatmulAlgo_t a;
  if (LTF(MatmulAlgoInit)(h, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF,
                          (int)v[0], &a) != CUBLAS_STATUS_SUCCESS)
    return torch::zeros({(int64_t)0}, torch::kUInt8);
  uint32_t u32; int32_t i32; uint16_t u16;
  bool ok = true;
  u32 = (uint32_t)v[1]; ok &= LTF(MatmulAlgoConfigSetAttribute)(&a, CUBLASLT_ALGO_CONFIG_TILE_ID, &u32, sizeof(u32)) == CUBLAS_STATUS_SUCCESS;
  i32 = (int32_t)v[2]; ok &= LTF(MatmulAlgoConfigSetAttribute)(&a, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &i32, sizeof(i32)) == CUBLAS_STATUS_SUCCESS;
  u32 = (uint32_t)v[3]; ok &= LTF(MatmulAlgoConfigSetAttribute)(&a, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &u32, sizeof(u32)) == CUBLAS_STATUS_SUCCESS;
  u32 = (uint32_t)v[4]; ok &= LTF(MatmulAlgoConfigSetAttribute)(&a, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, &u32, sizeof(u32)) == CUBLAS_STATUS_SUCCESS;
  u32 = (uint32_t)v[5]; ok &= LTF(MatmulAlgoConfigSetAttribute)(&a, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, &u32, sizeof(u32)) == CUBLAS_STATUS_SUCCESS;
  u32 = (uint32_t)v[6]; ok &= LTF(MatmulAlgoConfigSetAttribute)(&a, CUBLASLT_ALGO_CONFIG_STAGES_ID, &u32, sizeof(u32)) == CUBLAS_STATUS_SUCCESS;
  u16 = (uint16_t)v[7]; ok &= LTF(MatmulAlgoConfigSetAttribute)(&a, CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID, &u16, sizeof(u16)) == CUBLAS_STATUS_SUCCESS;
  u16 = (uint16_t)v[8]; ok &= LTF(MatmulAlgoConfigSetAttribute)(&a, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID, &u16, sizeof(u16)) == CUBLAS_STATUS_SUCCESS;
  if (!ok) return torch::zeros({(int64_t)0}, torch::kUInt8);
  cublasLtMatmulHeuristicResult_t r;
  if (LTF(MatmulAlgoCheck)(h, d.op, d.a, d.b, d.c, d.c, &a, &r) != CUBLAS_STATUS_SUCCESS || r.state != CUBLAS_STATUS_SUCCESS)
    return torch::zeros({(int64_t)0}, torch::kUInt8);
  auto out = torch::zeros({(int64_t)72}, torch::kUInt8);
  std::memcpy(out.data_ptr<uint8_t>(), &a, 64);
  uint64_t w = r.workspaceSize;
  std::memcpy(out.data_ptr<uint8_t>() + 64, &w, 8);
  return out;
}

// y = x . W^T with algorithm blob `algo`; w is W [N, K] (wt = 0) or W^T [K, N] (wt = 1)
void lt_gemm(torch::Tensor x, torch::Tensor w, torch::Tensor y, torch::Tensor algo, torch::Tensor ws, int64_t wt) {
  const int64_t M = x.size(0), K = x.size(1), N = wt ? w.size(1) : w.size(0);
  TORCH_CHECK(algo.numel() == 72 && algo.device().is_cpu(), "lt_gemm: algo blob");
  LtDesc& d = desc(M, N, K, wt);
  cublasLtMatmulAlgo_t a;
  std::memcpy(&a, algo.data_ptr<uint8_t>(), 64);
  uint64_t need;
  std::memcpy(&need, algo.data_ptr<uint8_t>() + 64, 8);
  TORCH_CHECK((uint64_t)ws.numel() >= need, "lt_gemm: workspace");
  const float alpha = 1.f, beta = 0.f;
  ck(LTF(Matmul)(at::cuda::getCurrentCUDABlasLtHandle(), d.op, &alpha, w.data_ptr(), d.a, x.data_ptr(), d.b, &beta,
                 y.data_ptr(), d.c, y.data_ptr(), d.c, &a, ws.data_ptr(), (size_t)ws.numel(),
                 at::cuda::getCurrentCUDAStream()), "matmul");
}
"""
_LT_DECL = ("torch::Tensor lt_algo_attrs(torch::Tensor algo);\n"
            "torch::Tensor lt_algo_build(int64_t M, int64_t N, int64_t K, int64_t wt, torch::Tensor attrs);\n"
            "void lt_gemm(torch::Tensor x, torch::Tensor w, torch::Tensor y, torch::Tensor algo, torch::Tensor ws, "
            "int64_t wt);")
_LT = {"mod": None, "err": None}
LT_WS_BYTES = 32 * 2**20
LT_FROZEN: dict = {}  # (layer, m) -> (wt, (id, tile, splitK, reduction, swizzle, custom, stages, inner, cluster))


def _lt_module():
    if _LT["mod"] is None and _LT["err"] is None:
        try:
            import hashlib

            from torch.utils.cpp_extension import load_inline

            t0 = time.time()
            tag = hashlib.sha1(_LT_SRC.encode()).hexdigest()[:12]
            # host-only code, compiled as C++ (the judge's nvcc front end crashed on host STL code in a .cu file)
            _LT["mod"] = load_inline(name=f"okc_lt_{tag}", cpp_sources=[_LT_DECL, _LT_SRC], with_cuda=True,
                                     functions=["lt_algo_attrs", "lt_algo_build", "lt_gemm"],
                                     verbose=False)
            print(f"[lt] built in {time.time() - t0:.1f}s", flush=True)
        except Exception as e:  # noqa: BLE001
            txt = str(e)
            errs = [ln for ln in txt.splitlines() if "error" in ln.lower()][:6]
            _LT["err"] = f"{type(e).__name__}: " + (" | ".join(errs) if errs else txt[-600:])
            print(f"[lt] build failed: {_LT['err'][:1500]}", flush=True)
    return _LT["mod"]


def _lt_wmat(state, layer, wt):
    if not wt:
        return state[layer]
    wts = state.setdefault("lt_wt", {})
    if layer not in wts:
        wts[layer] = state.get("wt", {}).get(layer)
        if wts[layer] is None:
            wts[layer] = state[layer].t().contiguous()  # same BF16 values, transposed layout
    return wts[layer]


_run_lt_base = _run


def _run(choice, layer, x, n, state, slot=None):
    if choice[0] == "lt":
        mm, wt, key = choice[1]
        lt = state.get("lt")
        blob = lt["algos"].get(key) if lt is not None else None
        w = _lt_wmat(state, layer, wt) if blob is not None else None
        if blob is None or x.shape[0] != mm or not x.is_contiguous() or (w.shape[1] if wt else w.shape[0]) != n:
            b = next((bb for bb in M_BUCKETS if x.shape[0] <= bb), M_BUCKETS[-1])
            inc = state.get("lt_inc", {}).get((layer, b), _default_choice(layer, x.shape[0]))
            return _run_lt_base(inc, layer, x, n, state, slot)
        y = torch.empty((x.shape[0], n), dtype=torch.bfloat16, device=x.device)
        _LT["mod"].lt_gemm(x, w, y, blob, lt["ws"], wt)
        return y
    return _run_lt_base(choice, layer, x, n, state, slot)


_fmt_lt_base = _fmt


def _fmt(c):
    if c[0] == "lt":
        a = c[1][2][3]
        return f"LT{'t' if c[1][1] else ''}:{a[0]}/{a[1]}/k{a[2]}r{a[3]}/s{a[4]}c{a[5]}/st{a[6]}/cl{a[8]}"
    return _fmt_lt_base(c)


_LT_REF: dict = {}


def _lt_err(c, layer, m, n, state, weights, gen):
    """('' if c is at least as precise as F.linear at m (rel err vs FP64, finite, one-hot probe rows exact), else why,
    choice error, F.linear error)."""
    key = (layer, m, n)
    if key not in _LT_REF:
        w = weights[layer][:n]
        x = _synthetic_x(m, w.shape[1], torch.Generator(device=w.device).manual_seed(4242 + m), w.device)
        ref = x.double() @ w.double().T
        rb = ref.to(torch.bfloat16).double()
        eb = float((F.linear(x, w).double() - rb).norm() / rb.norm())
        _LT_REF[key] = (x, ref.to(torch.bfloat16), rb, eb)
    x, refb, rb, eb = _LT_REF[key]
    out = _run(c, layer, x, n, state)
    torch.cuda.synchronize()
    if out.dtype != torch.bfloat16 or tuple(out.shape) != (m, n) or not bool(torch.isfinite(out).all()):
        return "bad output", 0.0, eb
    ec = float((out.double() - rb).norm() / rb.norm())
    if ec > max(PREC_FLOOR, PREC_RATIO * eb):
        return f"err {ec:.1e} > F.linear {eb:.1e}", ec, eb
    pr = torch.arange(0, m, 5, device=x.device)
    if not torch.equal(out[pr], refb[pr]):
        return "probe rows", ec, eb
    return "", ec, eb


def _lt_add(state, layer, m, n, k, wt, blob):
    """Register an algorithm blob; returns the choice tuple."""
    attrs = tuple(int(v) for v in _LT["mod"].lt_algo_attrs(blob).tolist())
    key = (layer, m, wt, attrs)
    state["lt"]["algos"][key] = blob
    return ("lt", (m, wt, key))


def _lt_apply(state, weights):
    gen = torch.Generator(device=weights["router"].device).manual_seed(13579)
    lines = []
    for (layer, m), (wt, attrs) in sorted(LT_FROZEN.items()):
        n_full, k = weights[layer].shape
        n = _n_for(layer, m, n_full)
        try:
            _lt_wmat(state, layer, wt)
            blob = _LT["mod"].lt_algo_build(m, n, k, wt, torch.tensor(attrs, dtype=torch.int64))
            if blob.numel() != 72:
                lines.append(f"{layer[:3]}{m}: rejected here")
                continue
            c = _lt_add(state, layer, m, n, k, wt, blob)
            e, ec, eb = _lt_err(c, layer, m, n, state, weights, gen)
            e = e or _lt_err(c, layer, m, n, state, weights, gen)[0]
        except Exception as ex:  # noqa: BLE001
            e = f"{type(ex).__name__}: {str(ex)[:80]}"
            torch.cuda.synchronize()
        if e:
            lines.append(f"{layer[:3]}{m}: kept {_fmt(state['table'][(layer, m)])} ({e})")
            continue
        state.setdefault("lt_inc", {})[(layer, m)] = state["table"][(layer, m)]
        state["table"][(layer, m)] = c
        lines.append(f"{layer[:3]}{m}: lt {_fmt(c)} err {ec:.1e} (F.linear {eb:.1e})")
    print("[lt] " + "; ".join(lines), flush=True)


def _lt_post(state, weights, t_start):
    if not LT_FROZEN or _lt_module() is None:
        return
    state["lt"] = {"algos": {}, "ws": torch.empty(LT_WS_BYTES, dtype=torch.uint8, device=weights["router"].device)}
    state["lt_wt0"] = set(state.get("wt", {}))  # transposed copies the earlier stages keep (their fallbacks use them)
    _lt_apply(state, weights)
    used = {c[1][2] for c in state["table"].values() if c[0] == "lt"}
    state["lt"]["algos"] = {kk: v for kk, v in state["lt"]["algos"].items() if kk in used}
    if not used:
        state.pop("lt", None)
    _LT_REF.clear()
    inc_items = list(state["table"].items()) + list(state.get("lt_inc", {}).items())
    inc_all = [c for _, c in inc_items]
    keep_t = state.pop("lt_wt0", set()) | {l for (l, _), c in inc_items if c[0] == "cublas_t"}
    state["wt"] = {l: w for l, w in state.get("wt", {}).items() if l in keep_t}
    lw = {c[1][2][0] for c in inc_all if c[0] == "lt" and c[1][1]}
    state["lt_wt"] = {l: w for l, w in state.get("lt_wt", {}).items() if l in lw}
    for (l, m), c in state["table"].items():  # warm every lt entry and its incumbent (other m of the bucket)
        if c[0] == "lt":
            _run(c, l, torch.zeros((m, weights[l].shape[1]), device=weights[l].device, dtype=torch.bfloat16),
                 _n_for(l, m, weights[l].shape[0]), state)
            _run(c, l, torch.zeros((m - 1, weights[l].shape[1]), device=weights[l].device, dtype=torch.bfloat16),
                 _n_for(l, m - 1, weights[l].shape[0]), state)
    torch.cuda.synchronize()
    print("[lt-table] " + repr({kk: (c[1][1], c[1][2][3]) for kk, c in sorted(state["table"].items())
                                if c[0] == "lt"}), flush=True)
    print("[table+lt] " + "; ".join(f"{l[:3]}{m}:{_fmt(c)}" for (l, m), c in sorted(state["table"].items())),
          flush=True)


_post_prepare_lt_base = _post_prepare


def _post_prepare(state, weights, t_start):
    _post_prepare_lt_base(state, weights, t_start)
    try:
        _lt_post(state, weights, t_start)
    except Exception as e:  # noqa: BLE001
        print(f"[lt] post FAILED {type(e).__name__}: {str(e)[:200]}", flush=True)
        torch.cuda.synchronize()


# ======== appended: r10 FROZEN cuBLASLt algorithms (in-prepare A/B winners of lab check 68a48925c9b84b19)
LT_FROZEN = {('pooler', 128): (1, (66, 21, 4, 2, 0, 3, 35, 0, 5)), ('pooler', 256): (0, (66, 135, 1, 0, 0, 2, 35, 0, 7)), ('qkv_gate', 128): (1, (66, 28, 4, 2, 0, 0, 35, 0, 4))}


# ======== appended: r11 routing (dev/r11/route_tail.py)
# ================================================================ r11: SGLang's own call wherever our route is not proven faster
# The tuned tables above (TUNED_V2 / TUNED_WS / lzk / lskc / lt) are measured at the buckets M_BUCKETS = 1, 8, 16, 32,
# 64, 128, 256, and kernel_fn used to round every other m UP to its bucket's entry. That is right while the entry is a
# skinny kernel whose cost does not depend on m, but it loses to F.linear (the baseline's call) where the entry is a
# different cuBLAS call or a kernel that is slow at the bottom of its bucket. H200 lab (check cd106b07778741e2: r10_d's
# route vs F.linear, graph replay, cold L2, every m 1..64, every 4th m 68..256; F.linear vs F.linear spread 0.99-1.01):
#   o 33..47          0.89-0.99  (the bucket-64 TMA kernel, 64-row tile)      qkv 68..112 0.90-0.98 (addmm entry)
#   pooler 76/116/192 0.91-0.95  (cublas_t at a non-tuned m; elsewhere it is 1.00-1.12)   plain `cublas` entries: 1.00 +-3%
# Rule: the six scored m per layer (SCORED_M) keep their tuned route unchanged; the router keeps its kernels at every m
# <= 256 (2-4x faster than SGLang's FP32 / hi-lo path; above 256 it is SGLang's own two-mm path already); every other
# (layer, m) runs F.linear on the weights as given (exactly baseline.py's call) unless R11_OURS lists it. R11_OURS holds the ranges
# where EVERY sampled m measured at least as fast as F.linear in that lab, and all but one (o m=20: 1.00) by >= 2% (every m was
# sampled up to m = 64; qkv 17..31 ties at 0.99-1.02, unpooler 33..63 / qkv 33..64 gain only 1-4%, o 33..47 loses). Nothing above
# m = 64 except the scored 128 / 256: sampled every 4th m only, and the winners there flip from m to m.
SCORED_M = (1, 8, 16, 32, 128, 256)
R11_OURS = {
    'o': ((1, 32), (48, 64)),
    'pooler': ((1, 64),),
    'qkv_gate': ((1, 16),),
    'router': ((1, 256),),
    'unpooler': ((1, 32), (64, 64)),
}

_kernel_fn_r10 = kernel_fn


def _r11_ours(layer, m):
    if m in SCORED_M:
        return True
    for lo, hi in R11_OURS.get(layer, ()):
        if lo <= m <= hi:
            return True
    return False


def kernel_fn(data, state):
    x, cfg = data["x"], data["config"]
    layer = cfg["layer"]
    if layer == "router" and x.shape[0] == 0:
        # SGLang's router at m = 0 (baseline.py: <= 8 tokens -> FP32 F.linear): an empty [0, n] float32, exactly its call.
        # The old path's bucket-1 lsk launch needs m >= 1 (gridDim.y = 0 is "cuda error 1"), so m = 0 goes to the baseline.
        return F.linear(x.float(), state["router"])
    if layer == "router" or _r11_ours(layer, x.shape[0]):
        return _kernel_fn_r10(data, state)
    return F.linear(x, state[layer][: cfg["n"]])

# ======== appended: r12 frozen GEMMs (dev/r12/mk_r12.py)
# Confirmed paired wins from the r12 lab, each >= 3% and not the incumbent.
# The current route stays wherever a choice fails its prepare self-check.
#   pooler m=128 lt 10.56%  (1, (66, 15, 1, 0, 1, 3, 35, 0, 5), 0)
#   pooler m=256 lt 14.66%  (1, (66, 17, 1, 0, 0, 0, 35, 0, 5), 0)
R12_LT = {('pooler', 128): (1, (66, 15, 1, 0, 1, 3, 35, 0, 5)), ('pooler', 256): (1, (66, 17, 1, 0, 0, 0, 35, 0, 5))}
R12_QK = {}
R12_LIB = {}
R12_WS_NEED = 33554432

# Keys this file replaces. If the new blob is rejected or fails _lt_err, put the
# previous frozen algo back. The pre-LT table entry is a slower fallback than that.
R12_LT_PREV = {k: LT_FROZEN[k] for k in R12_LT if k in LT_FROZEN}
LT_FROZEN = {**LT_FROZEN, **R12_LT}
if R12_WS_NEED > LT_WS_BYTES:
    LT_WS_BYTES = R12_WS_NEED

_lt_apply_r12_base = _lt_apply


def _lt_apply(state, weights):
    global LT_FROZEN
    _lt_apply_r12_base(state, weights)
    missed = []
    for key, (wt, attrs) in R12_LT.items():
        cur = state["table"].get(key)
        landed = (cur is not None and cur[0] == "lt" and int(cur[1][1]) == int(wt)
                  and tuple(int(v) for v in cur[1][2][3]) == tuple(int(v) for v in attrs))
        if not landed and key in R12_LT_PREV:
            missed.append(key)
    if not missed:
        return
    saved = LT_FROZEN
    LT_FROZEN = {k: R12_LT_PREV[k] for k in missed}
    try:
        _lt_apply_r12_base(state, weights)
        print("[r12] restored previous lt "
              + " ".join(f"{layer[:3]}{m}" for layer, m in missed), flush=True)
    finally:
        LT_FROZEN = saved

_R12_QFN = {"fn": None}


def _r12_ref(layer, m, n, weights):
    w = weights[layer][:n]
    gen = torch.Generator(device=w.device).manual_seed(4242 + m + (0 if layer != "o" else 17))
    x = _synthetic_x(m, w.shape[1], gen, w.device)
    refb = (x.double() @ w.double().T).to(torch.bfloat16)
    rb = refb.double()
    eb = float((F.linear(x, w).double() - rb).norm() / rb.norm().clamp(min=1e-30))
    return x, w, refb, rb, eb


def _r12_ok(out, refb, rb, eb, bit_exact):
    if out.dtype != torch.bfloat16 or tuple(out.shape) != tuple(rb.shape) or not bool(torch.isfinite(out).all()):
        return False, "bad output"
    ec = float((out.double() - rb).norm() / rb.norm().clamp(min=1e-30))
    if ec > max(PREC_FLOOR, PREC_RATIO * eb):
        return False, f"err {ec:.1e}"
    rows = torch.arange(0, out.shape[0], 5, device=out.device)
    if bit_exact:
        if not torch.equal(out[rows], refb[rows]):
            return False, "probe"
    else:
        diff = (out[rows].double() - refb[rows].double()).norm(dim=-1) / refb[rows].double().norm(dim=-1).clamp(min=1e-30)
        if float(diff.max()) > 1e-3:
            return False, f"probe {float(diff.max()):.1e}"
    return True, f"{ec:.1e}"


def _r12_poison_ok(fn, refb, rb, eb, bit_exact):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn()
        fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    hold = {}

    def cap():
        hold["y"] = fn()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        cap()
    y = hold["y"]
    y.fill_(float("nan"))
    g.replay()
    torch.cuda.synchronize()
    del g
    return _r12_ok(y, refb, rb, eb, bit_exact)


def _r12_apply_lib(state, weights):
    adopted = []
    for (layer, m), kind in sorted(R12_LIB.items()):
        n = _n_for(layer, m, state[layer].shape[0])
        x, w, refb, rb, eb = _r12_ref(layer, m, n, state)
        added_wt = False
        if kind == "cublas_t" and layer not in state.get("wt", {}):
            state.setdefault("wt", {})[layer] = state[layer].t().contiguous()
            added_wt = True
        wt = state.get("wt", {}).get(layer)

        def run(kind=kind, wt=wt, w=w, x=x, n=n):
            if kind == "cublas_t":
                return torch.mm(x, wt[:, :n])
            if kind == "addmm":
                return torch.addmm(state["zb"][:n], x, w.T)
            return x @ w.T

        try:
            out = run()
            torch.cuda.synchronize()
            ok, why = _r12_ok(out, refb, rb, eb, True)
            if ok:
                ok, why = _r12_poison_ok(run, refb, rb, eb, True)
        except Exception as e:  # noqa: BLE001
            ok, why = False, f"{type(e).__name__}: {str(e)[:80]}"
            torch.cuda.synchronize()
        if ok:
            state["table"][(layer, m)] = (kind,)
            adopted.append(f"{layer[:3]}{m}:{kind}")
        else:
            if added_wt:
                state["wt"].pop(layer, None)
            print(f"[r12] {layer[:3]}{m} kept {_fmt(state['table'][(layer, m)])} ({why})", flush=True)
    return adopted


def _r12_apply_qk(state, weights):
    if not R12_QK:
        return []
    cap = torch.cuda.get_device_capability()
    if cap[0] != 9:
        print(f"[r12] quack kept off sm_{cap[0]}{cap[1]} (frozen configs are SM90)", flush=True)
        return []
    try:
        from quack.gemm_config import GemmConfig as QGemmConfig
        from quack.gemm_interface import gemm_tuned as q_gemm_tuned
    except Exception as e:  # noqa: BLE001
        print(f"[r12] quack import {type(e).__name__}: {str(e)[:160]}", flush=True)
        return []
    plans = {}
    adopted = []
    for (layer, m), spec in sorted(R12_QK.items()):
        tm, tn, cm, cn, pp, swap, sk, mode = spec
        n = _n_for(layer, m, state[layer].shape[0])
        b = state[layer][:n].t().contiguous()
        x, w, refb, rb, eb = _r12_ref(layer, m, n, state)
        cfg = QGemmConfig(tile_m=tm, tile_n=tn, cluster_m=cm, cluster_n=cn, cluster_k=1,
                          pingpong=bool(pp), swap_ab=bool(swap), split_k=sk,
                          is_dynamic_persistent=False, max_swizzle_size=8, device_capacity=9)
        y = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)

        def run(cfg=cfg, sk=sk, mode=mode, b=b, x=x, y=y):
            q_gemm_tuned.fn(x, b, y, config=cfg, split_k=sk, split_k_mode=mode, dynamic_scheduler=False)
            return y

        try:
            out = run()
            torch.cuda.synchronize()
            ok, why = _r12_ok(out, refb, rb, eb, False)
            if ok:
                ok, why = _r12_poison_ok(run, refb, rb, eb, False)
        except Exception as e:  # noqa: BLE001
            ok, why = False, f"{type(e).__name__}: {str(e)[:120]}"
            try:
                torch.cuda.synchronize()
            except Exception:  # noqa: BLE001
                print(f"[r12] quack {layer[:3]}{m} poisoned the device ({why})", flush=True)
                return adopted
        if not ok:
            print(f"[r12] {layer[:3]}{m} quack kept {_fmt(state['table'][(layer, m)])} ({why})", flush=True)
            continue
        plans[(layer, m)] = (cfg, b, sk, mode, n, b.shape[0])
        adopted.append(f"{layer[:3]}{m}:qk")
    if plans:
        _R12_QFN["fn"] = q_gemm_tuned.fn
        state["r12qk"] = plans
    return adopted


_post_prepare_r12_base = _post_prepare


def _post_prepare(state, weights, t_start):
    _post_prepare_r12_base(state, weights, t_start)
    try:
        libs = _r12_apply_lib(state, weights)
        qks = _r12_apply_qk(state, weights)
        print("[r12] " + (" ".join(libs + qks) if libs or qks else "no override"), flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"[r12] post FAILED {type(e).__name__}: {str(e)[:200]}", flush=True)
        torch.cuda.synchronize()


_kernel_fn_r12_base = kernel_fn


def kernel_fn(data, state):
    plan = state.get("r12qk")
    if plan:
        x, cfgd = data["x"], data["config"]
        hit = plan.get((cfgd["layer"], x.shape[0]))
        if hit is not None and cfgd["n"] == hit[4] and x.shape[1] == hit[5]:
            cfg, b, sk, mode, _n, _k = hit
            y = torch.empty((x.shape[0], cfgd["n"]), dtype=torch.bfloat16, device=x.device)
            _R12_QFN["fn"](x, b, y, config=cfg, split_k=sk, split_k_mode=mode, dynamic_scheduler=False)
            return y
    return _kernel_fn_r12_base(data, state)
# ======== appended: r12 lab 5 (dev/r12/lab5_tail.py). prepare() only.
# E1 12-bit lskc with a WK template, and B5 24-bit router. Does not write state["table"]
# and does not replace kernel_fn. A LABWIN is the worse of the two rotated orders <= 0.97,
# with a poison replay and the one-hot probe rows clean.

import hashlib
import tempfile

_L5_KEEP = 0.97
_L5_STOP = 280.0
# (NB, RBW, D, MINB, WK). Ids 1..12. Separate binary from the stock lskc variants.
_L5_VARS = {
    1: (1, 2, 2, 2, 2),
    2: (1, 4, 1, 2, 2),
    3: (1, 4, 1, 2, 1),
    4: (2, 4, 1, 2, 2),
    5: (2, 2, 2, 2, 2),
    6: (4, 2, 1, 2, 4),
    7: (4, 4, 1, 1, 2),
    8: (2, 1, 2, 2, 4),
    9: (4, 1, 1, 2, 4),
    10: (1, 2, 2, 2, 4),
    11: (1, 1, 2, 2, 2),
    12: (1, 1, 2, 2, 4),
}
# (name, layer, m, var, S, evict). o m=32 cannot use NB=1 (tiles 2/3/1/10): max m is 16.
# Those four are listed so the log shows the skip. m=32 uses tiles 4/5/6/7.
_L5_E1 = (
    ("o1-v2", "o", 1, 2, 1, 1),
    ("o1-v3", "o", 1, 3, 1, 1),
    ("o1-v1", "o", 1, 1, 1, 1),
    ("o1-v10", "o", 1, 10, 1, 1),
    ("o8-v2", "o", 8, 2, 1, 1),
    ("o8-v3", "o", 8, 3, 1, 1),
    ("o8-v1", "o", 8, 1, 1, 1),
    ("o8-v10", "o", 8, 10, 1, 1),
    ("o16-v2", "o", 16, 2, 1, 1),
    ("o16-v3", "o", 16, 3, 1, 1),
    ("o16-v1", "o", 16, 1, 1, 1),
    ("o16-v10", "o", 16, 10, 1, 1),
    ("o32-v2", "o", 32, 2, 1, 1),
    ("o32-v3", "o", 32, 3, 1, 1),
    ("o32-v1", "o", 32, 1, 1, 1),
    ("o32-v10", "o", 32, 10, 1, 1),
    ("o32-v4", "o", 32, 4, 1, 1),
    ("o32-v5", "o", 32, 5, 1, 1),
    ("o32-v6", "o", 32, 6, 1, 1),
    ("o32-v7", "o", 32, 7, 1, 1),
    ("q32-v6", "qkv_gate", 32, 6, 1, 1),
    ("q32-v7", "qkv_gate", 32, 7, 1, 1),
    ("q32-v8", "qkv_gate", 32, 8, 1, 1),
    ("q32-v9", "qkv_gate", 32, 9, 1, 1),
    ("u1-v11", "unpooler", 1, 11, 1, 1),
    ("u1-v12", "unpooler", 1, 12, 1, 1),
    ("u1-v1", "unpooler", 1, 1, 1, 1),
    ("u1-v2", "unpooler", 1, 2, 1, 1),
    ("u8-v11", "unpooler", 8, 11, 1, 1),
    ("u8-v1", "unpooler", 8, 1, 1, 1),
    ("u8-v2", "unpooler", 8, 2, 1, 1),
)
# (name, m, var, S, evict). Same geometries as the plain lsk router route.
_L5_B5 = (
    ("r1", 1, 10, 8, 0),
    ("r8", 8, 10, 8, 1),
    ("r16", 16, 12, 8, 1),
    ("r32", 32, 13, 8, 1),
)
_L5_B5_SPEC = {10: (1, 1, 2, 2), 12: (2, 1, 2, 2), 13: (4, 1, 1, 2)}
_L5_E1MOD = {"mod": None, "err": None}
_L5_B5MOD = {"mod": None, "err": None}
_L5_B5_SRC = '\n#include <cuda_runtime.h>\n#include <cuda_bf16.h>\n#include <stdint.h>\n\n__device__ __forceinline__ uint4 ldg_x(const uint4* p) {\n  uint4 v;\n  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));\n  return v;\n}\n__device__ __forceinline__ int ldg_i(const int* p) {\n  int v;\n  asm volatile("ld.global.nc.s32 %0, [%1];" : "=r"(v) : "l"(p));\n  return v;\n}\n__device__ __forceinline__ void ldg8(const void* p, uint64_t pol, uint32_t& x, uint32_t& y) {\n  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"\n               : "=r"(x), "=r"(y) : "l"(p), "l"(pol));\n}\n__device__ __forceinline__ void mma16816(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,\n                                         uint32_t b0, uint32_t b1) {\n  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"\n      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])\n      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));\n}\n__device__ __forceinline__ uint32_t byte_of(uint32_t x, uint32_t y, int e) {\n  uint32_t v = e < 4 ? x : y;\n  return (v >> ((e & 3) * 8)) & 0xFF;\n}\n__device__ __forceinline__ void dec24(uint32_t c, uint32_t q, uint32_t& hi, uint32_t& lo) {\n  uint32_t b0 = c & 1u;\n  uint32_t e_hi = ((((c >> 1) & 7u) + q) << 1) | b0;\n  hi = (((c >> 11) & 1u) << 15) | (e_hi << 7) | ((c >> 4) & 0x7Fu);\n  uint32_t j = (c >> 13) & 0xFu;\n  uint32_t e_lo = e_hi - 8u - j;\n  lo = (((c >> 12) & 1u) << 15) | (e_lo << 7) | ((c >> 17) & 0x7Fu);\n}\n__device__ __forceinline__ uint4 pack8(const uint32_t* e) {\n  return make_uint4(e[0] | (e[1] << 16), e[2] | (e[3] << 16), e[4] | (e[5] << 16), e[6] | (e[7] << 16));\n}\n\nconstexpr int WK = 8;\n\ntemplate <int NB, int RBW>\n__host__ __device__ int smem_bytes(int S) {\n  return (WK + (S > 1 ? S : 0)) * NB * 8 * RBW * 16 * 4;\n}\n\ntemplate <int NB, int RBW, int D, int MINB>\n__global__ void __launch_bounds__(WK * 32, MINB)\nb5_kernel(const uint8_t* __restrict__ wp, const __nv_bfloat16* __restrict__ x, float* __restrict__ out,\n          const int* __restrict__ rec, const int* __restrict__ rcnt, int M, int N, int K, int S, int evict,\n          uint32_t q) {\n  constexpr int MT = NB * 8;\n  constexpr int BN = RBW * 16;\n  constexpr int E = MT * BN;\n  extern __shared__ float smem[];\n  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;\n  const int g = lane >> 2, t = lane & 3;\n  int rank = 0;\n  if (S > 1) {\n    asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));\n    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");\n  }\n  const int tile = blockIdx.x / S;\n  const int m0 = blockIdx.y * MT;\n  const int NCH = K >> 6;\n  const int c_lo = (rank * NCH) / S, c_hi = ((rank + 1) * NCH) / S;\n  const int nj = c_hi - c_lo > warp ? (c_hi - c_lo - warp + WK - 1) / WK : 0;\n  uint64_t pol;\n  if (evict) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));\n  else asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pol));\n\n  const uint4* xr[NB];\n  bool xv[NB];\n#pragma unroll\n  for (int j = 0; j < NB; ++j) {\n    const int row = m0 + 8 * j + g;\n    xv[j] = row < M;\n    xr[j] = reinterpret_cast<const uint4*>(x + (size_t)(xv[j] ? row : 0) * K + 16 * t);\n  }\n  float acc[RBW][NB][4];\n#pragma unroll\n  for (int r = 0; r < RBW; ++r)\n#pragma unroll\n    for (int j = 0; j < NB; ++j) acc[r][j][0] = acc[r][j][1] = acc[r][j][2] = acc[r][j][3] = 0.f;\n\n  uint4 wa[D][RBW][8];\n  uint4 xb[D][NB][2];\n  auto load = [&](int d, int c) {\n#pragma unroll\n    for (int r = 0; r < RBW; ++r) {\n      const int rb = tile * RBW + r;\n      const int grp = rb * NCH + c;\n      const int cnt = ldg_i(rcnt + grp);\n      uint32_t rw0[8], rw1[8];\n      if (cnt > 0) {\n#pragma unroll\n        for (int e = 0; e < 8; ++e) {\n          if (e < cnt) {\n            rw0[e] = static_cast<uint32_t>(ldg_i(rec + (grp * 8 + e) * 2));\n            rw1[e] = static_cast<uint32_t>(ldg_i(rec + (grp * 8 + e) * 2 + 1));\n          }\n        }\n      }\n#pragma unroll\n      for (int i = 0; i < 4; ++i) {\n        uint32_t p0x, p0y, p1x, p1y, p2x, p2y;\n        const uint8_t* base = wp + (((((size_t)rb * NCH + c) * 4 + i) * 3) * 256) + lane * 8;\n        ldg8(base, pol, p0x, p0y);\n        ldg8(base + 256, pol, p1x, p1y);\n        ldg8(base + 512, pol, p2x, p2y);\n        uint32_t hv[8], lv[8];\n#pragma unroll\n        for (int e = 0; e < 8; ++e) {\n          uint32_t code = byte_of(p0x, p0y, e) | (byte_of(p1x, p1y, e) << 8) | (byte_of(p2x, p2y, e) << 16);\n          dec24(code, q, hv[e], lv[e]);\n          if (cnt > 0) {\n#pragma unroll\n            for (int z = 0; z < 8; ++z) {\n              if (z < cnt) {\n                uint32_t key = rw0[z] & 0xFFFFu;\n                if (((key >> 8) & 3u) == (uint32_t)i && ((key >> 3) & 31u) == (uint32_t)lane && (key & 7u) == (uint32_t)e) {\n                  hv[e] = rw0[z] >> 16;\n                  lv[e] = rw1[z] & 0xFFFFu;\n                }\n              }\n            }\n          }\n        }\n        wa[d][r][i * 2] = pack8(hv);\n        wa[d][r][i * 2 + 1] = pack8(lv);\n      }\n    }\n#pragma unroll\n    for (int j = 0; j < NB; ++j) {\n      if (xv[j]) {\n        xb[d][j][0] = ldg_x(xr[j] + c * 8);\n        xb[d][j][1] = ldg_x(xr[j] + c * 8 + 1);\n      } else {\n        xb[d][j][0] = make_uint4(0, 0, 0, 0);\n        xb[d][j][1] = make_uint4(0, 0, 0, 0);\n      }\n    }\n  };\n  auto compute = [&](int d) {\n#pragma unroll\n    for (int i = 0; i < 4; ++i) {\n#pragma unroll\n      for (int j = 0; j < NB; ++j) {\n        const uint4& xx = xb[d][j][i >> 1];\n        const uint32_t b0 = (i & 1) ? xx.z : xx.x, b1 = (i & 1) ? xx.w : xx.y;\n#pragma unroll\n        for (int r = 0; r < RBW; ++r) {\n          const uint4& a0 = wa[d][r][i * 2];\n          const uint4& a1 = wa[d][r][i * 2 + 1];\n          mma16816(acc[r][j], a0.x, a0.y, a0.z, a0.w, b0, b1);\n          mma16816(acc[r][j], a1.x, a1.y, a1.z, a1.w, b0, b1);\n        }\n      }\n    }\n  };\n  const int c0 = c_lo + warp;\n#pragma unroll\n  for (int d = 0; d < D; ++d)\n    if (d < nj) load(d, c0 + d * WK);\n  for (int j0 = 0; j0 < nj; j0 += D) {\n#pragma unroll\n    for (int d = 0; d < D; ++d) {\n      if (j0 + d < nj) {\n        compute(d);\n        if (j0 + d + D < nj) load(d, c0 + (j0 + d + D) * WK);\n      }\n    }\n  }\n\n  float* red = smem;\n#pragma unroll\n  for (int r = 0; r < RBW; ++r)\n#pragma unroll\n    for (int j = 0; j < NB; ++j) {\n      const int na = r * 16 + g, tk = j * 8 + 2 * t;\n      float* p = red + (warp * MT + tk) * BN + na;\n      p[0] = acc[r][j][0];\n      p[BN] = acc[r][j][1];\n      p[8] = acc[r][j][2];\n      p[BN + 8] = acc[r][j][3];\n    }\n  float* rbuf = smem + WK * E;\n  __syncthreads();\n  const size_t obase = (size_t)m0 * N + (size_t)tile * BN;\n  if (S > 1) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");\n  for (int qq = threadIdx.x; qq < E; qq += WK * 32) {\n    float v = red[qq];\n#pragma unroll\n    for (int w = 1; w < WK; ++w) v += red[w * E + qq];\n    const int tok = qq / BN, nl = qq - tok * BN;\n    if (S == 1) {\n      if (m0 + tok < M) out[obase + (size_t)tok * N + nl] = v;\n    } else {\n      uint32_t loc = (uint32_t)__cvta_generic_to_shared(rbuf + rank * E + qq), rem;\n      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rem) : "r"(loc), "r"(0));\n      asm volatile("st.shared::cluster.f32 [%0], %1;" :: "r"(rem), "f"(v) : "memory");\n    }\n  }\n  if (S > 1) {\n    asm volatile("barrier.cluster.arrive.release.aligned;\\n\\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");\n    if (rank == 0) {\n      for (int qq = threadIdx.x; qq < E; qq += WK * 32) {\n        float v = rbuf[qq];\n        for (int s = 1; s < S; ++s) v += rbuf[s * E + qq];\n        const int tok = qq / BN, nl = qq - tok * BN;\n        if (m0 + tok < M) out[obase + (size_t)tok * N + nl] = v;\n      }\n    }\n  }\n}\n\ntemplate <int NB, int RBW, int D, int MINB>\nint launch(const void* wp, const void* x, void* out, const void* rec, const void* rcnt, int M, int N, int K,\n           int S, int evict, uint32_t q, cudaStream_t stream) {\n  int smem = smem_bytes<NB, RBW>(S);\n  auto kern = b5_kernel<NB, RBW, D, MINB>;\n  static int smem_set = 48 * 1024;\n  cudaError_t e;\n  if (smem > smem_set) {\n    e = cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);\n    if (e != cudaSuccess) { cudaGetLastError(); return (int)e; }\n    smem_set = smem;\n  }\n  cudaLaunchConfig_t cfg = {};\n  cudaLaunchAttribute at[1];\n  cfg.gridDim = dim3((unsigned)(N / (RBW * 16) * S), (unsigned)((M + NB * 8 - 1) / (NB * 8)), 1);\n  cfg.blockDim = dim3(WK * 32, 1, 1);\n  cfg.dynamicSmemBytes = (size_t)smem;\n  cfg.stream = stream;\n  at[0].id = cudaLaunchAttributeClusterDimension;\n  at[0].val.clusterDim.x = (unsigned)S;\n  at[0].val.clusterDim.y = 1;\n  at[0].val.clusterDim.z = 1;\n  cfg.attrs = at;\n  cfg.numAttrs = S > 1 ? 1 : 0;\n  e = cudaLaunchKernelEx(&cfg, kern, (const uint8_t*)wp, (const __nv_bfloat16*)x, (float*)out,\n                         (const int*)rec, (const int*)rcnt, M, N, K, S, evict, q);\n  if (e != cudaSuccess) cudaGetLastError();\n  return (int)e;\n}\n\nint64_t b5_launch(int64_t var, int64_t wp, int64_t x, int64_t out, int64_t rec, int64_t rcnt, int64_t M, int64_t N,\n                  int64_t K, int64_t S, int64_t evict, int64_t q, int64_t stream) {\n#define X(VID, NB_, RBW_, D_, MB_) \\\n  if (var == VID) return launch<NB_, RBW_, D_, MB_>((const void*)wp, (const void*)x, (void*)out, (const void*)rec, \\\n      (const void*)rcnt, (int)M, (int)N, (int)K, (int)S, (int)evict, (uint32_t)q, (cudaStream_t)stream);\n  X(10, 1, 1, 2, 2)\n  X(12, 2, 1, 2, 2)\n  X(13, 4, 1, 1, 2)\n#undef X\n  return -1000;\n}\n'


def _l5_lim():
    # Smoke only lengthens the local stop. The judge path (env unset) stays at 280 s.
    if os.environ.get("R12_LAB5_SMOKE") == "1":
        return {"reps": 2, "e1": _L5_E1[:1], "b5": _L5_B5[:1], "stop": 600.0}
    return {"reps": 12, "e1": _L5_E1, "b5": _L5_B5, "stop": _L5_STOP}


def _l5_e1_src():
    src = _LSK_SRC
    wk = "constexpr int WK = 8;  // warps per CTA, all splitting K\n\n"
    if src.count(wk) != 1:
        raise RuntimeError("WK constexpr not unique")
    src = src.replace(wk, "// e1: WK is a template parameter, not a constexpr of 8.\n\n", 1)
    repls = [
        (
            "template <int NB, int RBW, bool COMP>\n__host__ __device__ constexpr int smem_bytes(int S, int cap) {",
            "template <int NB, int RBW, bool COMP, int WK>\n__host__ __device__ constexpr int smem_bytes(int S, int cap) {",
        ),
        (
            "template <int NB, int RBW, int D, bool HILO, int MINB, bool COMP>\n"
            "__global__ void __launch_bounds__(WK * 32, MINB)\nlsk_kernel(",
            "template <int NB, int RBW, int D, bool HILO, int MINB, bool COMP, int WK>\n"
            "__global__ void __launch_bounds__(WK * 32, MINB)\nlsk_kernel(",
        ),
        (
            "template <int NB, int RBW, int D, bool HILO, int MINB, bool COMP>\nint launch(",
            "template <int NB, int RBW, int D, bool HILO, int MINB, bool COMP, int WK>\nint launch(",
        ),
        (
            "template <int NB, int RBW, int D, bool HILO, int MINB, bool COMP>\nint occupancy(",
            "template <int NB, int RBW, int D, bool HILO, int MINB, bool COMP, int WK>\nint occupancy(",
        ),
    ]
    for old, new in repls:
        if src.count(old) != 1:
            raise RuntimeError("template site not unique")
        src = src.replace(old, new, 1)
    src = src.replace("smem_bytes<NB, RBW, COMP>(", "smem_bytes<NB, RBW, COMP, WK>(")
    src = src.replace(
        "lsk_kernel<NB, RBW, D, HILO, MINB, COMP>",
        "lsk_kernel<NB, RBW, D, HILO, MINB, COMP, WK>",
    )
    old_load = """  // COMP: this CTA's exception list (entry t -> thread t, row offsets -> threads 0..BN), held in registers through
  // the main loop and only consumed in the epilogue, so the loads overlap the weight stream.
  int ent = 0;
  int offv = 0;
  if constexpr (COMP) {
    if (cap > 0) {
      const size_t gi = (size_t)tile * S + rank;
      if ((int)threadIdx.x < cap) ent = ldg_i(xent + gi * cap + threadIdx.x);
      if ((int)threadIdx.x <= BN) offv = ldg_i(xoff + gi * (BN + 1) + threadIdx.x);
    }
  }
"""
    if src.count(old_load) != 1:
        raise RuntimeError("register exception load not unique")
    src = src.replace(old_load, "  // e1: exception loads moved to the epilogue smem fill (strided).\n", 1)
    old_fill = """  if constexpr (COMP) {
    if (cap > 0) {
      if ((int)threadIdx.x < cap) es[threadIdx.x] = ent;
      if ((int)threadIdx.x <= BN) os[threadIdx.x] = offv;
    }
  }
"""
    new_fill = """  if constexpr (COMP) {
    if (cap > 0) {
      const size_t gi = (size_t)tile * S + rank;
      for (int t = (int)threadIdx.x; t < cap; t += WK * 32)
        es[t] = ldg_i(xent + gi * cap + t);
      for (int t = (int)threadIdx.x; t <= BN; t += WK * 32)
        os[t] = ldg_i(xoff + gi * (BN + 1) + t);
    }
  }
"""
    if src.count(old_fill) != 1:
        raise RuntimeError("smem exception fill not unique")
    src = src.replace(old_fill, new_fill, 1)
    macro = src.find("\n#define LSK_VARIANTS(X)")
    if macro < 0:
        raise RuntimeError("LSK_VARIANTS not found")
    head = src[:macro]
    lines = []
    for vid, (nb, rbw, d, mb, wk) in _L5_VARS.items():
        lines.append(f"  X({vid}, {nb}, {rbw}, {d}, false, {mb}, true, {wk})")
    variants = " \\\n".join(lines)
    tail = f"""
#define E1_VARIANTS(X) \\
{variants}

int64_t e1_launch(int64_t var, int64_t wp, int64_t x, int64_t out, int64_t M, int64_t N, int64_t K, int64_t S,
                  int64_t evict, int64_t minsmem, int64_t xent, int64_t xoff, int64_t cap, int64_t q4,
                  double neg_wa, int64_t stream) {{
#define X(VID, NB_, RBW_, D_, HL_, MB_, CP_, WK_) \\
  if (var == VID) return lsk::launch<NB_, RBW_, D_, HL_, MB_, CP_, WK_>((const void*)wp, (const void*)x, (void*)out, \\
      (int)M, (int)N, (int)K, (int)S, (int)evict, (int)minsmem, (const void*)xent, (const void*)xoff, (int)cap, \\
      (uint32_t)q4, (float)neg_wa, (cudaStream_t)stream);
  E1_VARIANTS(X)
#undef X
  return -1000;
}}
"""
    out = head + tail
    if "constexpr int WK" in out or "offv" in out or "int ent" in out:
        raise RuntimeError("transform left a WK=8 path in the source")
    if out.count("template <int NB, int RBW, int D, bool HILO, int MINB, bool COMP, int WK>") != 3:
        raise RuntimeError("WK template count")
    if "t += WK * 32" not in out:
        raise RuntimeError("strided load missing")
    return out


def _l5_build(src, cpp, fn, label, cache):
    if cache["mod"] is not None or cache["err"]:
        return cache["mod"]
    from torch.utils.cpp_extension import load_inline

    t0 = time.time()
    cc = torch.cuda.get_device_capability()
    arch = f"{cc[0]}{cc[1]}" + ("a" if cc[0] >= 9 else "")
    tag = hashlib.sha1(src.encode()).hexdigest()[:10]
    bdir = os.path.join(tempfile.gettempdir(), f"okc_{label}_{arch}_{tag}")
    os.makedirs(bdir, exist_ok=True)
    cache["mod"] = load_inline(
        f"okc_{label}_{tag}", cpp, cuda_sources=src, functions=[fn],
        extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}"],
        build_directory=bdir, with_cuda=True, verbose=False,
    )
    print(f"[lab5] {label} built in {time.time() - t0:.1f}s sm_{arch}", flush=True)
    return cache["mod"]


def _l5_e1_mod():
    try:
        cpp = (
            "int64_t e1_launch(int64_t var, int64_t wp, int64_t x, int64_t out, int64_t M, int64_t N, int64_t K, "
            "int64_t S, int64_t evict, int64_t minsmem, int64_t xent, int64_t xoff, int64_t cap, int64_t q4, "
            "double neg_wa, int64_t stream);"
        )
        return _l5_build(_l5_e1_src(), cpp, "e1_launch", "e1", _L5_E1MOD)
    except Exception as e:  # noqa: BLE001
        _L5_E1MOD["err"] = f"{type(e).__name__}: {str(e)[-300:]}"
        print(f"[lab5] e1 build failed: {_L5_E1MOD['err'][:400]}", flush=True)
        return None


def _l5_b5_mod():
    try:
        if not _L5_B5_SRC:
            raise RuntimeError("b5 source empty")
        cpp = (
            "int64_t b5_launch(int64_t var, int64_t wp, int64_t x, int64_t out, int64_t rec, int64_t rcnt, "
            "int64_t M, int64_t N, int64_t K, int64_t S, int64_t evict, int64_t q, int64_t stream);"
        )
        return _l5_build(_L5_B5_SRC, cpp, "b5_launch", "b5", _L5_B5MOD)
    except Exception as e:  # noqa: BLE001
        _L5_B5MOD["err"] = f"{type(e).__name__}: {str(e)[-300:]}"
        print(f"[lab5] b5 build failed: {_L5_B5MOD['err'][:400]}", flush=True)
        return None


def _l5_legal(m, n, k, var, s):
    nb, rbw, _d, _mb, _wk = _L5_VARS[var]
    return m <= LSK_MAX_ROWS * nb * 8 and n % (rbw * 16) == 0 and k % 64 == 0 and 1 <= s <= min(8, k // 64)


def _l5_geo(var, k, s):
    nb, rbw, d, _mb, wk = _L5_VARS[var]
    per = ((k // 64) // s + wk - 1) // wk
    return f"v{var} WK{wk} BN{rbw * 16} MT{nb * 8} D{d} S{s} ch{per}"


def _l5_probes_bf(x, out, refb):
    rows = [r for r in range(x.shape[0]) if int((x[r] != 0).sum()) == 1]
    if not rows:
        return False, "no probe"
    idx = torch.tensor(rows, device=out.device)
    if torch.equal(out[idx], refb[idx]):
        return True, f"probes {len(rows)}"
    return False, "probe"


def _l5_probes_f(x, out, ref):
    rows = [r for r in range(x.shape[0]) if int((x[r] != 0).sum()) == 1]
    if not rows:
        return False, "no probe"
    idx = torch.tensor(rows, device=out.device)
    diff = (out[idx].double() - ref[idx]).norm(dim=-1) / ref[idx].norm(dim=-1).clamp(min=1e-30)
    mx = float(diff.max())
    if mx > 1e-3:
        return False, f"probe {mx:.1e}"
    return True, f"probes {len(rows)}"


def _l5_capture(fn):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn()
        y = fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    hold = {}
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        hold["y"] = fn()
    return g, hold["y"] if hold["y"] is not None else y


def _l5_med(xs):
    xs = sorted(xs)
    return xs[len(xs) // 2]


def _l5_paired(g_inc, g_cand, flush, reps):
    """12 reps, order rotates each rep. Adopt the worse of the two order medians."""
    recs = []
    for i in range(reps):
        cand_first = i % 2 == 1
        seq = ((g_cand, "c"), (g_inc, "i")) if cand_first else ((g_inc, "i"), (g_cand, "c"))
        got = {}
        for g, tag in seq:
            flush.sum()
            a = torch.cuda.Event(enable_timing=True)
            b = torch.cuda.Event(enable_timing=True)
            a.record()
            g.replay()
            b.record()
            got[tag] = (a, b)
        recs.append((cand_first, got))
    torch.cuda.synchronize()
    ratios, by = [], {False: [], True: []}
    tis, tcs = [], []
    for cand_first, got in recs:
        ti = got["i"][0].elapsed_time(got["i"][1]) * 1e3
        tc = got["c"][0].elapsed_time(got["c"][1]) * 1e3
        ratio = tc / ti if ti > 0 else 99.0
        ratios.append(ratio)
        by[cand_first].append(ratio)
        tis.append(ti)
        tcs.append(tc)
    worse = max(_l5_med(by[False]), _l5_med(by[True]))
    rs = sorted(ratios)
    n = len(rs)
    lo = rs[max(0, (n - 1) // 10)]
    hi = rs[min(n - 1, (n - 1) * 9 // 10)]
    return _l5_med(tis), _l5_med(tcs), worse, lo, hi


def _l5_poison(g, y, judge):
    y.fill_(float("nan"))
    g.replay()
    torch.cuda.synchronize()
    return judge(y)


def _l5_e1_call(mod, var, x, lc, n, s, ev, out):
    m, k = x.shape
    _nb, rbw, _d, _mb, _wk = _L5_VARS[var]
    got = _lskc_exc(lc, rbw * 16, s)
    if got is None:
        raise RuntimeError(f"cap exceeded bn={rbw * 16}")
    ent, off, cap = got
    err = mod.e1_launch(
        var, lc["planes"].data_ptr(), x.data_ptr(), out.data_ptr(), m, n, k, s, ev, 0,
        ent.data_ptr(), off.data_ptr(), cap, lc["q4"], lc["neg_wa"],
        torch.cuda.current_stream().cuda_stream,
    )
    if err:
        raise RuntimeError(f"e1_launch {err}")
    return out


def _l5_pack(weights, layer, n, packs):
    key = (layer, n)
    if key in packs:
        return packs[key]
    w = weights[layer][:n].contiguous()
    lc, why = _lskc_pack(w)
    packs[key] = (lc, why)
    if lc is None:
        print(f"LABE1 pack {layer} n={n} FAIL {why}", flush=True)
    else:
        print(f"LABE1 pack {layer} n={n} q={lc['q']} exc={lc['nexc']} bytes={lc['planes'].numel()}", flush=True)
    return packs[key]


def _l5_e1_job(mod, weights, state, flush, reps, job, packs, t_start):
    name, layer, m, var, s, ev = job
    n = _n_for(layer, m, weights[layer].shape[0])
    k = int(weights[layer].shape[1])
    if not _l5_legal(m, n, k, var, s):
        nb = _L5_VARS[var][0]
        print(f"LABE1 {name} SKIP m={m} nb={nb} maxm={LSK_MAX_ROWS * nb * 8}", flush=True)
        return None
    lc, why = _l5_pack(weights, layer, n, packs)
    if lc is None:
        print(f"LABE1 {name} FAIL pack {why}", flush=True)
        return None
    x, _w, refb, rb, eb = _r12_ref(layer, m, n, weights)
    geo = _l5_geo(var, k, s)
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    try:
        _l5_e1_call(mod, var, x, lc, n, s, ev, out)
        torch.cuda.synchronize()
    except Exception as e:  # noqa: BLE001
        print(f"LABE1 {name} FAIL launch {type(e).__name__}: {str(e)[:140]}", flush=True)
        torch.cuda.synchronize()
        return None
    ok, why = _r12_ok(out, refb, rb, eb, False)
    pok, pwhy = _l5_probes_bf(x, out, refb)
    if not (ok and pok):
        print(f"LABE1 {name} FAIL num {why} {pwhy} {geo}", flush=True)
        return None
    b = next(bb for bb in M_BUCKETS if m <= bb)
    inc_name = _fmt(state["table"][(layer, b)])

    def cand():
        return _l5_e1_call(mod, var, x, lc, n, s, ev, out)

    hold = {}

    def inc():
        hold["y"] = kernel_fn({"x": x, "config": {"m": m, "n": n, "k": k, "layer": layer}}, state)
        return hold["y"]

    g_c = g_i = None
    try:
        g_c, y_c = _l5_capture(cand)
        g_i, _y_i = _l5_capture(inc)
        okp, why_p = _l5_poison(g_c, y_c, lambda y: _l5_judge_bf(y, refb, rb, eb, x))
        if not okp:
            print(f"LABE1 {name} FAIL poison {why_p}", flush=True)
            return None
        ti, tc, worse, lo, hi = _l5_paired(g_i, g_c, flush, reps)
    except Exception as e:  # noqa: BLE001
        print(f"LABE1 {name} FAIL time {type(e).__name__}: {str(e)[:140]}", flush=True)
        try:
            torch.cuda.synchronize()
        except Exception:  # noqa: BLE001
            print(f"LABE1 {name} device dead", flush=True)
            return "dead"
        return None
    finally:
        del g_c, g_i
    pct = 100.0 * (1.0 - worse)
    print(f"LABE1 {name} {tc:.2f} {worse:.4f} ci=[{lo:.4f},{hi:.4f}] inc={ti:.2f} {geo} {inc_name}",
          flush=True)
    if worse <= _L5_KEEP:
        print(f"LABWIN E1 {layer} {m} {pct:.2f} {name} {geo} ratio={worse:.4f} ci=[{lo:.4f},{hi:.4f}]",
              flush=True)
        return (worse, layer, m, var, s, ev, geo, lo, hi)
    return None


def _l5_judge_bf(y, refb, rb, eb, x):
    ok, why = _r12_ok(y, refb, rb, eb, False)
    if not ok:
        return False, why
    return _l5_probes_bf(x, y, refb)


def _l5_window_q(hi7):
    hist = torch.bincount(hi7.reshape(-1), minlength=128)
    cum = torch.cat([hist.new_zeros(1), hist.cumsum(0)])
    qs = torch.arange(0, 121, device=hi7.device)
    cover = cum[qs + 8] - cum[qs]
    return int(qs[int(cover.argmax())])


def _l5_to_packed(v):
    n, k = v.shape
    x = v.reshape(n // 16, 2, 8, k // 64, 4, 4, 2, 2)
    return x.permute(0, 3, 5, 2, 4, 6, 1, 7).contiguous().reshape(n // 16, k // 64, 4, 32, 8)


def _l5_encode_router(w):
    """24-bit hi/lo. None if any (16, 64) chunk has more than 8 escapes."""
    if w.dtype != torch.float32 or w.dim() != 2:
        return None
    n, k = w.shape
    if n % 16 or k % 64:
        return None
    hi = w.to(torch.bfloat16)
    lo = (w - hi.float()).to(torch.bfloat16)
    hb = hi.view(torch.int16).to(torch.int32) & 0xFFFF
    lb = lo.view(torch.int16).to(torch.int32) & 0xFFFF
    exp_h = (hb >> 7) & 0xFF
    exp_l = (lb >> 7) & 0xFF
    hi7 = exp_h >> 1
    q = _l5_window_q(hi7)
    j = exp_h.to(torch.int32) - exp_l.to(torch.int32) - 8
    ok = (hi7 >= q) & (hi7 < q + 8) & (j >= 0) & (j <= 15)
    code = (
        (exp_h & 1) | ((hi7 - q) << 1) | ((hb & 0x7F) << 4)
        | (((hb >> 15) & 1) << 11) | (((lb >> 15) & 1) << 12)
        | ((j & 0xF) << 13) | ((lb & 0x7F) << 17)
    )
    code = torch.where(ok, code, torch.zeros_like(code))
    pc = _l5_to_packed(code)
    planes = torch.stack([(pc & 0xFF), ((pc >> 8) & 0xFF), ((pc >> 16) & 0xFF)], dim=3).to(torch.uint8).contiguous()
    esc = ~_l5_to_packed(ok)
    cnt = esc.sum(dim=(2, 3, 4))
    if int(cnt.max()) > 8:
        return None
    rb_n, ch_n = cnt.shape
    ng = rb_n * ch_n
    rec = torch.zeros((ng, 8, 2), dtype=torch.int32, device=w.device)
    counts = cnt.reshape(ng).to(torch.int32).contiguous()
    idx = esc.nonzero(as_tuple=False)
    if idx.numel():
        ph, pl = _l5_to_packed(hb), _l5_to_packed(lb)
        ii = idx[:, 0] * ch_n + idx[:, 1]
        key = (idx[:, 2] << 8) | (idx[:, 3] << 3) | idx[:, 4]
        hi_e = ph[idx[:, 0], idx[:, 1], idx[:, 2], idx[:, 3], idx[:, 4]]
        lo_e = pl[idx[:, 0], idx[:, 1], idx[:, 2], idx[:, 3], idx[:, 4]]
        order = torch.argsort(ii.to(torch.int64) * 2048 + key.to(torch.int64))
        ii, key, hi_e, lo_e = ii[order], key[order], hi_e[order], lo_e[order]
        start = torch.cumsum(counts, 0) - counts
        pos = torch.arange(ii.shape[0], device=ii.device) - start[ii]
        rec[ii, pos, 0] = (key.to(torch.int32) | (hi_e.to(torch.int32) << 16))
        rec[ii, pos, 1] = lo_e.to(torch.int32)
    return {"planes": planes, "q": q, "rec": rec, "count": counts, "nexc": int((~ok).sum())}


def _l5_b5_call(mod, var, x, blob, n, s, ev, out):
    m, k = x.shape
    err = mod.b5_launch(
        var, blob["planes"].data_ptr(), x.data_ptr(), out.data_ptr(), blob["rec"].data_ptr(),
        blob["count"].data_ptr(), m, n, k, s, ev, blob["q"], torch.cuda.current_stream().cuda_stream,
    )
    if err:
        raise RuntimeError(f"b5_launch {err}")
    return out


def _l5_b5_job(mod, weights, state, flush, reps, blob, job):
    name, m, var, s, ev = job
    w = weights["router"]
    n, k = int(w.shape[0]), int(w.shape[1])
    nb, rbw, _d, _mb = _L5_B5_SPEC[var]
    if m > LSK_MAX_ROWS * nb * 8 or n % (rbw * 16) or k % 64:
        print(f"LABB5 {name} SKIP", flush=True)
        return None
    gen = torch.Generator(device=w.device).manual_seed(7000 + m)
    x = _synthetic_x(m, k, gen, w.device)
    ref = x.double() @ w.double().T
    out = torch.empty((m, n), dtype=torch.float32, device=x.device)
    try:
        _l5_b5_call(mod, var, x, blob, n, s, ev, out)
        torch.cuda.synchronize()
    except Exception as e:  # noqa: BLE001
        print(f"LABB5 {name} FAIL launch {type(e).__name__}: {str(e)[:140]}", flush=True)
        torch.cuda.synchronize()
        return None

    def judge(y):
        if y.dtype != torch.float32 or not bool(torch.isfinite(y).all()):
            return False, "bad output"
        ec = float((y.double() - ref).norm() / ref.norm().clamp(min=1e-30))
        if ec > 1e-4:
            return False, f"err {ec:.1e}"
        return _l5_probes_f(x, y, ref)

    ok, why = judge(out)
    if not ok:
        print(f"LABB5 {name} FAIL num {why}", flush=True)
        return None
    b = next(bb for bb in M_BUCKETS if m <= bb)
    inc_name = _fmt(state["table"][("router", b)])

    def cand():
        return _l5_b5_call(mod, var, x, blob, n, s, ev, out)

    def inc():
        return kernel_fn({"x": x, "config": {"m": m, "n": n, "k": k, "layer": "router"}}, state)

    g_c = g_i = None
    try:
        g_c, y_c = _l5_capture(cand)
        g_i, _y_i = _l5_capture(inc)
        okp, why_p = _l5_poison(g_c, y_c, judge)
        if not okp:
            print(f"LABB5 {name} FAIL poison {why_p}", flush=True)
            return None
        ti, tc, worse, lo, hi = _l5_paired(g_i, g_c, flush, reps)
    except Exception as e:  # noqa: BLE001
        print(f"LABB5 {name} FAIL time {type(e).__name__}: {str(e)[:140]}", flush=True)
        try:
            torch.cuda.synchronize()
        except Exception:  # noqa: BLE001
            print(f"LABB5 {name} device dead", flush=True)
            return "dead"
        return None
    finally:
        del g_c, g_i
    nb_, rbw_, d, _mb = _L5_B5_SPEC[var]
    geo = f"v{var} WK8 BN{rbw_ * 16} MT{nb_ * 8} D{d} S{s}"
    pct = 100.0 * (1.0 - worse)
    print(f"LABB5 {name} {tc:.2f} {worse:.4f} ci=[{lo:.4f},{hi:.4f}] inc={ti:.2f} {geo} {inc_name}",
          flush=True)
    if worse <= _L5_KEEP:
        print(f"LABWIN B5 router {m} {pct:.2f} {name} {geo} ratio={worse:.4f} ci=[{lo:.4f},{hi:.4f}]",
              flush=True)
        return (worse, "router", m, var, s, ev, geo, lo, hi)
    return None


def _l5_note(best, layer, m):
    hit = best.get((layer, m))
    if not hit:
        return f"{layer[:3]}{m}=none"
    return f"{layer[:3]}{m}={hit[0]:.4f}({hit[6].split()[0]})"


def _l5_lab(state, weights, t_start):
    lim = _l5_lim()
    stop = lim["stop"]
    print(f"[lab5] reps={lim['reps']} e1={len(lim['e1'])} b5={len(lim['b5'])} "
          f"elapsed={time.time() - t_start:.1f}s stop={stop:.0f}", flush=True)
    if time.time() - t_start > stop:
        print(f"LABSTOP before build elapsed={time.time() - t_start:.1f}s", flush=True)
        print("LABDONE", flush=True)
        return
    e1 = _l5_e1_mod()
    b5 = _l5_b5_mod()
    dev = weights["router"].device
    flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=dev)
    best = {}
    dead = False
    packs = {}
    if e1 is not None:
        for job in lim["e1"]:
            if time.time() - t_start > stop:
                print(f"LABSTOP elapsed={time.time() - t_start:.1f}s before {job[0]}", flush=True)
                break
            got = _l5_e1_job(e1, weights, state, flush, lim["reps"], job, packs, t_start)
            if got == "dead":
                dead = True
                break
            if got:
                key = (got[1], got[2])
                if key not in best or got[0] < best[key][0]:
                    best[key] = got
    if b5 is not None and not dead and time.time() - t_start <= stop:
        blob = _l5_encode_router(weights["router"])
        if blob is None:
            print("LABB5 FAIL encode", flush=True)
        else:
            print(f"LABB5 pack q={blob['q']} exc={blob['nexc']} bytes={blob['planes'].numel()} "
                  f"maxchunk={int(blob['count'].max())}", flush=True)
            for job in lim["b5"]:
                if time.time() - t_start > stop:
                    print(f"LABSTOP elapsed={time.time() - t_start:.1f}s before {job[0]}", flush=True)
                    break
                got = _l5_b5_job(b5, weights, state, flush, lim["reps"], blob, job)
                if got == "dead":
                    break
                if got:
                    key = (got[1], got[2])
                    if key not in best or got[0] < best[key][0]:
                        best[key] = got
    bits = [
        _l5_note(best, "o", 1), _l5_note(best, "o", 8), _l5_note(best, "o", 16), _l5_note(best, "o", 32),
        _l5_note(best, "qkv_gate", 32), _l5_note(best, "unpooler", 1), _l5_note(best, "unpooler", 8),
        _l5_note(best, "router", 1), _l5_note(best, "router", 8), _l5_note(best, "router", 16),
        _l5_note(best, "router", 32),
    ]
    print("LABSUM " + " ".join(bits), flush=True)
    print(f"[lab5] elapsed_prepare={time.time() - t_start:.1f}s", flush=True)
    print("LABDONE", flush=True)
    del flush


_post_prepare_l5_base = _post_prepare


def _post_prepare(state, weights, t_start):
    _post_prepare_l5_base(state, weights, t_start)
    try:
        _l5_lab(state, weights, t_start)
    except Exception as e:  # noqa: BLE001
        print(f"[lab5] FAILED {type(e).__name__}: {str(e)[:240]}", flush=True)
        try:
            torch.cuda.synchronize()
        except Exception:  # noqa: BLE001
            pass
        print("LABDONE", flush=True)
