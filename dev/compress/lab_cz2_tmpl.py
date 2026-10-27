"""Lossless BF16 weight compression, Marlin-style CUDA kernel (czk.cu, built on the GPU with NVRTC): H200 lab
module. MEASUREMENT ONLY (never in a submission). Generated: lab_cz2.py = this file with czk.cu inlined
(gen_lab_cz2.py); edit the template, not the output.

Format (12 bits/weight, see czk.cu): fragment-ordered planes s [T][J][32][16 B] (exact bf16 low byte) and
c [T][J][32][8 B] (nibble = sign << 3 | (exp >> 1) - Q), exponent window [2Q, 2Q + 16) per matrix; weights outside
decode to Wa = 2^(2Q - 127) and are patched exactly (acc += x * -Wa, acc += x * W) from a CSR exception list per
(row group, K split) in the epilogue. MODE 0 = the same kernel on plain bf16 in fragment order (the control that
separates "kernel structure" from "compression"); MODE 2 = compressed bytes with a 2-prmt pseudo decode (floor).

Experiments:
  c2_exact  build + bit-exact decode (4 layers + adversarial bit patterns) + GEMM error / probe exactness
  c2_main   per (layer, m <= 32): incumbent (frozen TUNED Triton) vs MODE 0 / 1 / 2 / 1-without-patch, sweep
  c2_dthru  decode throughput without MMA (raw bytes / exact decode / 2-prmt) over a 50 MB plane, cold + warm
"""
import ctypes
import math
import statistics
import time

import torch
import triton
import triton.language as tl

import labutil as LU

CUDA_SRC = r"""@@CZK_CU@@"""

LAYERS = {"qkv_gate": (2304, 8192), "o": (8192, 1024), "pooler": (4096, 8192), "unpooler": (8192, 4096)}
SLICE_ROWS = 1024
SEED = 777  # synthetic weights: the generator's math (randn / sqrt(k) -> bf16), a different seed
MS = (1, 8, 16, 32)
WS_FLOATS = 8 << 20
OPT = dict(max_stages=8, cap=dict(c2_exact=40, c2_main=150, c2_dthru=20, c2_near=30), main_rounds=3, main_reps=16,
           max_cands=20, max_plain=6, max_ca=14, max_rpw=8, shapes=None, best={})
_K = {}  # compiled module / functions

# incumbent frozen table (dev/cand_v2_fixed.py TUNED, H200 check 7832c6defd054f50):
# cfg = (BLOCK_N, BLOCK_M, BLOCK_K, split, num_warps, num_stages, evict_first, atomic)
INC = {
    ("o", 1): (64, 16, 256, 1, 4, 4, 1, 0), ("o", 8): (64, 16, 256, 1, 4, 4, 1, 0),
    ("o", 16): (64, 16, 256, 1, 4, 4, 0, 0), ("o", 32): (64, 32, 128, 1, 4, 4, 0, 0),
    ("pooler", 1): (64, 16, 256, 2, 4, 4, 1, 0), ("pooler", 8): (64, 16, 256, 2, 4, 4, 0, 0),
    ("pooler", 16): (64, 16, 128, 4, 4, 3, 0, 0), ("pooler", 32): (64, 32, 256, 2, 4, 4, 1, 0),
    ("qkv_gate", 1): (64, 16, 256, 2, 4, 4, 0, 0), ("qkv_gate", 8): (64, 16, 256, 2, 4, 4, 0, 0),
    ("qkv_gate", 16): (64, 16, 256, 2, 4, 4, 0, 0), ("qkv_gate", 32): (64, 32, 256, 2, 4, 4, 1, 0),
    ("unpooler", 1): (64, 16, 256, 4, 4, 4, 0, 0), ("unpooler", 8): (64, 16, 256, 8, 4, 4, 0, 0),
    ("unpooler", 16): (64, 16, 256, 1, 4, 4, 0, 0), ("unpooler", 32): (64, 32, 256, 1, 4, 4, 0, 0),
}
GEMM_INST = ({(md, mt, u) for md in range(5) for mt, u in ((1, 4), (2, 4), (4, 4), (1, 8), (2, 8))} |
             {(5, mt, d) for mt in (1, 2, 4) for d in (8, 16)} | {(md, mt, 8) for md in (6, 7, 8) for mt in (1, 2, 4)})
CA_SMEM = {"max": 96 * 1024}  # opt-in dynamic smem for the cp.async-ring kernels (modes 5-8): device opt-in - 2 KB


# --------------------------------------------------------------------------------------------- build / launch
def _build():
    if "err" in _K:
        raise RuntimeError(_K["err"])
    if "fn" in _K:
        return _K
    from cuda.bindings import driver as cu
    from cuda.bindings import nvrtc

    t0 = time.time()
    torch.cuda.init()
    torch.zeros(1, device="cuda")  # primary context current
    major, minor = torch.cuda.get_device_capability()
    err, prog = nvrtc.nvrtcCreateProgram(CUDA_SRC.encode(), b"czk.cu", 0, [], [])
    opts = [f"--gpu-architecture=sm_{major}{minor}".encode(), b"--std=c++17", b"-default-device"]
    (err,) = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
    if int(err) != 0:
        _, n = nvrtc.nvrtcGetProgramLogSize(prog)
        log = b" " * n
        nvrtc.nvrtcGetProgramLog(prog, log)
        _K["err"] = "nvrtc: " + log.decode(errors="replace")[-400:]
        raise RuntimeError(_K["err"])
    _, n = nvrtc.nvrtcGetCUBINSize(prog)
    cubin = b" " * n
    nvrtc.nvrtcGetCUBIN(prog, cubin)
    t1 = time.time()
    err, mod = cu.cuModuleLoadData(cubin)
    if int(err) != 0:
        _K["err"] = f"cuModuleLoadData {err}"
        raise RuntimeError(_K["err"])
    fns, info = {}, {}
    CA_SMEM["max"] = int(torch.cuda.get_device_properties(0).shared_memory_per_block_optin) - 2048
    names = [f"czk_m{a}_t{b}_u{c}" for a, b, c in sorted(GEMM_INST)] + ["czd_raw", "czd_dec", "czd_triv",
                                                                       "czk_decode"]
    for nm in names:
        err, f = cu.cuModuleGetFunction(mod, nm.encode())
        if int(err) != 0:
            _K["err"] = f"cuModuleGetFunction {nm} {err}"
            raise RuntimeError(_K["err"])
        fns[nm] = f
        _, regs = cu.cuFuncGetAttribute(cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_NUM_REGS, f)
        _, lmem = cu.cuFuncGetAttribute(cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, f)
        info[nm] = (regs, lmem)
        if nm[:6] in ("czk_m5", "czk_m6", "czk_m7", "czk_m8"):
            (err,) = cu.cuFuncSetAttribute(
                f, cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, CA_SMEM["max"])
            if int(err) != 0:
                _K["err"] = f"cuFuncSetAttribute {nm} {err}"
                raise RuntimeError(_K["err"])
    _K.update(fn=fns, mod=mod, cu=cu, info=info, build_s=t1 - t0, load_s=time.time() - t1, cubin_kb=n // 1024)
    return _K


def _launch(name, grid, block, smem, args):
    """args: list of (kind, value) with kind in 'p' (pointer / tensor), 'i' (int32), 'u' (uint32), 'f' (float32),
    'l' (int64)."""
    K = _K
    cu = K["cu"]
    vals = []
    for kind, v in args:
        if kind == "p":
            vals.append(ctypes.c_uint64(v.data_ptr() if isinstance(v, torch.Tensor) else int(v)))
        elif kind == "i":
            vals.append(ctypes.c_int32(int(v)))
        elif kind == "u":
            vals.append(ctypes.c_uint32(int(v) & 0xFFFFFFFF))
        elif kind == "l":
            vals.append(ctypes.c_int64(int(v)))
        else:
            vals.append(ctypes.c_float(float(v)))
    arr = (ctypes.c_void_p * len(vals))(*[ctypes.addressof(v) for v in vals])
    stream = cu.CUstream(torch.cuda.current_stream().cuda_stream)
    (err,) = cu.cuLaunchKernel(K["fn"][name], grid[0], grid[1], 1, block, 1, 1, smem, stream, ctypes.addressof(arr),
                               0)
    if int(err) != 0:
        raise RuntimeError(f"launch {name} {err}")


# ------------------------------------------------------------------------------------------------------ codec
def synth_weights(layer, seed=SEED, device="cuda"):
    n, k = LAYERS[layer]
    gen = torch.Generator(device=device).manual_seed(seed + list(LAYERS).index(layer))
    return (torch.randn((n, k), generator=gen, device=device) / math.sqrt(k)).to(torch.bfloat16)


def frag_perm(t):
    """[N, K] -> [N/16, K/32, 32 lanes, 16] fragment order (see czk.cu)."""
    n, k = t.shape
    return t.reshape(n // 16, 2, 8, k // 32, 4, 2, 4).permute(0, 3, 2, 4, 5, 1, 6).contiguous()


def encode_plain(w):
    return frag_perm(w.view(torch.int16)).view(torch.uint8).reshape(-1)


def encode(w, q=None):
    """bf16 [N, K] -> planes + exception list (global row, col, fp32 value)."""
    n, k = w.shape
    b = w.view(torch.int16).to(torch.int32) & 0xFFFF
    hi7 = (b >> 8) & 0x7F
    if q is None:
        h = torch.bincount(hi7.flatten(), minlength=128).to(torch.int64)
        cs = torch.cat([torch.zeros(1, dtype=torch.int64, device=h.device), h.cumsum(0)])
        win = cs[8:128] - cs[:120]  # win[Q] = count of hi7 in [Q, Q + 8), Q in 0..119
        q = int(win.argmax())
    inw = (hi7 >= q) & (hi7 < q + 8)
    code = torch.where(inw, (hi7 - q) | (((b >> 15) & 1) << 3), torch.zeros_like(b)).to(torch.uint8)
    s = torch.where(inw, b & 0xFF, torch.zeros_like(b)).to(torch.uint8)
    del b, hi7
    fs = frag_perm(s).reshape(-1)
    fc = frag_perm(code).reshape(n // 16, k // 32, 32, 4, 4)
    cpl = (fc[:, :, :, 0::2, :] | (fc[:, :, :, 1::2, :] << 4)).contiguous().reshape(-1)
    del s, code, fc
    rows, cols = (~inw).nonzero(as_tuple=True)
    vbits = w.view(torch.int16)[rows, cols].contiguous()
    vals = w[rows, cols].float().contiguous()
    wa = 2.0 ** (2 * q - 127)
    return dict(s=fs, c=cpl, q=q, q4=q * 0x01010101, neg_wa=-wa, wa=wa, n=n, k=k, rows=rows.to(torch.int64),
                cols=cols.to(torch.int64), vals=vals, vbits=vbits, nexc=int(rows.numel()),
                finite=bool(torch.isfinite(vals).all()) if rows.numel() else True)


def segments(enc, n_rows, rt, split):
    """CSR exception list per (row group of 16 * rt rows, K split): offsets [nseg + 1], rc = row_local << 16 | col,
    v = fp32 weight."""
    k = enc["k"]
    J = k // 32
    dev = enc["s"].device
    keep = enc["rows"] < n_rows
    rows, cols, vals = enc["rows"][keep], enc["cols"][keep], enc["vals"][keep]
    rg = rows // (16 * rt)
    bounds = torch.tensor([(p + 1) * J // split for p in range(split)], device=dev, dtype=torch.int64)
    sp = torch.searchsorted(bounds, cols // 32, right=True)
    seg = rg * split + sp
    nseg = (n_rows // (16 * rt)) * split
    order = torch.argsort(seg, stable=True)
    counts = torch.bincount(seg, minlength=nseg)
    off = torch.zeros(nseg + 1, dtype=torch.int32, device=dev)
    off[1:] = counts.cumsum(0).to(torch.int32)
    rc = (((rows - rg * 16 * rt) << 16) | cols)[order].to(torch.int64)
    rc = torch.where(rc >= 2 ** 31, rc - 2 ** 32, rc).to(torch.int32)
    v = vals[order].contiguous()
    if v.numel() == 0:
        rc = torch.zeros(1, dtype=torch.int32, device=dev)
        v = torch.zeros(1, dtype=torch.float32, device=dev)
    return dict(off=off, rc=rc, v=v, max=int(counts.max()) if seg.numel() else 0, nseg=nseg)


def decode_matrix(enc):
    n, k = enc["n"], enc["k"]
    o = torch.empty((n, k), dtype=torch.int16, device=enc["s"].device)
    nthr = (n // 16) * (k // 32) * 32
    _launch("czk_decode", ((nthr + 255) // 256, 1), 256, 0,
            [("p", enc["s"]), ("p", enc["c"]), ("p", o), ("i", n), ("i", k), ("u", enc["q4"])])
    o = o.view(torch.bfloat16)
    if enc["nexc"]:
        o.view(torch.int16)[enc["rows"], enc["cols"]] = enc["vbits"]
    return o


class Ctx:
    def __init__(self, dev):
        self.ws = torch.empty(WS_FLOATS, dtype=torch.float32, device=dev)
        self.cnt = torch.zeros(4096, dtype=torch.int32, device=dev)
        self.empty_seg = None


def mt_for(m):
    return 1 if m <= 8 else 2 if m <= 16 else 4


def run_cz(x, wa, wc, n, cfg, mode, seg, enc, ctx, out=None):
    """cfg = (RT, KW, S, U). mode 0: wa = plain frag-order bytes; 1/2: wa = s plane, wc = c plane."""
    rt, kw, split, u = cfg
    m, k = x.shape
    mt = mt_for(m)
    if out is None:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    rpw = 2 if mode >= 7 else 1
    smem = kw * rt * rpw * 16 * (mt * 8 + 1) * 4
    if mode >= 5:  # per-warp cp.async ring (aliased by the reduction buffer afterwards)
        smem = max(smem, rt * kw * u * rpw * (1024 if mode in (6, 8) else 768))
        assert smem <= CA_SMEM["max"]
    if mode not in (0, 4, 6, 8):
        assert seg["off"].numel() >= (n // (16 * rt * rpw)) * split + 1, "segment table too small for cfg"
    q4 = enc["q4"] if enc else 0
    neg_wa = enc["neg_wa"] if enc else 0.0
    _launch(f"czk_m{mode}_t{mt}_u{u}", (n // (16 * rt * rpw), split), 32 * rt * kw, smem,
            [("p", wa), ("p", wc), ("p", x), ("p", out), ("p", ctx.ws), ("p", ctx.cnt), ("p", seg["off"]),
             ("p", seg["rc"]), ("p", seg["v"]), ("i", m), ("i", n), ("i", k), ("i", split), ("i", rt), ("i", kw),
             ("u", q4), ("f", neg_wa)])
    return out


def cfg_ok(n, k, m, cfg):
    rt, kw, split, u = cfg
    if (n // 16) % rt or rt * kw > 8 or (rt, kw) == (0, 0):
        return False
    J = k // 32
    if J // (split * kw) < 1:
        return False
    if split > 1 and (n // (16 * rt)) * split * rt * 16 * mt_for(m) * 8 > WS_FLOATS:
        return False
    if split > 1 and n // (16 * rt) > 4096:
        return False
    return all((md, mt_for(m), u) in GEMM_INST for md in range(5))


def cands_ca(n, k, m, sms=132):
    """cp.async-ring configs (mode 5): same (RT, KW, S) space, ring depth D in {8, 16}."""
    J = k // 32
    out = []
    for rt, kw in ((1, 8), (2, 4), (4, 2), (8, 1), (1, 4), (2, 2), (4, 1)):
        if (n // 16) % rt:
            continue
        for split in (1, 2, 3, 4, 6, 8, 12, 16):
            warps = (n // 16) * split * kw
            spw = J / (split * kw)
            if spw < 2 or warps < 6 * sms or warps > 32 * sms:
                continue
            for d in ((8, 16) if spw >= 12 else (8,)):
                c = (rt, kw, split, d)
                if split > 1 and (n // (16 * rt)) * split * rt * 16 * mt_for(m) * 8 > WS_FLOATS:
                    continue
                if rt * kw * d * 1024 > CA_SMEM["max"]:
                    continue
                out.append((abs(math.log(warps / (16 * sms))) + (0.05 if d == 16 else 0) + 0.02 * split, c))
    out.sort()
    return [c for _, c in out]


def cands(n, k, m, sms=132):
    """Small config sweep: (RT, KW) with 4 or 8 warps per CTA; S so that the warp count lands near 8/16/24 per SM."""
    J = k // 32
    out = []
    for rt, kw in ((1, 8), (2, 4), (4, 2), (8, 1), (1, 4), (2, 2), (4, 1)):
        if (n // 16) % rt:
            continue
        for split in (1, 2, 3, 4, 6, 8, 12, 16):
            warps = (n // 16) * split * kw
            spw = J / (split * kw)
            if spw < 2 or warps < 6 * sms or warps > 32 * sms:
                continue
            for u in ((4, 8) if spw >= 12 else (4,)):
                c = (rt, kw, split, u)
                if cfg_ok(n, k, m, c):
                    out.append((abs(math.log(warps / (16 * sms))) + (0.05 if u == 8 else 0) + 0.02 * split, c))
    out.sort()
    return [c for _, c in out]


# ------------------------------------------------------------------------------------------- incumbent (copy)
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


def run_inc(x, w, cfg, ctx):
    bn, bm, bk, split, nw, ns, ev, at = cfg
    ns = min(ns, OPT["max_stages"])
    m, k = x.shape
    n = w.shape[0]
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    _skinny_kernel[(n // bn, split, -(-m // bm))](
        x, w, w, out, ctx.ws, ctx.cnt[2048:], m, n, k // bk, split, x.stride(0), w.stride(0), out.stride(0),
        BLOCK_N=bn, BLOCK_M=bm, BLOCK_K=bk, HILO=False, EVICT=bool(ev), ATOMIC=False, num_warps=nw, num_stages=ns)
    return out


# -------------------------------------------------------------------------------------------------- helpers
def n_for(layer, m):
    return SLICE_ROWS if layer == "unpooler" and m <= 8 else LAYERS[layer][0]


def make_x(m, k, dev, seed=0):
    g = torch.Generator(device=dev).manual_seed(seed)
    return torch.randn((m, k), generator=g, device=dev).to(torch.bfloat16)


def rel_err(out, ref):
    return float((out.double() - ref).norm() / ref.norm().clamp(min=1e-30))


def _time_set(fns, rounds=3, reps=16, cupti=True):
    graphs = [LU.capture(f) for f in fns]
    ts = [[] for _ in fns]
    for _ in range(rounds):
        for i, g in enumerate(graphs):
            ts[i].append(LU.time_graph(g, reps=reps)["med"])
    med = [statistics.median(t) for t in ts]
    spans = [None] * len(fns)
    if not cupti:
        del graphs
        return med, spans
    try:
        res = LU.cupti_batch(graphs, reps=8)
        spans = [r.get("span") for r in res]
    except Exception:
        pass
    del graphs
    return med, spans


def _c(c):
    return f"r{c[0]}k{c[1]}s{c[2]}u{c[3]}"


def _bh(n, k):
    return n * k * 2


def adversarial(dev):
    """[64, 1024] bf16: every 16-bit pattern once (incl. +-0, subnormals, +-inf, NaNs), shuffled."""
    pat = torch.arange(65536, dtype=torch.int32, device=dev)
    pat = pat[torch.randperm(65536, device=dev, generator=torch.Generator(device=dev).manual_seed(3))]
    pat = torch.where(pat >= 32768, pat - 65536, pat).to(torch.int16)
    return pat.view(64, 1024).view(torch.bfloat16)


# ---------------------------------------------------------------------------------------------- experiments
def exp_exact(budget_s):
    budget_s = min(budget_s, OPT["cap"]["c2_exact"])
    t0 = time.time()
    dev = "cuda"
    K = _build()
    by_mode = {}
    for nm, (r, lm) in K["info"].items():
        key = nm[4:6] if nm.startswith("czk_m") else nm[4:]
        a = by_mode.setdefault(key, [999, 0, 0])
        a[0], a[1], a[2] = min(a[0], r), max(a[1], r), max(a[2], lm)
    LU.emit(f"build nvrtc={K['build_s']:.1f}s load={K['load_s']:.2f}s cubin={K['cubin_kb']}KB regs min-max/lmem " +
            " ".join(f"{k}={a[0]}-{a[1]}/{a[2]}" for k, a in sorted(by_mode.items())))
    ctx = Ctx(dev)
    lines = []
    # adversarial: all bit patterns, and a wide-spread matrix with many zeros
    a = adversarial(dev)
    ea = encode(a)
    ok = torch.equal(decode_matrix(ea).view(torch.int16), a.view(torch.int16))
    g = torch.Generator(device=dev).manual_seed(5)
    wide = (torch.randn((256, 2048), generator=g, device=dev) * torch.exp2(
        torch.randint(-60, 60, (256, 2048), generator=g, device=dev).float())).to(torch.bfloat16)
    wide[torch.rand((256, 2048), generator=g, device=dev) < 0.3] = 0.0
    ew = encode(wide)
    ok2 = torch.equal(decode_matrix(ew).view(torch.int16), wide.view(torch.int16))
    lines.append(f"adversarial all65536 exact={ok} exc={ea['nexc']} finite={ea['finite']} | wide+30%zeros "
                 f"exact={ok2} exc={ew['nexc']} ({100 * ew['nexc'] / wide.numel():.1f}%)")
    # adversarial GEMM (finite wide matrix, patch-heavy) vs fp64
    for m in (1, 5, 32):
        x = make_x(m, 2048, dev, seed=11 + m)
        ref = x.double() @ wide.double().T
        seg = segments(ew, 256, 1, 2)
        o = run_cz(x, ew["s"], ew["c"], 256, (1, 4, 2, 4), 1, seg, ew, ctx)
        torch.cuda.synchronize()
        lines.append(f"  wide gemm m{m} relerr={rel_err(o, ref):.2e} segmax={seg['max']}")
    del a, ea, wide, ew
    for layer in LAYERS:
        if time.time() - t0 > budget_s - 4:
            lines.append("budget stop")
            break
        w = synth_weights(layer, device=dev)
        n, k = w.shape
        enc = encode(w)
        okd = torch.equal(decode_matrix(enc).view(torch.int16), w.view(torch.int16))
        wp = encode_plain(w)
        bits = (enc["s"].numel() + enc["c"].numel()) * 8 / (n * k) + enc["nexc"] * 64 / (n * k)
        parts = [f"{layer} Q={enc['q']} win={2 * enc['q']}-{2 * enc['q'] + 15} exc={enc['nexc']} "
                 f"({100 * enc['nexc'] / (n * k):.4f}%) bits/w={bits:.3f} decode_exact={okd}"]
        for m in MS:
            nn = n_for(layer, m)
            x = make_x(m, k, dev, seed=m)
            col = int(enc["cols"][0]) if enc["nexc"] else 0
            x[0].zero_()
            x[0, col] = 32.0  # probe row on an exception column
            ref = x.double() @ w[:nn].double().T
            c = cands(nn, k, m)[0]
            seg = segments(enc, nn, c[0], c[2])
            o1 = run_cz(x, enc["s"], enc["c"], nn, c, 1, seg, enc, ctx)
            o0 = run_cz(x, wp, wp, nn, c, 0, seg, None, ctx)
            torch.cuda.synchronize()
            pref = (x[0, col].float() * w[:nn, col].float()).to(torch.bfloat16).view(torch.int16)
            parts.append(f"m{m}:{_c(c)} e1={rel_err(o1, ref):.1e} e0={rel_err(o0, ref):.1e} "
                         f"probe={torch.equal(o1[0].view(torch.int16), pref)}/"
                         f"{torch.equal(o0[0].view(torch.int16), pref)}")
        lines.append(" ".join(parts))
        del w, enc, wp
    del ctx
    torch.cuda.synchronize()
    return lines


def exp_main(budget_s):
    budget_s = min(budget_s, OPT["cap"]["c2_main"])
    t0 = time.time()
    dev = "cuda"
    _build()
    ctx = Ctx(dev)
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    LU.emit(f"empty_us={LU.empty_us():.2f}")
    shapes = OPT["shapes"] or ([("pooler", m) for m in MS] + [("qkv_gate", m) for m in MS] +
                               [("unpooler", m) for m in MS] + [("o", m) for m in MS])
    cur = None
    for layer, m in shapes:
        if time.time() - t0 > budget_s - 8:
            LU.emit(f"budget stop before {layer} m{m}")
            break
        if cur is None or cur[0] != layer:
            cur = None
            torch.cuda.empty_cache()
            w = synth_weights(layer, device=dev)
            cur = (layer, w, encode(w), encode_plain(w))
        _, w, enc, wp = cur
        n, k = w.shape
        nn = n_for(layer, m)
        x = make_x(m, k, dev, seed=100 + m)
        ref = x.double() @ w[:nn].double().T
        empty = segments(enc, nn, 1, 1)
        empty = dict(off=torch.zeros((nn // 16) * 16 + 1, dtype=torch.int32, device=dev), rc=empty["rc"],
                     v=empty["v"], max=0)
        cl = cands(nn, k, m, sms)[:OPT["max_cands"]]
        ca = cands_ca(nn, k, m, sms)[:OPT["max_ca"]]
        fns = [lambda: run_inc(x, w[:nn], INC[(layer, m)], ctx)]
        names = ["inc"]
        cfgs = [None]
        segs = {}

        def seg_for(c, mode=1):
            key = (c[0] * (2 if mode >= 7 else 1), c[2])
            if key not in segs:
                segs[key] = segments(enc, nn, key[0], key[1])
            return segs[key]

        def add(tag, c, mode, plain):
            sg = empty if plain else seg_for(c, mode)
            a, b = (wp, wp) if plain else (enc["s"], enc["c"])
            try:
                o = run_cz(x, a, b, nn, c, mode, sg, None if plain else enc, ctx)
                torch.cuda.synchronize()
                e = rel_err(o, ref)
                if not e < 5e-3:
                    LU.emit(f"{layer} m{m} BAD {tag}{_c(c)} err={e:.1e}")
                    return
            except Exception as ex:  # noqa: BLE001
                LU.emit(f"{layer} m{m} ERR {tag}{_c(c)} {type(ex).__name__}: {str(ex)[:80]}")
                return
            fns.append(lambda: run_cz(x, a, b, nn, c, mode, sg, None if plain else enc, ctx))
            names.append(tag + _c(c))
            cfgs.append(c)

        for i, c in enumerate(cl):
            add("C", c, 1, False)
            if i < OPT["max_plain"]:
                add("P", c, 0, True)
        for i, c in enumerate(ca):
            add("A", c, 5, False)
            if i < OPT["max_plain"] // 2:
                add("Q", c, 6, True)
        for c in [c for c in ca if (nn // 16) % (2 * c[0]) == 0 and c[3] == 8 and
                  c[0] * c[1] * 8 * 1536 <= CA_SMEM["max"]][:OPT["max_rpw"]]:
            add("B", c, 7, False)
        med, spans = _time_set(fns, rounds=OPT["main_rounds"], reps=OPT["main_reps"])

        def best(tag):
            ii = [i for i, nm in enumerate(names) if nm[0] == tag]
            return min(ii, key=lambda i: med[i]) if ii else None

        bc, bp, ba, bq, bb = best("C"), best("P"), best("A"), best("Q"), best("B")
        if bc is None or ba is None:
            LU.emit(f"{layer} m{m} n{nn} inc={med[0]:.2f} no valid cz config")
            continue
        cb, cab = cfgs[bc], cfgs[ba]
        sgc, sga = seg_for(cb), seg_for(cab)
        cbb = cfgs[bb] if bb is not None else None
        sgb = seg_for(cbb, 7) if cbb else None
        # re-time the winners (no winner's curse) + the cost split at each: MODE 2 (no decode ALU), no patch,
        # plain bf16 at the same config, L2::256B hint
        ex_f = [lambda: run_inc(x, w[:nn], INC[(layer, m)], ctx),
                lambda: run_cz(x, enc["s"], enc["c"], nn, cb, 1, sgc, enc, ctx),
                lambda: run_cz(x, enc["s"], enc["c"], nn, cb, 2, sgc, enc, ctx),
                lambda: run_cz(x, enc["s"], enc["c"], nn, cb, 1, empty, enc, ctx),
                lambda: run_cz(x, wp, wp, nn, cb, 0, empty, None, ctx),
                lambda: run_cz(x, enc["s"], enc["c"], nn, cb, 3, sgc, enc, ctx),
                lambda: run_cz(x, wp, wp, nn, cb, 4, empty, None, ctx),
                lambda: run_cz(x, enc["s"], enc["c"], nn, cab, 5, sga, enc, ctx),
                lambda: run_cz(x, wp, wp, nn, cab, 6, empty, None, ctx),
                lambda: run_cz(x, enc["s"], enc["c"], nn, cab, 5, empty, enc, ctx)]
        p8 = bool(cbb) and cbb[0] * cbb[1] * cbb[3] * 2048 <= CA_SMEM["max"]
        if cbb:
            ex_f += [lambda: run_cz(x, enc["s"], enc["c"], nn, cbb, 7, sgb, enc, ctx)]
        if p8:
            ex_f += [lambda: run_cz(x, wp, wp, nn, cbb, 8, empty, None, ctx)]
        med2, _ = _time_set(ex_f, rounds=OPT["main_rounds"] + 2, reps=OPT["main_reps"] + 4, cupti=False)
        opts = [(med2[1], cb, 1), (med2[7], cab, 5)] + ([(med2[10], cbb, 7)] if cbb else [])
        OPT["best"][(layer, m)] = min(opts)[1:]
        LU.emit(f"{layer} m{m} n{nn} inc={med[0]:.2f}/{LU.f1(spans[0])} comp={med[bc]:.2f}/{LU.f1(spans[bc])} "
                f"[{names[bc][1:]}] d={med[0] - med[bc]:+.2f} plain={med[bp]:.2f}/{LU.f1(spans[bp])} "
                f"[{names[bp][1:]}] | rerun inc={med2[0]:.2f} comp={med2[1]:.2f} triv={med2[2]:.2f} "
                f"nopatch={med2[3]:.2f} plain@c={med2[4]:.2f} hint={med2[5]:.2f} plainhint={med2[6]:.2f} "
                f"ca={med2[7]:.2f} [{names[ba][1:]}] caplain={med2[8]:.2f} canop={med2[9]:.2f} " +
                (f"rpw={med2[10]:.2f} [{names[bb][1:]}] rpwplain={med2[11] if p8 else float('nan'):.2f} "
                 if cbb else "") +
                f"exc={sgc['max']}/seg")
        top = sorted([i for i, nm in enumerate(names) if nm[0] in "CA"], key=lambda i: med[i])[:3]
        LU.emit(f"  {layer} m{m} top " + " ".join(f"{names[i]}={med[i]:.2f}/{LU.f1(spans[i])}" for i in top) +
                (f" Q={med[bq]:.2f}" if bq is not None else ""))
    del ctx, cur
    torch.cuda.synchronize()
    return [f"total {time.time() - t0:.0f}s"]


def exp_dthru(budget_s):
    """Decode throughput without MMA/x: 50 MB of planes (= pooler at 12 bits/w), grid-stride, cold and warm L2."""
    budget_s = min(budget_s, OPT["cap"]["c2_dthru"])
    dev = "cuda"
    _build()
    n_ls = (4096 // 16) * (8192 // 32) * 32  # lane-steps of the pooler
    sp = torch.randint(0, 255, (n_ls * 16,), dtype=torch.uint8, device=dev)
    cp = torch.randint(0, 255, (n_ls * 8,), dtype=torch.uint8, device=dev)
    sink = torch.zeros(1024, dtype=torch.int32, device=dev)
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    out = []
    nw = n_ls * 16
    for grid_mul in (2, 4, 8):
        grid = sms * grid_mul
        fns, names = [], []
        for nm in ("czd_raw", "czd_triv", "czd_dec"):
            fns.append(lambda nm=nm: _launch(nm, (grid, 1), 256, 0, [("p", sp), ("p", cp), ("p", sink),
                                                                      ("l", n_ls), ("u", 53 * 0x01010101)]))
            names.append(nm[4:])
        graphs = [LU.capture(f) for f in fns]
        res = LU.cupti_batch(graphs, reps=8, flush=True)
        warm = []
        for g in graphs:
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            g.replay()
            a.record()
            for _ in range(20):
                g.replay()
            b.record()
            torch.cuda.synchronize()
            warm.append(a.elapsed_time(b) * 1e3 / 20)
        out.append(f"grid={grid}x256 " + " ".join(
            f"{nm}:cold={LU.f1(r.get('span'))}us({(nw / (r['span'] * 1e3)) if r.get('span') else 0:.0f}GW/s,"
            f"{(nw * 1.5 / (r['span'] * 1e3)) if r.get('span') else 0:.0f}GB/s) warm={wu:.2f}us"
            f"({nw / (wu * 1e3):.0f}GW/s)" for nm, r, wu in zip(names, res, warm)))
        del graphs
    del sp, cp, sink
    torch.cuda.synchronize()
    return out


def exp_near(budget_s):
    """Nearby (unscored) m with the bucket's best compressed config from c2_main vs the incumbent's bucket config."""
    budget_s = min(budget_s, OPT["cap"]["c2_near"])
    t0 = time.time()
    dev = "cuda"
    _build()
    ctx = Ctx(dev)
    out = []
    for layer in ("pooler", "qkv_gate", "unpooler", "o"):
        if time.time() - t0 > budget_s - 5:
            out.append("budget stop")
            break
        w = synth_weights(layer, device=dev)
        enc = encode(w)
        n, k = w.shape
        parts = [layer]
        for m in (2, 4, 12, 24):
            b = next(bb for bb in MS if m <= bb)
            cb, md = OPT["best"].get((layer, b)) or (cands(n_for(layer, m), k, m)[0], 1)
            nn = n_for(layer, m)
            x = make_x(m, k, dev, seed=300 + m)
            seg = segments(enc, nn, cb[0] * (2 if md >= 7 else 1), cb[2])
            o = run_cz(x, enc["s"], enc["c"], nn, cb, md, seg, enc, ctx)
            torch.cuda.synchronize()
            e = rel_err(o, x.double() @ w[:nn].double().T)
            med, _ = _time_set([lambda: run_inc(x, w[:nn], INC[(layer, b)], ctx),
                                lambda: run_cz(x, enc["s"], enc["c"], nn, cb, md, seg, enc, ctx)], rounds=3,
                               reps=16, cupti=False)
            parts.append(f"m{m}:inc={med[0]:.2f} comp={med[1]:.2f} d={med[0] - med[1]:+.2f} m{md} err={e:.1e}")
        out.append(" ".join(parts))
        del w, enc
    del ctx
    torch.cuda.synchronize()
    return out


EXPERIMENTS = [
    dict(name="c2_exact", fn=exp_exact, est_s=25, risky=True,
         doc="NVRTC build + bit-exact decode (4 layers + all bit patterns) + GEMM err/probe, CUDA czk"),
    dict(name="c2_main", fn=exp_main, est_s=100, risky=True,
         doc="incumbent vs czk compressed/plain/triv/nopatch per (layer, m<=32), config sweep"),
    dict(name="c2_dthru", fn=exp_dthru, est_s=12, risky=True,
         doc="czk decode throughput without MMA (raw/2-prmt/exact), cold + warm L2"),
    dict(name="c2_near", fn=exp_near, est_s=15, risky=True,
         doc="nearby m (2, 4, 12, 24) with the bucket's best compressed config vs incumbent"),
]
