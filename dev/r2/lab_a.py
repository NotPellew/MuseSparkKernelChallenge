
# ================================================================ LAB A (r2 check A): library battery + fixed-cost diag
# Runs at the end of prepare() on synthetic inputs only, prints compact "LAB" lines; never changes the table.
LAB_END_S = 238.0  # stop starting new lab items after this many seconds of prepare
LAB_LT_MAX = 40  # cuBLASLt heuristic algos timed per shape and bias mode

_PROBE_SRC = r"""
template <int N>
__global__ void icprobe_kernel(float* out, float a, float b) {
  float v0 = threadIdx.x, v1 = v0 + 1.f, v2 = v0 + 2.f, v3 = v0 + 3.f;
#pragma unroll
  for (int i = 0; i < N; ++i) {
    v0 = fmaf(v0, a, b); v1 = fmaf(v1, a, b); v2 = fmaf(v2, a, b); v3 = fmaf(v3, a, b);
  }
  if (v0 + v1 + v2 + v3 == 1234.5f) out[threadIdx.x] = v0;
}
int64_t ic_probe(int64_t which, int64_t out, int64_t grid, int64_t stream) {
  float* o = (float*)out;
  cudaStream_t s = (cudaStream_t)stream;
  switch (which) {
    case 0: icprobe_kernel<128><<<(unsigned)grid, 128, 0, s>>>(o, 0.999f, 0.001f); break;
    case 1: icprobe_kernel<512><<<(unsigned)grid, 128, 0, s>>>(o, 0.999f, 0.001f); break;
    case 2: icprobe_kernel<2048><<<(unsigned)grid, 128, 0, s>>>(o, 0.999f, 0.001f); break;
    default: return -1;
  }
  return (int64_t)cudaGetLastError();
}
"""
_PROBE_CPP = "\nint64_t ic_probe(int64_t which, int64_t out, int64_t grid, int64_t stream);\n"
_WS_SRC = _WS_SRC + _PROBE_SRC
_WS_CPP = _WS_CPP + _PROBE_CPP

# Triton variants (deeper pipelines / other tiles) for the split-K shapes; BM is filled per m.
_LAB_TRI = {
    "qkv_gate": [(64, 0, 256, 2, 4, 5, 0, 0), (64, 0, 128, 2, 4, 8, 0, 0), (64, 0, 128, 3, 4, 8, 0, 0),
                 (16, 0, 512, 1, 4, 5, 0, 0)],
    "unpooler": [(64, 0, 256, 4, 4, 5, 0, 0), (16, 0, 512, 2, 4, 5, 0, 0), (32, 0, 256, 4, 4, 6, 0, 0)],
    "pooler": [(64, 0, 256, 2, 4, 5, 0, 0), (32, 0, 512, 1, 4, 4, 0, 0)],
    "router": [(32, 0, 128, 16, 4, 8, 0, 1), (16, 0, 256, 8, 4, 6, 0, 1)],
}
_LAB_TRI_MS = {"qkv_gate": (1, 16), "unpooler": (1, 8), "pooler": (1, 16), "router": (1, 16)}


def _lab_main(state, weights, t_start):
    dev = weights["router"].device
    T = lambda: time.time() - t_start  # noqa: E731
    flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=dev)
    tiny = torch.zeros(1, device=dev)
    emp = _graph_time(lambda: tiny.add_(1), flush, 15)
    print(f"LAB start t={T():.0f}s empty={emp:.2f}", flush=True)
    gen = torch.Generator(device=dev).manual_seed(777)
    errs, res, ctx = {}, {}, {}
    zb = torch.zeros(8192, dtype=torch.bfloat16, device=dev)

    def note(b, e):
        errs.setdefault(b, f"{type(e).__name__}:{str(e)[:110]}")

    def trial(key, name, fn, reps=9):
        x, ref, tol = ctx[key]
        try:
            out = fn()
            torch.cuda.synchronize()
            err = float((out.double() - ref).norm() / ref.norm())
            if not (err < tol) or not bool(torch.isfinite(out).all()):
                res[key].append((float("inf"), name, err))
                return None
            t = _graph_time(fn, flush, reps)
            res[key].append((t, name, err))
            return t
        except Exception as e:  # noqa: BLE001
            note(name.split("#")[0].rstrip("0123456789:"), e)
            try:
                torch.cuda.synchronize()
            except Exception:  # noqa: BLE001
                pass
            return None

    bf = ("qkv_gate", "o", "pooler", "unpooler")
    for layer in bf + ("router",):
        n_full, k = weights[layer].shape
        for m in M_BUCKETS:
            n = _n_for(layer, m, n_full)
            x = _synthetic_x(m, k, gen, dev)
            ref = x.double() @ weights[layer][:n].double().T
            if layer != "router":
                ref = ref.to(torch.bfloat16).double()
            ctx[(layer, m)] = (x, ref, 2e-5 if layer == "router" else 5e-3)
            res[(layer, m)] = []

    # 1) incumbent + torch cuBLAS variants
    wt = {l: weights[l].t().contiguous() for l in bf}
    for (layer, m), (x, ref, tol) in ctx.items():
        n = ref.shape[1]
        inc = state["table"].get((layer, m))
        if inc is not None:
            trial((layer, m), "inc", lambda: _run(inc, layer, x, n, state))
        if layer != "router":
            w = weights[layer][:n]
            trial((layer, m), "cub", lambda: x @ w.T)
            trial((layer, m), "cubt", lambda: torch.mm(x, wt[layer][:, :n]))
            trial((layer, m), "addmm", lambda: torch.addmm(zb[:n], x, w.T))
    print(f"LAB t={T():.0f}s torch done", flush=True)

    # 2) cuBLASLt heuristic algo list through flashinfer's module (TN layout = F.linear's, +- bias epilogue)
    lt = None
    try:
        from flashinfer.gemm import gemm_base as _fgb

        t0 = time.time()
        lt = _fgb.get_mm_bf16_cublaslt_module().cublaslt_bf16_gemm_runner()
        lt_ws = _fgb._get_cache_buf("mm_bf16_workspace", _fgb.DEFAULT_WORKSPACE_SIZE, dev)
        print(f"LAB lt build {time.time() - t0:.1f}s ws={lt_ws.numel() * lt_ws.element_size() >> 20}MB", flush=True)
    except Exception as e:  # noqa: BLE001
        note("lt", e)
    if lt is not None:
        for (layer, m), (x, ref, tol) in ctx.items():
            if layer == "router" or T() > LAB_END_S - 60:
                continue
            n = ref.shape[1]
            w = weights[layer][:n]
            for bias in ((None, zb[:n]) if m >= 32 else (None,)):
                out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
                inputs = [x, w.T, bias, False, out, lt_ws]
                try:
                    _, cnt = lt._get_algos(inputs)
                except Exception as e:  # noqa: BLE001
                    note("lt", e)
                    continue
                tag = "ltb" if bias is not None else "lt"
                res[(layer, m)].append((float("nan"), f"{tag}n{cnt}", 0.0))
                for a in range(min(cnt, LAB_LT_MAX)):
                    trial((layer, m), f"{tag}#{a}", lambda a=a, inputs=inputs: lt.forward(inputs, tactic=a), reps=5)
        print(f"LAB t={T():.0f}s lt done", flush=True)

    # 3) flashinfer tinygemm2 (m<=64) and cuDNN (m>=16)
    try:
        from flashinfer.gemm import tinygemm_bf16 as _tg
    except Exception as e:  # noqa: BLE001
        _tg = None
        note("tg", e)
    try:
        from flashinfer import mm_bf16 as _fmm
    except Exception as e:  # noqa: BLE001
        _fmm = None
        note("cdn", e)
    for (layer, m), (x, ref, tol) in ctx.items():
        if layer == "router" or T() > LAB_END_S - 50:
            continue
        n = ref.shape[1]
        w = weights[layer][:n]
        if _tg is not None and m <= 64 and "tg" not in errs:
            out_tg = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
            t0 = time.time()
            trial((layer, m), "tg", lambda: (_tg(x, w, out_tg), out_tg)[1])
            if layer == "qkv_gate" and m == 1:
                print(f"LAB tg first-call {time.time() - t0:.1f}s", flush=True)
        if _fmm is not None and m >= 16 and "cdn" not in errs:
            out_c = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
            trial((layer, m), "cdn", lambda: _fmm(x, w.T, out=out_c, backend="cudnn"))
    print(f"LAB t={T():.0f}s tg/cdn done", flush=True)

    # 4) Triton deeper pipelines / other tiles on the split-K shapes
    for layer, cfgs in _LAB_TRI.items():
        for m in _LAB_TRI_MS[layer]:
            if T() > LAB_END_S - 45:
                break
            x, ref, tol = ctx[(layer, m)]
            n = ref.shape[1]
            bm = 16 if m <= 16 else 32
            for c in cfgs:
                cfg = (c[0], bm) + c[2:]
                if not _skinny_ok(m, n, x.shape[1], cfg):
                    continue
                ch = ("skinny", cfg)
                trial((layer, m), "T" + _fmt(ch)[1:], lambda ch=ch: _run(ch, layer, x, n, state))
    print(f"LAB t={T():.0f}s triton done", flush=True)

    # 6) fixed-cost / icache diag: 1 vs 2 launches in one graph (2nd on another cold weight copy or the same)
    try:
        if T() < LAB_END_S - 38:
            _lab_diag(state, weights, flush, emp, ctx, T)
    except Exception as e:  # noqa: BLE001
        note("diag", e)
        try:
            torch.cuda.synchronize()
        except Exception:  # noqa: BLE001
            pass

    # 5) SGLang hopper_bf16_gemv (m=1) and the MuseSpark v1.2 FP32 router GEMM (m<=8)
    try:
        from sglang.kernels.ops.gemm.hopper_bf16_gemv import hopper_bf16_gemv as _gv
    except Exception as e:  # noqa: BLE001
        _gv = None
        note("gv", e)
    for layer in ("qkv_gate", "unpooler"):
        if _gv is None or T() > LAB_END_S - 25 or "gv" in errs:
            break
        x, ref, tol = ctx[(layer, 1)]
        w = weights[layer][:ref.shape[1]].contiguous()
        t0 = time.time()
        trial((layer, 1), "gv", lambda: _gv(x, w))
        print(f"LAB gv {layer} first-call {time.time() - t0:.1f}s", flush=True)
    try:
        from sglang.kernels.ops.muse_spark_v12.router_gemm import router_gemm as _rg

        w_t = weights["router"].t().contiguous()
        for m in (1, 8):
            if T() > LAB_END_S - 15:
                break
            x, ref, tol = ctx[("router", m)]
            trial(("router", m), "rg", lambda: _rg(x.float(), w_t))
    except Exception as e:  # noqa: BLE001
        note("rg", e)
    print(f"LAB t={T():.0f}s sglang done", flush=True)

    # 7) DeepGEMM bf16_gemm_nt (JIT per config; last: only the remaining budget)
    try:
        import deep_gemm as _dg
        import inspect as _insp

        try:
            print(f"LAB dg sig {_insp.signature(_dg.bf16_gemm_nt)}"[:220], flush=True)
        except Exception:  # noqa: BLE001
            print(f"LAB dg doc {str(_dg.bf16_gemm_nt.__doc__)[:200]}", flush=True)
        dl = []
        for layer, m in [(l, mm) for mm in (128, 256, 64, 16, 1) for l in bf]:
            if T() > LAB_END_S or "dg" in errs:
                break
            x, ref, tol = ctx[(layer, m)]
            n = ref.shape[1]
            w = weights[layer][:n]
            out_d = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
            t0 = time.time()
            t = trial((layer, m), "dg", lambda: (_dg.bf16_gemm_nt(x, w, out_d), out_d)[1])
            inc = next((r[0] for r in res[(layer, m)] if r[1] == "inc"), float("nan"))
            dl.append(f"{layer[:3]}{m}:{'-' if t is None else f'{t:.2f}'}(inc {inc:.2f}, {time.time() - t0:.0f}s)")
        print("LAB dg " + " ".join(dl), flush=True)
    except Exception as e:  # noqa: BLE001
        note("dg", e)
    # per-shape summary: incumbent vs the best of each family (graph us incl. ~empty)
    fams = ("inc", "cub", "cubt", "addmm", "lt", "ltb", "tg", "cdn", "gv", "rg", "T", "dg")
    lines = []
    for (layer, m), rs in res.items():
        best = {}
        cnts = []
        for t, name, err in rs:
            if name.startswith(("ltn", "ltbn")):
                cnts.append(name)
                continue
            fam = "T" if name.startswith("T") else name.split("#")[0]
            if fam not in best or t < best[fam][0]:
                best[fam] = (t, name, err)
        parts = []
        for f in fams:
            if f in best:
                t, name, err = best[f]
                tag = name if f in ("T",) or "#" in name else f
                parts.append(f"{tag}={t:.2f}" + (f"/e{err:.1e}" if f not in ("inc", "T") else ""))
        lines.append(f"LAB S {layer[:3]}{m} " + " ".join(parts) + (f" [{','.join(cnts)}]" if cnts else ""))
    print("\n".join(lines), flush=True)

    if errs:
        print("LAB errs " + " | ".join(f"{k}:{v}" for k, v in errs.items())[:1400], flush=True)
    del flush, wt
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    print(f"LAB end t={T():.0f}s", flush=True)


def _lab_diag(state, weights, flush, emp, ctx, T):
    t0 = time.time()
    _ws_build()
    if _WS is None:
        print("LAB diag: ws build failed", flush=True)
        return
    print(f"LAB diag build {time.time() - t0:.1f}s", flush=True)
    lines = []
    out = torch.zeros(1024, device=weights["router"].device)
    for which, kb in ((0, 8), (1, 32), (2, 128)):
        for grid in (132, 1):
            f1 = lambda w=which, g=grid: _WS.ic_probe(w, out.data_ptr(), g, torch.cuda.current_stream().cuda_stream)  # noqa: E731
            t1 = _graph_time(f1, flush, 15)
            t2 = _graph_time(lambda: (f1(), f1()), flush, 15)
            lines.append(f"probe{kb}KB/g{grid}: 1x {t1 - emp:.2f} 2nd {t2 - t1:.2f}")
    print("LAB icache " + " | ".join(lines), flush=True)
    lines = []
    sb = dict(state)
    sb["wp"] = {}
    sa = dict(state)
    sa["wp"] = {}
    cases = [("o", 1, state["table"].get(("o", 1))), ("qkv_gate", 1, state["table"].get(("qkv_gate", 1))),
             ("unpooler", 1, state["table"].get(("unpooler", 1))), ("o", 1, ("cublas",)),
             ("o", 1, ("ws", (8, 64, 1, 8, 8, 2, 0, WS_ONE_PER_SM))),
             ("qkv_gate", 1, ("ws", (8, 144, 6, 8, 5, 1, 1, WS_ONE_PER_SM)))]
    for layer, m, choice in cases:
        if choice is None or T() > LAB_END_S:
            continue
        x, ref, tol = ctx[(layer, m)]
        n = ref.shape[1]
        wa = weights[layer]
        wb = wa.clone()
        sb[layer] = wb
        if choice[0] == "ws":
            if not (_ws_ok(m, n, x.shape[1], choice[1], False) and _ws_fits(choice[1], m, n, x.shape[1], False)):
                lines.append(f"{layer[:3]}{_fmt(choice)}:nofit")
                continue
            sa["wp"][layer] = _ws_pack(wa)
            sb["wp"][layer] = _ws_pack(wb)
        try:
            o1 = _run(choice, layer, x, n, sa)
            torch.cuda.synchronize()
            err = float((o1.double() - ref).norm() / ref.norm())
            t1 = _graph_time(lambda: _run(choice, layer, x, n, sa), flush, 15)
            t2 = _graph_time(lambda: (_run(choice, layer, x, n, sa), _run(choice, layer, x, n, sb)), flush, 15)
            t3 = _graph_time(lambda: (_run(choice, layer, x, n, sa), _run(choice, layer, x, n, sa)), flush, 15)
            lines.append(f"{layer[:3]}{m}:{_fmt(choice)} 1x {t1 - emp:.2f} +coldW {t2 - t1:.2f} +warmW {t3 - t1:.2f}"
                         f" e{err:.0e}")
        except Exception as e:  # noqa: BLE001
            lines.append(f"{layer[:3]}{_fmt(choice)}:ERR {type(e).__name__} {str(e)[:60]}")
            torch.cuda.synchronize()
        del wb
        sb[layer] = state[layer]
        sa["wp"].pop(layer, None)
        sb["wp"].pop(layer, None)
    print("LAB fixed " + " | ".join(lines), flush=True)
