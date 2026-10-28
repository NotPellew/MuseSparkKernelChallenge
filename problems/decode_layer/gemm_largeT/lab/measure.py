"""gemm_largeT measurement lab (H200 box, judge image). Cold-L2 CUDA-graph replay timing of the decode dense projections
at verify sizes, the np2c paths, and a cuBLASLt sweep (heuristics + v18's expand: split-K, stages, swizzle, cluster).

  python3 measure.py peak      tensor peak (big GEMM) + L2 broadcast / distinct read bandwidth
  python3 measure.py base      np2c's own path per (layer, T) + torch.mm variants
  python3 measure.py sweep     cuBLASLt sweep per (layer, T, out dtype, layout); top 12 printed, all saved to JSON
  python3 measure.py all

Timing: each op is captured alone in a CUDA graph; every replay follows a 256 MB read (cold L2); event-timed, minus the
replay cost of an empty graph; median of REPS. Same method as rebase/lab/bw_probe.py.
"""
import importlib.util
import json
import os
import statistics
import sys
import time

import torch
from torch.utils.cpp_extension import load_inline

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "../../../.."))
BASE = os.path.join(REPO, "problems/decode_layer/rebase/cand_vj_np2b.py")   # np2c unsafe as base (0393)
OUT = os.path.join(HERE, "results")
REPS = int(os.environ.get("GLT_REPS", "40"))
dev = torch.device("cuda")

# (name, N, K, out dtype in np2c): pr = pooler 4096 rows + router hi 256 + lo 256 rows, FP32 out (torch.mm out_dtype)
LAYERS = {"pr": (4608, 8192, torch.float32), "un": (8192, 4096, torch.bfloat16), "o": (8192, 1024, torch.bfloat16)}
TS = [int(t) for t in os.environ.get("GLT_TS", "128,256").split(",")]

_flush = None
_sink = None
_over = None


def _init_timer():
    global _flush, _sink, _over
    if _flush is not None:
        return
    _flush = torch.ones(64 * 1024, 1024, device=dev)
    _sink = torch.empty(1024, device=dev)
    tmp = torch.zeros(1, device=dev)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        tmp.add_(1)
    _over = 0.0
    _over = time_graph(g, 60)


def time_graph(g, reps=None):
    reps = reps or REPS
    ts = []
    for _ in range(reps):
        torch.sum(_flush, dim=0, out=_sink)
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        g.replay()
        b.record()
        torch.cuda.synchronize()
        ts.append(a.elapsed_time(b) * 1e3)
    return statistics.median(ts) - _over


def time_fn(fn, reps=None):
    _init_timer()
    fn()
    torch.cuda.synchronize()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()
    return time_graph(g, reps)


def floors(name, T):
    N, K, od = LAYERS[name]
    byts = N * K * 2 + T * K * 2 + T * N * (4 if od == torch.float32 else 2)
    flop = 2.0 * T * N * K
    return byts, flop


def report(name, T, us, extra=""):
    byts, flop = floors(name, T)
    mem = byts / 4.45e12 * 1e6
    ten = flop / 989e12 * 1e6
    return (f"{name:3s} T={T:3d} {us:8.2f} us  {byts / us / 1e6:5.2f} TB/s  {flop / us / 1e6:6.1f} TFLOP/s  "
            f"floor mem {mem:5.2f} tensor {ten:5.2f}  eff {max(mem, ten) / us * 100:5.1f} %  {extra}")


def load_base():
    spec = importlib.util.spec_from_file_location("np2c_mod", BASE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def make_weights(seed=1):
    g = torch.Generator(device=dev).manual_seed(seed)
    w = {n: (torch.randn(N, K, generator=g, device=dev) * 0.02).to(torch.bfloat16) for n, (N, K, _) in LAYERS.items()}
    return w


# ------------------------------------------------------------------------------------------------------------------
def cmd_peak(res):
    _init_timer()
    for n in (4096, 8192):
        a = torch.randn(n, n, device=dev, dtype=torch.bfloat16)
        b = torch.randn(n, n, device=dev, dtype=torch.bfloat16)
        c = torch.empty(n, n, device=dev, dtype=torch.bfloat16)
        us = time_fn(lambda: torch.mm(a, b, out=c), 20)
        tf = 2 * n ** 3 / us / 1e6
        print(f"peak bf16 mm {n}^3: {us:9.1f} us  {tf:6.1f} TFLOP/s", flush=True)
        res.setdefault("peak", []).append({"n": n, "us": us, "tflops": tf})
    # L2 bandwidth: broadcast (all CTAs read the same S bytes, R times) and distinct (each CTA its own slice)
    src = r'''
#include <ATen/cuda/CUDAContext.h>
__global__ void rd(const int4* __restrict__ p, long long n16, int rounds, int distinct, int* out) {
  long long base = distinct ? (long long)blockIdx.x * n16 : 0;
  int4 acc = make_int4(0, 0, 0, 0);
  for (int r = 0; r < rounds; ++r)
    for (long long i = threadIdx.x; i < n16; i += blockDim.x) {
      int4 v; const int4* q = p + base + ((i + r * 97) % n16);
      asm volatile("ld.global.nc.v4.s32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(q));
      acc.x ^= v.x; acc.y ^= v.y; acc.z ^= v.z; acc.w ^= v.w;
    }
  if ((acc.x ^ acc.y ^ acc.z ^ acc.w) == 0x12345678) out[0] = 1;
}
void l2rd(torch::Tensor buf, long long bytes_per_cta, int rounds, int distinct, int ctas, torch::Tensor out) {
  rd<<<ctas, 1024, 0, at::cuda::getCurrentCUDAStream()>>>((const int4*)buf.data_ptr(), bytes_per_cta / 16, rounds,
                                                         distinct, (int*)out.data_ptr());
}
'''
    ext = load_inline("glt_l2probe_v1", cpp_sources="void l2rd(torch::Tensor, long long, int, int, int, torch::Tensor);",
                      cuda_sources="#include <torch/extension.h>\n" + src, functions=["l2rd"],
                      extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
    buf = torch.ones(64 << 20, dtype=torch.uint8, device=dev)
    o = torch.zeros(1, dtype=torch.int32, device=dev)
    for distinct, per in ((0, 1 << 20), (0, 4 << 20), (1, 256 << 10)):
        for rounds in (4, 16):
            us = time_fn(lambda: ext.l2rd(buf, per, rounds, distinct, 132, o), 20)
            tot = 132.0 * per * rounds
            print(f"L2 {'distinct' if distinct else 'broadcast'} {per >> 10} KB/CTA x {rounds} rounds, 132 CTAs: "
                  f"{us:8.2f} us  {tot / us / 1e6:6.2f} TB/s (SM ingress)", flush=True)
            res.setdefault("l2", []).append({"distinct": distinct, "per": per, "rounds": rounds, "us": us,
                                             "tbs": tot / us / 1e6})


def cmd_base(res):
    mod = load_base()
    w = make_weights()
    full = {"qkv_gate": (torch.randn(2304, 8192, device=dev) * 0.02).to(torch.bfloat16), "o": w["o"],
            "pooler": w["pr"][:4096].contiguous(), "unpooler": w["un"],
            "router": torch.randn(256, 8192, device=dev) * 0.02}
    t0 = time.time()
    s18 = mod._np2b_v18_prepare(full)
    print(f"v18 prepare {time.time() - t0:.1f} s", flush=True)
    for T in TS:
        for name, (N, K, od) in LAYERS.items():
            x = (torch.randn(T, K, device=dev) * 0.5).to(torch.bfloat16)
            rows = []
            rows.append(("torch.mm fp32", time_fn(lambda: torch.mm(x, w[name].t(), out_dtype=torch.float32))))
            rows.append(("torch.mm bf16", time_fn(lambda: torch.mm(x, w[name].t()))))
            if name != "pr":
                layer = {"un": "unpooler", "o": "o"}[name]
                fn = lambda: mod._np2b_v18_kernel_fn({"x": x, "config": {"layer": layer, "m": T, "n": N, "k": K}}, s18)
                rows.append(("np2c v18 path", time_fn(fn)))
            for lab, us in rows:
                line = report(name, T, us, lab)
                print(line, flush=True)
                res.setdefault("base", []).append({"layer": name, "T": T, "path": lab, "us": us})


def _lt_ext(fp32):
    mod = load_base()
    cpp = mod.tt_lt__LT_CPP
    if fp32:
        cpp = cpp.replace("LT_OK(cublasLtMatrixLayoutCreate(&d_layout, CUDA_R_16BF,",
                          "LT_OK(cublasLtMatrixLayoutCreate(&d_layout, CUDA_R_32F,")
        cpp = cpp.replace("CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF,", "CUDA_R_16BF, CUDA_R_16BF, CUDA_R_32F, CUDA_R_32F,")
        assert cpp.count("CUDA_R_32F, CUDA_R_32F,") >= 2
    return load_inline(name=f"glt_lt_sweep_{'f32' if fp32 else 'bf16'}_v1", cpp_sources=cpp, with_cuda=True,
                       extra_cflags=["-O3", "-std=c++20"], extra_ldflags=["-l:libcublasLt.so.13"], verbose=False)


def cmd_sweep(res):
    w = make_weights()
    ws = torch.empty(128 << 20, device=dev, dtype=torch.uint8)
    for fp32 in {"f32": (True,), "bf16": (False,)}.get(os.environ.get("GLT_SWEEP_DT", ""), (False, True)):
        ext = _lt_ext(fp32)
        ctx = ext.Context(ws)
        for T in TS:
            for name, (N, K, od) in LAYERS.items():
                if fp32 and name != "pr":
                    continue
                x = (torch.randn(T, K, device=dev) * 0.5).to(torch.bfloat16)
                ref = (x.float() @ w[name].float().t())
                out = torch.empty(T, N, device=dev, dtype=torch.float32 if fp32 else torch.bfloat16)
                found = []
                for layout in (0, 1, 2, 3):
                    wl = w[name] if layout < 2 else w[name].t().contiguous()
                    plan = ext.Plan(ctx, wl, T, N, K, layout, 0)
                    plan.enumerate(True)
                    n0 = len(plan.metadata())
                    plan.expand(list(range(n0)))
                    meta = plan.metadata()
                    t1 = time.time()
                    for idx, row in enumerate(meta):
                        if time.time() - t1 > float(os.environ.get("GLT_SWEEP_S", "150")):
                            print(f"  time cap after {idx} algos", flush=True)
                            break
                        out.zero_()
                        if plan.run(x, out, idx) != 0:
                            continue
                        torch.cuda.synchronize()
                        err = float((out.float() - ref).norm() / ref.norm())
                        if not err < 1e-2:
                            continue
                        try:
                            us = time_fn(lambda: plan.run(x, out, idx), 15)
                        except Exception:  # noqa: BLE001
                            continue
                        found.append({"layout": layout, "cfg": row[:9], "ws": row[9], "us": us, "err": err})
                    print(f"  {name} T={T} {'f32' if fp32 else 'bf16'} layout {layout}: {len(meta)} algos ({n0} base) "
                          f"in {time.time() - t1:.0f} s", flush=True)
                    del plan
                found.sort(key=lambda r: r["us"])
                # re-time the top 12 with full reps
                top = found[:12]
                for r in top:
                    wl = w[name] if r["layout"] < 2 else w[name].t().contiguous()
                    plan = ext.Plan(ctx, wl, T, N, K, r["layout"], 0)
                    i = plan.restore(list(r["cfg"]))
                    if i >= 0:
                        r["us_full"] = time_fn(lambda: plan.run(x, out, i))
                top.sort(key=lambda r: r.get("us_full", 1e9))
                print(f"== {name} T={T} out {'fp32' if fp32 else 'bf16'}: {len(found)} valid configs", flush=True)
                for r in top:
                    print("   " + report(name, T, r.get("us_full", r["us"]), f"L{r['layout']} cfg {r['cfg']} ws {r['ws']}"),
                          flush=True)
                res.setdefault("sweep", []).append({"layer": name, "T": T, "fp32": fp32, "all": found, "top": top})


def cmd_dirty(res):
    """Chain-effect probe: the GEMM after a preamble in the same graph, minus the preamble alone.
    preambles: memset of D MB (dirty L2 lines that the weight stream must write back), and a 'heavy' 8192x8192x2048 GEMM
    (power / clock state) followed by the memset."""
    mod = load_base()
    w = make_weights()
    full = {"qkv_gate": (torch.randn(2304, 8192, device=dev) * 0.02).to(torch.bfloat16), "o": w["o"],
            "pooler": w["pr"][:4096].contiguous(), "unpooler": w["un"],
            "router": torch.randn(256, 8192, device=dev) * 0.02}
    s18 = mod._np2b_v18_prepare(full)
    buf = torch.empty(64 << 20, dtype=torch.uint8, device=dev)
    ha = torch.randn(8192, 2048, device=dev, dtype=torch.bfloat16)
    hb = torch.randn(2048, 8192, device=dev, dtype=torch.bfloat16)
    hc = torch.empty(8192, 8192, device=dev, dtype=torch.bfloat16)
    for T in TS:
        for name, (N, K, od) in LAYERS.items():
            x = (torch.randn(T, K, device=dev) * 0.5).to(torch.bfloat16)
            if name == "pr":
                op = lambda x=x: torch.mm(x, w["pr"].t(), out_dtype=torch.float32)
            else:
                layer = {"un": "unpooler", "o": "o"}[name]
                op = lambda x=x, layer=layer, N=N, K=K, T=T: mod._np2b_v18_kernel_fn(
                    {"x": x, "config": {"layer": layer, "m": T, "n": N, "k": K}}, s18)
            alone = time_fn(op)
            parts = [f"alone {alone:6.2f}"]
            for mb in (8, 16, 32, 48):
                pre = lambda mb=mb: buf[: mb << 20].fill_(1)
                tp = time_fn(pre)
                tb = time_fn(lambda: (pre(), op()))
                parts.append(f"dirty{mb} {tb - tp:6.2f}")
                res.setdefault("dirty", []).append({"layer": name, "T": T, "mb": mb, "gemm": tb - tp, "alone": alone})
            pre = lambda: (torch.mm(ha, hb, out=hc), buf[: 16 << 20].fill_(1))
            tp = time_fn(pre, 20)
            tb = time_fn(lambda: (pre(), op()), 20)
            parts.append(f"heavy+dirty16 {tb - tp:6.2f}")
            print(f"{name:3s} T={T:3d} " + "  ".join(parts), flush=True)


_APW = None


def apw():
    """Tiny extension: set / clear the current stream's L2 access-policy window (captured into graph kernel nodes?)."""
    global _APW
    if _APW is None:
        src = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
int set_window(int64_t ptr, int64_t bytes, double ratio, int hit, int miss) {
  cudaStreamAttrValue v = {};
  v.accessPolicyWindow.base_ptr = (void*)ptr;
  v.accessPolicyWindow.num_bytes = (size_t)bytes;
  v.accessPolicyWindow.hitRatio = (float)ratio;
  v.accessPolicyWindow.hitProp = (cudaAccessProperty)hit;
  v.accessPolicyWindow.missProp = (cudaAccessProperty)miss;
  return (int)cudaStreamSetAttribute(at::cuda::getCurrentCUDAStream(), cudaStreamAttributeAccessPolicyWindow, &v);
}
int max_window() { int v = 0; cudaDeviceGetAttribute(&v, cudaDevAttrMaxAccessPolicyWindowSize, 0); return v; }
'''
        _APW = load_inline("glt_apw_v1", cpp_sources=src, functions=["set_window", "max_window"], with_cuda=True,
                           extra_cflags=["-O3"])
    return _APW


def cmd_stream(res):
    """Dirty-L2 probe again, with the GEMM's weight covered by a streaming access-policy window
    (hitProp cudaAccessPropertyStreaming = 1, missProp Normal = 0), set on the stream around the GEMM launch only."""
    mod = load_base()
    w = make_weights()
    full = {"qkv_gate": (torch.randn(2304, 8192, device=dev) * 0.02).to(torch.bfloat16), "o": w["o"],
            "pooler": w["pr"][:4096].contiguous(), "unpooler": w["un"],
            "router": torch.randn(256, 8192, device=dev) * 0.02}
    s18 = mod._np2b_v18_prepare(full)
    ext = apw()
    print(f"max access-policy window {ext.max_window() >> 20} MB", flush=True)
    buf = torch.empty(64 << 20, dtype=torch.uint8, device=dev)
    for T in TS:
        for name, (N, K, od) in LAYERS.items():
            x = (torch.randn(T, K, device=dev) * 0.5).to(torch.bfloat16)
            W = w[name]
            if name == "pr":
                op = lambda x=x: torch.mm(x, w["pr"].t(), out_dtype=torch.float32)
            else:
                layer = {"un": "unpooler", "o": "o"}[name]
                op = lambda x=x, layer=layer, N=N, K=K, T=T: mod._np2b_v18_kernel_fn(
                    {"x": x, "config": {"layer": layer, "m": T, "n": N, "k": K}}, s18)

            def wop(op=op, W=W, ratio=1.0):
                rc = ext.set_window(W.data_ptr(), min(W.numel() * 2, ext.max_window()), ratio, 1, 0)
                assert rc == 0, rc
                r = op()
                ext.set_window(0, 0, 0.0, 0, 0)
                return r
            parts = [f"alone {time_fn(op):6.2f} win {time_fn(wop):6.2f}"]
            for mb in (16, 32):
                pre = lambda mb=mb: buf[: mb << 20].fill_(1)
                tp = time_fn(pre)
                parts.append(f"dirty{mb} {time_fn(lambda: (pre(), op())) - tp:6.2f} win {time_fn(lambda: (pre(), wop())) - tp:6.2f}")
                # does the dirty buffer survive in L2? re-read it after the GEMM
                rd = lambda mb=mb: buf[: mb << 20].sum(dtype=torch.int32)
                parts.append(f"reread {time_fn(lambda: (pre(), op(), rd())) - tp:6.2f} / {time_fn(lambda: (pre(), wop(), rd())) - tp:6.2f}")
            print(f"{name:3s} T={T:3d} " + "  ".join(parts), flush=True)
            res.setdefault("stream", []).append({"layer": name, "T": T, "line": parts})


def cmd_hint(res, wmodes=(0, 1, 2), ops_filter=None, with_disc=True):
    """PTX cache-hint probe. writer: D MB of st.global (wmode 0 normal, 1 L2::evict_last via createpolicy, 2 evict_normal
    explicit); reader: a 75.5 MB streaming read (rmode 0 normal, 1 ld.global.nc.L1::no_allocate.L2::evict_first,
    2 createpolicy evict_first + L2::cache_hint) or the real np2c pr / un GEMM. Each time = graph(writer + op) - graph(writer)."""
    src = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
__global__ void wr(int4* p, long long n16, int mode) {
  uint64_t pol = 0;
  if (mode == 1) asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
  if (mode == 2) asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pol));
  for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n16; i += (long long)gridDim.x * blockDim.x) {
    int4 v = make_int4((int)i, 1, 2, 3);
    if (mode == 0) p[i] = v;
    else if (mode == 3) asm volatile("st.global.wt.v4.s32 [%0], {%1,%2,%3,%4};" :: "l"(p + i), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
    else if (mode == 4) asm volatile("st.global.cs.v4.s32 [%0], {%1,%2,%3,%4};" :: "l"(p + i), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
    else asm volatile("st.global.L2::cache_hint.v4.s32 [%0], {%1,%2,%3,%4}, %5;" :: "l"(p + i), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(pol) : "memory");
  }
}
__global__ void rd(const int4* p, long long n16, int* out, int mode) {
  uint64_t pol = 0;
  if (mode == 2) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  if (mode == 1) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 0.5;" : "=l"(pol));
  int a = 0;
  for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n16; i += (long long)gridDim.x * blockDim.x) {
    int4 v;
    if (mode == 0) asm volatile("ld.global.nc.v4.s32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p + i));
    else asm volatile("ld.global.nc.L2::cache_hint.v4.s32 {%0,%1,%2,%3}, [%4], %5;" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p + i), "l"(pol));
    a ^= v.x ^ v.y ^ v.z ^ v.w;
  }
  if (a == 0x7654321) out[0] = a;
}
__global__ void disc(char* p, long long n128) {
  for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n128; i += (long long)gridDim.x * blockDim.x)
    asm volatile("discard.global.L2 [%0], 128;" :: "l"(p + i * 128) : "memory");
}
void discard_(torch::Tensor b, long long bytes) {
  disc<<<132 * 4, 512, 0, at::cuda::getCurrentCUDAStream()>>>((char*)b.data_ptr(), bytes / 128);
}
void write_(torch::Tensor b, long long bytes, int mode) {
  wr<<<132 * 8, 512, 0, at::cuda::getCurrentCUDAStream()>>>((int4*)b.data_ptr(), bytes / 16, mode);
}
void read_(torch::Tensor b, long long bytes, torch::Tensor o, int mode) {
  rd<<<132 * 8, 512, 0, at::cuda::getCurrentCUDAStream()>>>((const int4*)b.data_ptr(), bytes / 16, (int*)o.data_ptr(), mode);
}
'''
    ext = load_inline("glt_hint_v3", cpp_sources="void write_(torch::Tensor, long long, int);\nvoid read_(torch::Tensor, long long, torch::Tensor, int);\nvoid discard_(torch::Tensor, long long);",
                      cuda_sources="#include <torch/extension.h>\n" + src.split("#include <torch/extension.h>", 1)[1],
                      functions=["write_", "read_", "discard_"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
    mod = load_base()
    w = make_weights()
    full = {"qkv_gate": (torch.randn(2304, 8192, device=dev) * 0.02).to(torch.bfloat16), "o": w["o"],
            "pooler": w["pr"][:4096].contiguous(), "unpooler": w["un"],
            "router": torch.randn(256, 8192, device=dev) * 0.02}
    s18 = mod._np2b_v18_prepare(full)
    buf = torch.empty(64 << 20, dtype=torch.uint8, device=dev)
    big = torch.ones(80 << 20, dtype=torch.uint8, device=dev)
    o = torch.zeros(1, dtype=torch.int32, device=dev)
    nb = 4608 * 8192 * 2
    ops = {f"read{m}": (lambda m=m: ext.read_(big, nb, o, m)) for m in (0, 1, 2)}
    for T in TS:
        x = (torch.randn(T, 8192, device=dev) * 0.5).to(torch.bfloat16)
        ops[f"pr{T}"] = lambda x=x: torch.mm(x, w["pr"].t(), out_dtype=torch.float32)
        xu = (torch.randn(T, 4096, device=dev) * 0.5).to(torch.bfloat16)
        ops[f"un{T}"] = lambda xu=xu, T=T: mod._np2b_v18_kernel_fn({"x": xu, "config": {"layer": "unpooler", "m": T, "n": 8192, "k": 4096}}, s18)
    for name, op in ops.items():
        if ops_filter and name not in ops_filter:
            continue
        parts = [f"alone {time_fn(op):6.2f}"]
        for mb in (16, 32):
            for wm in wmodes:
                pre = lambda mb=mb, wm=wm: ext.write_(buf, mb << 20, wm)
                tp = time_fn(pre)
                d = time_fn(lambda: (pre(), op())) - tp
                parts.append(f"w{wm}/{mb}MB {d:6.2f} (writer {tp:5.2f})")
                res.setdefault("hint", []).append({"op": name, "mb": mb, "wmode": wm, "us": d})
            if not with_disc:
                continue
            # orchestrator arm (CLAIMED idea): writer, then discard.global.L2 over the same bytes, then the op
            pre = lambda mb=mb: ext.write_(buf, mb << 20, 0)
            prd = lambda mb=mb: (ext.write_(buf, mb << 20, 0), ext.discard_(buf, mb << 20))
            tp, tpd = time_fn(pre), time_fn(prd)
            d = time_fn(lambda: (prd(), op())) - tpd
            parts.append(f"disc/{mb}MB {d:6.2f} (discard pass {tpd - tp:5.2f})")
            res.setdefault("hint", []).append({"op": name, "mb": mb, "wmode": "discard", "us": d, "disc_cost": tpd - tp})
        print(f"{name:7s} " + "  ".join(parts), flush=True)


_APW2 = None


def apw2():
    """Access-policy window on captured kernel nodes: tag_last() sets it on the kernel nodes the capturing stream's
    last launch added (cudaStreamGetCaptureInfo deps); peek_last() reports the window those nodes already carry."""
    global _APW2
    if _APW2 is None:
        src = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
static cudaAccessPolicyWindow mk(int64_t ptr, int64_t bytes, double ratio, int hit, int miss) {
  cudaAccessPolicyWindow w = {};
  w.base_ptr = (void*)ptr; w.num_bytes = (size_t)bytes; w.hitRatio = (float)ratio;
  w.hitProp = (cudaAccessProperty)hit; w.missProp = (cudaAccessProperty)miss;
  return w;
}
int set_window(int64_t ptr, int64_t bytes, double ratio, int hit, int miss) {
  cudaStreamAttrValue v = {};
  v.accessPolicyWindow = mk(ptr, bytes, ratio, hit, miss);
  return (int)cudaStreamSetAttribute(at::cuda::getCurrentCUDAStream(), cudaStreamAttributeAccessPolicyWindow, &v);
}
// returns: number of kernel nodes tagged (>= 0), or -(error) ; peek=1 only reads
int64_t tag_last(int64_t ptr, int64_t bytes, double ratio, int hit, int miss, int peek) {
  cudaStreamCaptureStatus st; unsigned long long id; cudaGraph_t g; const cudaGraphNode_t* deps = nullptr;
  const cudaGraphEdgeData* ed = nullptr; size_t n = 0;
  cudaError_t e = cudaStreamGetCaptureInfo(at::cuda::getCurrentCUDAStream(), &st, &id, &g, &deps, &ed, &n);
  if (e != cudaSuccess) return -1000 - (int)e;
  if (st != cudaStreamCaptureStatusActive) return -1;
  int64_t tagged = 0, had = 0;
  for (size_t i = 0; i < n; ++i) {
    cudaGraphNodeType t; cudaGraphNodeGetType(deps[i], &t);
    if (t != cudaGraphNodeTypeKernel) continue;
    cudaLaunchAttributeValue v = {};
    cudaGraphKernelNodeGetAttribute(deps[i], cudaLaunchAttributeAccessPolicyWindow, &v);
    if (v.accessPolicyWindow.num_bytes) had++;
    if (peek) continue;
    v.accessPolicyWindow = mk(ptr, bytes, ratio, hit, miss);
    cudaError_t r = cudaGraphKernelNodeSetAttribute(deps[i], cudaLaunchAttributeAccessPolicyWindow, &v);
    if (r != cudaSuccess) return -2000 - (int)r;
    tagged++;
  }
  return tagged * 1000 + had;
}
'''
        _APW2 = load_inline("glt_apw2_v1", cpp_sources=src, functions=["set_window", "tag_last"], with_cuda=True,
                            extra_cflags=["-O3"])
    return _APW2


def cmd_bfp(res):
    """bf16_proj's own m > 32 routes (evict_first weight TMA): wide / gemm / gq vs cuBLAS, alone and after a 16 / 32 MB
    dirty memset (graph(memset + op) - graph(memset)). pooler (4096 rows) and unpooler; router separately."""
    mod = load_base()
    w = make_weights()
    w5 = {"qkv_gate": (torch.randn(2304, 8192, device=dev) * 0.02).to(torch.bfloat16), "o": w["o"],
          "pooler": w["pr"][:4096].contiguous(), "unpooler": w["un"],
          "router": torch.randn(256, 8192, device=dev) * 0.02}
    t0 = time.time()
    st = mod.bfp_prepare(w5)
    print(f"bfp prepare {time.time() - t0:.1f}s disabled {sorted(st.get('disabled', ()))[:20]}", flush=True)
    buf = torch.empty(64 << 20, dtype=torch.uint8, device=dev)
    for T in TS:
        for layer in ("pooler", "unpooler", "router"):
            W = w5[layer]
            N, K = W.shape
            x = (torch.randn(T, K, device=dev) * 0.5).to(torch.bfloat16)
            ref = x.double() @ W.double().t()
            for route in ("torch", "wide", "gemm", "gq"):
                op = lambda route=route, x=x: mod.bfp__run((route,), x, layer, T, N, K, st)
                try:
                    out = op()
                    torch.cuda.synchronize()
                    rel = float((out.double() - ref).norm() / ref.norm())
                except Exception as ex:  # noqa: BLE001
                    print(f"  {layer} T={T} {route}: {repr(ex)[:100]}", flush=True)
                    continue
                parts = [f"alone {time_fn(op):6.2f}"]
                for mb in (16, 32):
                    pre = lambda mb=mb: buf[: mb << 20].fill_(1)
                    tp = time_fn(pre)
                    parts.append(f"dirty{mb} {time_fn(lambda: (pre(), op())) - tp:6.2f}")
                print(f"{layer:8s} T={T:3d} {route:5s} rel {rel:.1e}  " + "  ".join(parts), flush=True)
                res.setdefault("bfp", []).append({"layer": layer, "T": T, "route": route, "rel": rel, "parts": parts})


def cmd_wt(res):
    """Writer cache operators: 0 default (.wb), 1 evict_last hint, 3 st.global.wt (write-through), 4 .cs (streaming).
    Prints the writer's own time and the GEMM's added time after it (graph(writer + op) - graph(writer))."""
    cmd_hint(res, wmodes=(0, 1, 3, 4), ops_filter=("pr128", "pr256", "un128", "un256", "read2"), with_disc=False)


def cmd_window(res):
    """Does an access-policy window (hitProp Streaming = 1) on the cuBLAS / v18 node keep dirty lines alive?
    arms: plain; stream attribute (peek whether the node got it); node attribute set during capture; eager stream attr."""
    mod = load_base()
    w = make_weights()
    full = {"qkv_gate": (torch.randn(2304, 8192, device=dev) * 0.02).to(torch.bfloat16), "o": w["o"],
            "pooler": w["pr"][:4096].contiguous(), "unpooler": w["un"],
            "router": torch.randn(256, 8192, device=dev) * 0.02}
    s18 = mod._np2b_v18_prepare(full)
    ext = apw2()
    buf = torch.empty(64 << 20, dtype=torch.uint8, device=dev)
    for T in TS:
        for name in ("pr", "un"):
            N, K, od = LAYERS[name]
            x = (torch.randn(T, K, device=dev) * 0.5).to(torch.bfloat16)
            W = w[name]
            nb = W.numel() * 2
            if name == "pr":
                op = lambda x=x: torch.mm(x, w["pr"].t(), out_dtype=torch.float32)
            else:
                op = lambda x=x, T=T: mod._np2b_v18_kernel_fn({"x": x, "config": {"layer": "unpooler", "m": T, "n": 8192, "k": 4096}}, s18)
            info = {}

            def sop(op=op, W=W, nb=nb):
                ext.set_window(W.data_ptr(), nb, 1.0, 1, 0)
                r = op()
                if torch.cuda.is_current_stream_capturing():
                    info["stream_attr_in_node"] = ext.tag_last(0, 0, 0.0, 0, 0, 1)
                ext.set_window(0, 0, 0.0, 0, 0)
                return r

            def nop(op=op, W=W, nb=nb, hit=1, ratio=1.0):
                r = op()
                if torch.cuda.is_current_stream_capturing():
                    info[f"tag{hit}"] = ext.tag_last(W.data_ptr(), nb, ratio, hit, 0, 0)
                return r
            parts = []
            for mb in (0, 16, 32):
                pre = lambda mb=mb: buf[: max(mb, 1) << 20].fill_(1) if mb else None
                tp = time_fn(pre) if mb else 0.0
                a = time_fn(lambda: (pre(), op())) - tp
                b = time_fn(lambda: (pre(), sop())) - tp
                c = time_fn(lambda: (pre(), nop())) - tp
                d = time_fn(lambda: (pre(), nop(hit=0, ratio=1.0))) - tp   # Normal property: control for the tagging itself
                parts.append(f"d{mb}: plain {a:6.2f} streamattr {b:6.2f} nodeattr {c:6.2f} nodeNormal {d:6.2f}")
            # eager, event-timed around the op only (no graph)
            ev = []
            for arm in ("plain", "streamattr"):
                ts = []
                for _ in range(30):
                    torch.sum(_flush, dim=0, out=_sink)
                    buf[: 16 << 20].fill_(1)
                    a0, b0 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    if arm == "streamattr":
                        ext.set_window(W.data_ptr(), nb, 1.0, 1, 0)
                    a0.record(); op(); b0.record()
                    ext.set_window(0, 0, 0.0, 0, 0)
                    torch.cuda.synchronize()
                    ts.append(a0.elapsed_time(b0) * 1e3)
                ev.append(f"{arm} {statistics.median(ts):6.2f}")
            print(f"{name} T={T} {info}\n   " + "\n   ".join(parts) + "\n   eager d16: " + "  ".join(ev), flush=True)
            res.setdefault("window", []).append({"layer": name, "T": T, "info": info, "parts": parts, "eager": ev})


def cmd_ncuops(res):
    """Each np2c path once per (layer, T), eager, between cudaProfilerStart / Stop (for ncu --profile-from-start off)."""
    mod = load_base()
    w = make_weights()
    full = {"qkv_gate": (torch.randn(2304, 8192, device=dev) * 0.02).to(torch.bfloat16), "o": w["o"],
            "pooler": w["pr"][:4096].contiguous(), "unpooler": w["un"],
            "router": torch.randn(256, 8192, device=dev) * 0.02}
    s18 = mod._np2b_v18_prepare(full)
    ops = []
    for T in TS:
        for name, (N, K, od) in LAYERS.items():
            x = (torch.randn(T, K, device=dev) * 0.5).to(torch.bfloat16)
            if name == "pr":
                ops.append((name, T, lambda x=x, name=name: torch.mm(x, w[name].t(), out_dtype=torch.float32)))
            else:
                layer = {"un": "unpooler", "o": "o"}[name]
                ops.append((name, T, lambda x=x, layer=layer, N=N, K=K, T=T: mod._np2b_v18_kernel_fn(
                    {"x": x, "config": {"layer": layer, "m": T, "n": N, "k": K}}, s18)))
    for _, _, fn in ops:
        fn()
    torch.cuda.synchronize()
    torch.cuda.profiler.start()
    for name, T, fn in ops:
        torch.cuda.nvtx.range_push(f"{name}_T{T}")
        fn()
        torch.cuda.synchronize()
        torch.cuda.nvtx.range_pop()
    torch.cuda.profiler.stop()
    print("NCUOPS order: " + " ".join(f"{n}_T{t}" for n, t, _ in ops), flush=True)


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    tag = os.environ.get("GLT_TAG", which)
    res = {"which": which, "reps": REPS, "device": torch.cuda.get_device_name()}
    os.makedirs(OUT, exist_ok=True)
    if which in ("peak", "all"):
        cmd_peak(res)
    if which in ("base", "all"):
        cmd_base(res)
    if which in ("sweep", "all"):
        cmd_sweep(res)
    if which == "bfp":
        cmd_bfp(res)
    if which == "wt":
        cmd_wt(res)
    if which == "window":
        cmd_window(res)
    if which == "hint":
        cmd_hint(res)
    if which == "stream":
        cmd_stream(res)
    if which == "dirty":
        cmd_dirty(res)
    if which == "ncuops":
        cmd_ncuops(res)
    with open(os.path.join(OUT, f"measure_{tag}.json"), "w") as f:
        json.dump(res, f, indent=1)
    print("MEASURE DONE", flush=True)


if __name__ == "__main__":
    main()
