#!/usr/bin/env python3
"""decode_layer research test T2 (dev/research/hypotheses_decode_layer.md section 7): the CHAIN TAX, measured once.

A weights-only model of the decode-1 sliding layer (d1s, T = 1): seven dependent GEMV stages that stream the layer's
weight bytes in order, each reading the previous stage's output (BF16 weights, FP32 accumulation, BF16 out):

    qkv 37.7 MB -> "attention" 0.5 MB (16 CTAs, latency-bound) -> o 16.8 -> pooler 67.1 -> 2 experts' W13 37.7
    -> W2 18.9 -> unpooler slice 8.4            (187 MB; ideal at 4.3 TB/s = 43.5 us; judge d1s now ~86 us)

Variants (same GEMV code and reduction order in all of them, so the outputs are bit-identical):
  plain   (a) seven kernels, plain CUDA graph
  pdl     (b) seven kernels with programmatic dependent launch: every kernel triggers its dependents at once and
              reads the predecessor's output only after griddepcontrol.wait (asm volatile ld.global.cg)
  pre32   (c) (b) + deep pre-stage: each CTA cp.async's the first 32 KB of its weight slice into shared memory
              BEFORE griddepcontrol.wait (weights do not depend on the predecessor), then streams the rest
  pre64   (c) the same with 64 KB
  mega    (d) one persistent kernel (grid = co-resident CTAs), grid barrier between stages (memset-reset counter),
              the next stage's first 64 KB pre-staged before the barrier wait
  iso         each stage alone in its own graph (cold L2): sum_iso = what the chain would cost with no tax at all
Timing like the judge: CUDA graph replay, 512 MB read flush before every replay, event time, median of --reps,
variants interleaved per repetition; every number has the time of a one-tiny-kernel graph subtracted.

Decision rules (research doc, T2): H3 (deep PDL pre-staging pays) CONFIRM if best(pre) - pdl <= -6 us, REFUTE if
> -2 us; H7 (persistent megakernel worth building) BUILD if mega <= 60 us AND best(pre) - mega >= 10 us, REFUTE if
mega >= 70 us or |best(pre) - mega| < 5 us; UNCLEAR otherwise. pdl_saving = plain - pdl; tax = plain - sum_iso.

Correctness: every variant's outputs (all seven stages) must be bitwise equal to plain's, and the last stage within
1e-2 relative error of a torch FP32 chain (BF16 rounding per stage). Any mismatch -> METRIC check=FAIL, exit 1.

Kernel rules from our lessons: predecessor outputs only after griddepcontrol.wait with non-hoistable loads (asm
volatile ld.global.cg, no const __restrict__); cp.async.wait_all + __syncthreads before reading staged shared memory.
Locally (any sm_90+ GPU, e.g. the 5070 Ti) it runs as a plumbing / correctness test; numbers only mean something on
the H200. usage: python chain_tax.py [--reps 30] [--pre 32,64] [--no-mega] [--quick]
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time

import torch

CUDA_SRC = r"""
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace ct {
constexpr int THREADS = 256;
constexpr int U = 8;           // 16-byte loads in flight per lane
constexpr int XMAX = 8192;     // max K (bf16 elements) of the staged x vector
constexpr int MAXST = 8;

struct Stage {
  const __nv_bfloat16* W;      // [N, K] row-major
  const __nv_bfloat16* x;      // predecessor output (or the layer input), xN elements, read cyclically
  __nv_bfloat16* y;            // [N]
  int N, K, xN, grid, rpc;     // rows per CTA
  float scale;
};
struct Chain {
  Stage s[MAXST];
  int n;
  int pre;                     // bytes of each CTA's weight slice staged before the dependency wait
  unsigned int* bar;           // megakernel grid barrier (zeroed by a memset node before the launch)
  int G;                       // megakernel grid
};

__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }

__device__ __forceinline__ uint4 ldg_nc(const void* p) {   // weights only (never a predecessor output)
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
__device__ __forceinline__ uint4 ldg_cg(const void* p) {   // predecessor outputs: L2-coherent, not hoistable
  uint4 r;
  asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p) : "memory");
  return r;
}
__device__ __forceinline__ void cp_async16(void* s, const void* g) {
  unsigned sa = (unsigned)__cvta_generic_to_shared(s);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sa), "l"(g) : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
__device__ __forceinline__ void cp_async_wait_all() { asm volatile("cp.async.wait_all;" ::: "memory"); }

__device__ __forceinline__ float dot8(uint4 w, uint4 x) {
  const __nv_bfloat162* a = reinterpret_cast<const __nv_bfloat162*>(&w);
  const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&x);
  float acc = 0.f;
#pragma unroll
  for (int i = 0; i < 4; i++) {
    float2 fa = __bfloat1622float2(a[i]);
    float2 fb = __bfloat1622float2(b[i]);
    acc = fmaf(fa.x, fb.x, acc);
    acc = fmaf(fa.y, fb.y, acc);
  }
  return acc;
}

// issue the pre-stage copies of this CTA's slice (all threads; one commit group)
__device__ __forceinline__ int prestage(const Stage& st, int cta, unsigned char* spre, int pre_bytes) {
  if (pre_bytes <= 0 || cta >= st.grid) return 0;
  const int r0 = cta * st.rpc, r1 = min(r0 + st.rpc, st.N);
  if (r1 <= r0) return 0;
  const long long slice = (long long)(r1 - r0) * st.K * 2;
  const int pre = (int)(min((long long)pre_bytes, slice) & ~15LL);
  const unsigned char* g = reinterpret_cast<const unsigned char*>(st.W + (size_t)r0 * st.K);
  for (int off = threadIdx.x * 16; off < pre; off += THREADS * 16) cp_async16(spre + off, g + off);
  cp_async_commit();
  return pre;
}

// x (predecessor output, cyclic) -> shared memory; must run after the dependency wait
__device__ __forceinline__ void stage_x(const Stage& st, __nv_bfloat16* xs) {
  for (int i = threadIdx.x * 8; i < st.K; i += THREADS * 8) {
    const int src = i % st.xN;  // xN is a multiple of 8
    *reinterpret_cast<uint4*>(xs + i) = ldg_cg(st.x + src);
  }
}

// GEMV rows of this CTA: LPR lanes per row (16 or 32), U independent 16-byte loads in flight per lane
__device__ __forceinline__ void compute(const Stage& st, int cta, const __nv_bfloat16* xs,
                                        const unsigned char* spre, int pre) {
  const int r0 = cta * st.rpc, r1 = min(r0 + st.rpc, st.N);
  const int nch = st.K / 8;
  const int LPR = (nch / U >= 32) ? 32 : 16;
  const int RPW = 32 / LPR;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = THREADS / 32;
  const int sub = lane / LPR, sl = lane % LPR;
  for (int rb = r0 + warp * RPW; rb < r1; rb += nw * RPW) {
    const int r = rb + sub;
    const bool valid = r < r1;
    const unsigned char* wrow = reinterpret_cast<const unsigned char*>(st.W + (size_t)(valid ? r : r0) * st.K);
    const long long rowoff = (long long)((valid ? r : r0) - r0) * st.K * 2;
    float acc = 0.f;
    for (int c0 = sl; c0 < nch; c0 += LPR * U) {
      uint4 w[U];
#pragma unroll
      for (int u = 0; u < U; u++) {
        const int c = c0 + u * LPR;
        w[u] = make_uint4(0, 0, 0, 0);
        if (valid && c < nch) {
          const long long boff = rowoff + (long long)c * 16;
          w[u] = (boff + 16 <= pre) ? *reinterpret_cast<const uint4*>(spre + boff) : ldg_nc(wrow + (size_t)c * 16);
        }
      }
#pragma unroll
      for (int u = 0; u < U; u++) {
        const int c = c0 + u * LPR;
        if (valid && c < nch) acc += dot8(w[u], *reinterpret_cast<const uint4*>(xs + c * 8));
      }
    }
    for (int o = LPR / 2; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (valid && sl == 0) st.y[r] = __float2bfloat16(acc * st.scale);
  }
}

// MODE 0 plain, 1 PDL, 2 PDL + pre-stage
template <int MODE>
__global__ void __launch_bounds__(THREADS) stage_kernel(Stage st, int pre_bytes) {
  extern __shared__ __align__(16) unsigned char smem[];
  __nv_bfloat16* xs = reinterpret_cast<__nv_bfloat16*>(smem);
  unsigned char* spre = smem + XMAX * 2;
  if (MODE >= 1) pdl_trigger();
  int pre = 0;
  if (MODE == 2) pre = prestage(st, blockIdx.x, spre, pre_bytes);
  if (MODE >= 1) pdl_wait();
  stage_x(st, xs);
  if (MODE == 2) cp_async_wait_all();
  __syncthreads();
  compute(st, blockIdx.x, xs, spre, pre);
}

__global__ void __launch_bounds__(THREADS) mega_kernel(Chain ch) {
  extern __shared__ __align__(16) unsigned char smem[];
  __nv_bfloat16* xs = reinterpret_cast<__nv_bfloat16*>(smem);
  unsigned char* spre = smem + XMAX * 2;
  for (int s = 0; s < ch.n; s++) {
    const Stage& st = ch.s[s];
    const int pre = prestage(st, blockIdx.x, spre, ch.pre);      // weights: independent of stage s-1
    if (s > 0) {
      if (threadIdx.x == 0) {
        const unsigned target = (unsigned)s * (unsigned)ch.G;
        unsigned v;
        while (true) {
          asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(ch.bar) : "memory");
          if (v >= target) break;
          __nanosleep(32);
        }
      }
      __syncthreads();
    }
    if (blockIdx.x < st.grid) stage_x(st, xs);
    cp_async_wait_all();
    __syncthreads();
    if (blockIdx.x < st.grid) compute(st, blockIdx.x, xs, spre, pre);
    __syncthreads();                       // all reads of xs / spre done before the next stage overwrites them
    if (threadIdx.x == 0) {
      __threadfence();
      atomicAdd(ch.bar, 1u);
    }
  }
}
}  // namespace ct

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <vector>

static int smem_bytes(int pre) { return ct::XMAX * 2 + pre; }

template <int MODE>
static void launch_stage(const ct::Stage& st, int pre, bool pdl, cudaStream_t stream) {
  const int smem = smem_bytes(MODE == 2 ? pre : 0);
  C10_CUDA_CHECK(cudaFuncSetAttribute(ct::stage_kernel<MODE>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(st.grid);
  cfg.blockDim = dim3(ct::THREADS);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = pdl ? 1 : 0;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, ct::stage_kernel<MODE>, st, pre));
}

static ct::Chain make_chain(std::vector<torch::Tensor> W, std::vector<torch::Tensor> Y, torch::Tensor x0,
                            std::vector<int64_t> grids, int64_t pre) {
  TORCH_CHECK(W.size() == Y.size() && W.size() == grids.size() && W.size() <= ct::MAXST, "chain: sizes");
  ct::Chain ch = {};
  ch.n = (int)W.size();
  ch.pre = (int)pre;
  for (int i = 0; i < ch.n; i++) {
    ct::Stage& st = ch.s[i];
    st.W = reinterpret_cast<const __nv_bfloat16*>(W[i].data_ptr<at::BFloat16>());
    const torch::Tensor& xin = i == 0 ? x0 : Y[i - 1];
    st.x = reinterpret_cast<const __nv_bfloat16*>(xin.data_ptr<at::BFloat16>());
    st.y = reinterpret_cast<__nv_bfloat16*>(Y[i].data_ptr<at::BFloat16>());
    st.N = (int)W[i].size(0);
    st.K = (int)W[i].size(1);
    st.xN = (int)xin.numel();
    TORCH_CHECK(st.K % 8 == 0 && st.K <= ct::XMAX && st.xN % 8 == 0, "chain: K / xN");
    st.grid = (int)grids[i];
    st.rpc = (st.N + st.grid - 1) / st.grid;
    st.scale = 1.0f / sqrtf((float)st.K);
  }
  return ch;
}

// mode 0 plain, 1 PDL, 2 PDL + pre-stage (pre bytes), 3 megakernel (bar = int32 counter, G = grid)
void chain(std::vector<torch::Tensor> W, std::vector<torch::Tensor> Y, torch::Tensor x0, std::vector<int64_t> grids,
           int64_t mode, int64_t pre, torch::Tensor bar, int64_t G) {
  ct::Chain ch = make_chain(W, Y, x0, grids, pre);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  if (mode == 3) {
    ch.bar = reinterpret_cast<unsigned int*>(bar.data_ptr<int>());
    ch.G = (int)G;
    for (int i = 0; i < ch.n; i++) TORCH_CHECK(ch.s[i].grid <= ch.G, "mega: stage grid > G");
    C10_CUDA_CHECK(cudaMemsetAsync(ch.bar, 0, sizeof(unsigned int), stream));
    const int smem = smem_bytes((int)pre);
    C10_CUDA_CHECK(cudaFuncSetAttribute(ct::mega_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    ct::mega_kernel<<<ch.G, ct::THREADS, smem, stream>>>(ch);
    C10_CUDA_CHECK(cudaGetLastError());
    return;
  }
  for (int i = 0; i < ch.n; i++) {
    if (mode == 0) launch_stage<0>(ch.s[i], 0, false, stream);
    else if (mode == 1) launch_stage<1>(ch.s[i], 0, i > 0, stream);
    else launch_stage<2>(ch.s[i], (int)pre, i > 0, stream);
  }
}

int64_t mega_ctas_per_sm(int64_t pre) {
  int n = 0;
  const int smem = smem_bytes((int)pre);
  C10_CUDA_CHECK(cudaFuncSetAttribute(ct::mega_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, ct::mega_kernel, ct::THREADS, smem));
  return n;
}
"""

CPP_SRC = r"""
#include <torch/extension.h>
#include <vector>
void chain(std::vector<torch::Tensor> W, std::vector<torch::Tensor> Y, torch::Tensor x0, std::vector<int64_t> grids,
           int64_t mode, int64_t pre, torch::Tensor bar, int64_t G);
int64_t mega_ctas_per_sm(int64_t pre);
"""

# (name, N, K, grid kind): bytes = N * K * 2; "attn" = latency-bound (16 CTAs), the rest use G CTAs
STAGES = [("qkv", 2304, 8192, "G"), ("attn", 256, 1024, 16), ("o", 8192, 1024, "G"), ("pooler", 4096, 8192, "G"),
          ("w13x2", 4608, 4096, "G"), ("w2x2", 2304, 4096, "G"), ("unp_slice", 1024, 4096, "G")]


def build():
    from torch.utils.cpp_extension import load_inline
    maj, mnr = torch.cuda.get_device_capability()
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", f"{maj}.{mnr}")
    t0 = time.time()
    mod = load_inline(name=f"okc_chain_tax_sm{maj}{mnr}", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC,
                      functions=["chain", "mega_ctas_per_sm"], extra_cuda_cflags=["-O3", "--use_fast_math"],
                      verbose=False)
    print(f"[chain_tax] build {time.time() - t0:.1f}s (sm_{maj}{mnr})", flush=True)
    return mod


def graph_of(fn):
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
    return g


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--pre", default="32,64", help="pre-stage sizes in KB for the PDL variant")
    ap.add_argument("--mega-pre", type=int, default=64, help="megakernel pre-stage KB")
    ap.add_argument("--no-mega", action="store_true")
    ap.add_argument("--quick", action="store_true", help="5 reps (plumbing test)")
    ap.add_argument("--flush-mb", type=int, default=512)
    ap.add_argument("--shrink", type=int, default=1, help="divide every stage's N by this (sanitizer runs)")
    ap.add_argument("--check-only", action="store_true", help="correctness part only (compute-sanitizer)")
    a = ap.parse_args()
    if not torch.cuda.is_available():
        print("METRIC status=no_gpu")
        return 3
    maj, _ = torch.cuda.get_device_capability()
    if maj < 9:
        print("METRIC status=needs_sm90 (griddepcontrol)")
        return 3
    reps = 5 if a.quick else a.reps
    props = torch.cuda.get_device_properties(0)
    sms = props.multi_processor_count
    mod = build()
    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(1234)
    pres = [int(p) * 1024 for p in a.pre.split(",") if p.strip()]
    mega_pre = a.mega_pre * 1024
    per_sm = int(mod.mega_ctas_per_sm(mega_pre))
    G = min(2, per_sm) * sms
    print(f"[chain_tax] {props.name}: {sms} SMs, megakernel {per_sm} CTA/SM at {a.mega_pre} KB -> G={G}", flush=True)
    W, Y, grids, nbytes = [], [], [], 0
    for name, n, k, gk in STAGES:
        n = max(8, n // a.shrink)
        W.append(torch.randn((n, k), generator=gen, device=dev).to(torch.bfloat16))
        Y.append(torch.empty(n, dtype=torch.bfloat16, device=dev))
        grids.append(G if gk == "G" else int(gk))
        nbytes += n * k * 2
    x0 = torch.randn(8192, generator=gen, device=dev).to(torch.bfloat16)
    bar = torch.zeros(1, dtype=torch.int32, device=dev)
    flush = torch.empty(a.flush_mb * 2**20 // 4, dtype=torch.float32, device=dev).fill_(1.0)
    tiny = torch.zeros(1, device=dev)

    def run(mode, pre=0, idx=None):
        ws = W if idx is None else [W[idx]]
        ys = Y if idx is None else [Y[idx]]
        gs = grids if idx is None else [grids[idx]]
        xin = x0 if idx is None or idx == 0 else Y[idx - 1]
        mod.chain(ws, ys, xin, gs, mode, pre, bar, G)

    variants = {"plain": lambda: run(0), "pdl": lambda: run(1)}
    for p in pres:
        variants[f"pre{p // 1024}"] = (lambda p=p: run(2, p))
    if not a.no_mega:
        variants["mega"] = lambda: run(3, mega_pre)

    # ---- correctness: torch FP32 chain (BF16 rounding per stage) and bitwise agreement across variants
    ref = []
    xin = x0.float()
    for w in W:
        k = w.shape[1]
        xx = xin.repeat((k + xin.numel() - 1) // xin.numel())[:k]
        y = ((w.float() @ xx) * (1.0 / k ** 0.5)).to(torch.bfloat16)
        ref.append(y)
        xin = y.float()
    outs = {}
    ok = True
    for vname, fn in variants.items():
        for y in Y:
            y.fill_(float("nan"))
        fn()
        torch.cuda.synchronize()
        outs[vname] = [y.clone() for y in Y]
    for vname, ys in outs.items():
        same = all(torch.equal(u.view(torch.int16), v.view(torch.int16)) for u, v in zip(ys, outs["plain"]))
        last = ys[-1].float()
        err = float((last - ref[-1].float()).norm() / ref[-1].float().norm().clamp_min(1e-30))
        finite = bool(torch.isfinite(last).all())
        print(f"[chain_tax] check {vname}: bitwise_vs_plain={same} rel_err_vs_torch={err:.2e} finite={finite}",
              flush=True)
        ok = ok and same and finite and err < 1e-2
    if a.check_only:
        print(f"METRIC check={'ok' if ok else 'FAIL'}", flush=True)
        return 0 if ok else 1

    # ---- timing (graphs captured once; outputs are re-written every replay)
    graphs = {v: graph_of(fn) for v, fn in variants.items()}
    for i in range(len(STAGES)):
        graphs[f"iso_{STAGES[i][0]}"] = graph_of(lambda i=i: run(0, 0, i))
    graphs["_tiny"] = graph_of(lambda: tiny.add_(1.0))
    times = {k: [] for k in graphs}
    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    keys = list(graphs)
    for r in range(reps + 2):
        order = keys if r % 2 == 0 else keys[::-1]
        for k in order:
            flush.sum()  # read flush: cold L2 like the judge
            ev0.record()
            graphs[k].replay()
            ev1.record()
            ev1.synchronize()
            if r >= 2:
                times[k].append(ev0.elapsed_time(ev1) * 1e3)
    med = {k: statistics.median(v) for k, v in times.items()}
    base = med.pop("_tiny")
    net = {k: max(0.0, v - base) for k, v in med.items()}
    sum_iso = sum(v for k, v in net.items() if k.startswith("iso_"))
    ideal = nbytes / 4.3e12 * 1e6
    for k in variants:
        print(f"CT {k:<6} {net[k]:8.2f} us  (raw {med[k]:.2f}; {nbytes / 1e6 / max(net[k], 1e-3):.2f} TB/s)", flush=True)
    for k, v in net.items():
        if k.startswith("iso_"):
            print(f"CT {k:<16} {v:8.2f} us", flush=True)
    print(f"CT tiny-graph {base:.2f} us subtracted; bytes {nbytes / 1e6:.1f} MB; ideal@4.3TB/s {ideal:.1f} us; "
          f"sum_iso {sum_iso:.2f} us", flush=True)

    plain, pdl = net["plain"], net["pdl"]
    best_pre = min((net[f"pre{p // 1024}"] for p in pres), default=None)
    mega = net.get("mega")
    h3 = "n/a"
    if best_pre is not None:
        d = best_pre - pdl
        h3 = "CONFIRM" if d <= -6 else ("REFUTE" if d > -2 else "UNCLEAR")
    h7 = "n/a"
    if mega is not None and best_pre is not None:
        if mega <= 60 and best_pre - mega >= 10:
            h7 = "BUILD"
        elif mega >= 70 or abs(best_pre - mega) < 5:
            h7 = "REFUTE"
        else:
            h7 = "UNCLEAR"
    m = {"ct_plain": round(plain, 2), "ct_pdl": round(pdl, 2), "ct_sum_iso": round(sum_iso, 2),
         "ct_ideal": round(ideal, 2), "ct_tax": round(plain - sum_iso, 2), "ct_pdl_saving": round(plain - pdl, 2),
         "ct_G": G, "ct_reps": reps}
    for p in pres:
        m[f"ct_pre{p // 1024}"] = round(net[f"pre{p // 1024}"], 2)
    if best_pre is not None:
        m["ct_pre_gain"] = round(pdl - best_pre, 2)
    if mega is not None:
        m["ct_mega"] = round(mega, 2)
        if best_pre is not None:
            m["ct_mega_gain"] = round(best_pre - mega, 2)
    m["h3"], m["h7"], m["check"] = h3, h7, "ok" if ok else "FAIL"
    print("METRIC " + " ".join(f"{k}={v}" for k, v in m.items()), flush=True)
    print("METRICS_JSON " + json.dumps({"ct_iso": {k[4:]: round(v, 2) for k, v in net.items() if k.startswith("iso_")}}))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
