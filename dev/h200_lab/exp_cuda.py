"""Probes via one load_inline extension (nvcc): (e) cluster co-residency + DSMEM reduction cost, and (d') DRAM
read bandwidth from CUDA with explicit vector width / unroll / __ldg.

cluster_occ: cudaOccupancyMaxActiveClusters(S, smem, threads) -> how many S-CTA clusters fit at once (x S = CTAs).
dsmem: per iteration of [fill local smem; cluster.sync; reduce-scatter N floats across the S ranks via DSMEM;
cluster.sync]; ns/iter from the slope between two in-kernel iteration counts (eager events, warm; smem only).
dram_cuda: grid-stride __ldg reads of 256 MB, vector V bytes x unroll U per thread, cold L2, CUPTI kernel time.
"""
import os
import time

import torch

import labutil as LU

_EXT = {}

CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cooperative_groups.h>
namespace cg = cooperative_groups;

__global__ void k_dummy(float* out) {
  extern __shared__ float sm[];
  if (out != nullptr && threadIdx.x == 0) out[blockIdx.x] = sm[0];
}

int64_t occ_clusters(int64_t S, int64_t smem, int64_t threads) {
  cudaError_t e = cudaFuncSetAttribute(k_dummy, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  if (e != cudaSuccess) { cudaGetLastError(); return -1000 - (int64_t)e; }
  e = cudaFuncSetAttribute(k_dummy, cudaFuncAttributeNonPortableClusterSizeAllowed, S > 8 ? 1 : 0);
  if (e != cudaSuccess) { cudaGetLastError(); return -2000 - (int64_t)e; }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)S, 1, 1);
  cfg.blockDim = dim3((unsigned)threads, 1, 1);
  cfg.dynamicSmemBytes = (size_t)smem;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = (unsigned)S; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  int n = -1;
  e = cudaOccupancyMaxActiveClusters(&n, (void*)k_dummy, &cfg);
  if (e != cudaSuccess) { cudaGetLastError(); return -3000 - (int64_t)e; }
  return n;
}

// MODE 0: fill + 2x cluster.sync per iter. MODE 1: + reduce-scatter of N floats (float4) across the S ranks via
// DSMEM, S compile-time, 4 independent float4 per thread per step (S*4 remote loads in flight per thread).
template <int MODE, int S>
__global__ void k_dsmem(float* out, int N, int iters) {
  extern __shared__ float4 sm4[];
  cg::cluster_group cl = cg::this_cluster();
  const unsigned rank = cl.block_rank();
  const int N4 = N / 4;
  float acc = 0.f;
  for (int it = 0; it < iters; ++it) {
    for (int i = threadIdx.x; i < N4; i += blockDim.x) sm4[i] = make_float4(i, it, rank, 1.f);
    cl.sync();
    if (MODE == 1) {
      const int per = N4 / S;
      const int base = (int)rank * per;
      const float4* rp[S];
#pragma unroll
      for (int r = 0; r < S; ++r) rp[r] = cl.map_shared_rank(sm4, (unsigned)r);
      for (int i0 = threadIdx.x; i0 < per; i0 += 4 * blockDim.x) {
        float4 v[4][S];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int i = i0 + j * blockDim.x;
#pragma unroll
          for (int r = 0; r < S; ++r) v[j][r] = (i < per) ? rp[r][base + i] : make_float4(0.f, 0.f, 0.f, 0.f);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
          for (int r = 0; r < S; ++r) acc += v[j][r].x + v[j][r].y + v[j][r].z + v[j][r].w;
      }
    }
    cl.sync();
  }
  if (out != nullptr) out[blockIdx.x * blockDim.x + threadIdx.x] = acc;
}

template <int MODE, int S>
static cudaError_t dsmem_go(cudaLaunchConfig_t* cfg, float* o, int n, int it, size_t smem) {
  cudaError_t e = cudaFuncSetAttribute(k_dsmem<MODE, S>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  if (e != cudaSuccess) return e;
  e = cudaFuncSetAttribute(k_dsmem<MODE, S>, cudaFuncAttributeNonPortableClusterSizeAllowed, S > 8 ? 1 : 0);
  if (e != cudaSuccess) return e;
  return cudaLaunchKernelEx(cfg, k_dsmem<MODE, S>, o, n, it);
}

int64_t dsmem_launch(torch::Tensor out, int64_t S, int64_t nclusters, int64_t threads, int64_t N, int64_t iters,
                     int64_t mode) {
  size_t smem = (size_t)N * 4;
  if (out.numel() < S * nclusters * threads) return -5;
  if (N % (4 * S) != 0) return -6;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)(S * nclusters), 1, 1);
  cfg.blockDim = dim3((unsigned)threads, 1, 1);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = (unsigned)S; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  float* o = out.data_ptr<float>();
  int n = (int)N, it = (int)iters;
  cudaError_t e = cudaErrorInvalidValue;
#define DS(SS) if (S == SS) e = mode == 1 ? dsmem_go<1, SS>(&cfg, o, n, it, smem) : dsmem_go<0, SS>(&cfg, o, n, it, smem);
  DS(1) DS(2) DS(4) DS(8) DS(16)
#undef DS
  if (e != cudaSuccess) { cudaGetLastError(); return -3000 - (int64_t)e; }
  return 0;
}

__device__ __forceinline__ unsigned fold(int v) { return (unsigned)v; }
__device__ __forceinline__ unsigned fold(int2 v) { return (unsigned)(v.x ^ v.y); }
__device__ __forceinline__ unsigned fold(int4 v) { return (unsigned)(v.x ^ v.y ^ v.z ^ v.w); }

template <int U, typename T>
__global__ void k_rd(const T* __restrict__ x, long long n, int* out) {
  const long long stride = (long long)gridDim.x * blockDim.x;
  long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
  unsigned acc = 0;
  for (; i + (U - 1) * stride < n; i += U * stride) {
    T v[U];
#pragma unroll
    for (int u = 0; u < U; ++u) v[u] = __ldg(x + i + u * stride);
#pragma unroll
    for (int u = 0; u < U; ++u) acc ^= fold(v[u]);
  }
  for (; i < n; i += stride) acc ^= fold(__ldg(x + i));
  if (acc == 0x9E3779B9u) out[0] = (int)acc;
}

template <int U, typename T>
static cudaError_t rd_launch(const void* x, long long nbytes, int* out, int grid, int threads, cudaStream_t s) {
  long long n = nbytes / (long long)sizeof(T);
  k_rd<U, T><<<grid, threads, 0, s>>>((const T*)x, n, out);
  return cudaGetLastError();
}

int64_t dram_read(torch::Tensor x, torch::Tensor out, int64_t vec, int64_t unroll, int64_t grid, int64_t threads) {
  cudaStream_t s = at::cuda::getCurrentCUDAStream();
  const void* p = x.data_ptr();
  long long nb = (long long)x.numel() * x.element_size();
  int* o = out.data_ptr<int>();
  cudaError_t e = cudaErrorInvalidValue;
#define RD(V, T, U) if (vec == V && unroll == U) e = rd_launch<U, T>(p, nb, o, (int)grid, (int)threads, s);
  RD(4, int, 1) RD(4, int, 4) RD(4, int, 8)
  RD(8, int2, 1) RD(8, int2, 4) RD(8, int2, 8)
  RD(16, int4, 1) RD(16, int4, 2) RD(16, int4, 4) RD(16, int4, 8)
#undef RD
  return e == cudaSuccess ? 0 : -(int64_t)e;
}
"""

CPP_SRC = r"""
int64_t occ_clusters(int64_t S, int64_t smem, int64_t threads);
int64_t dsmem_launch(torch::Tensor out, int64_t S, int64_t nclusters, int64_t threads, int64_t N, int64_t iters,
                     int64_t mode);
int64_t dram_read(torch::Tensor x, torch::Tensor out, int64_t vec, int64_t unroll, int64_t grid, int64_t threads);
"""


def _ext():
    if "m" in _EXT:
        return _EXT["m"]
    if "err" in _EXT:
        raise RuntimeError(_EXT["err"])
    from torch.utils.cpp_extension import load_inline
    import hashlib
    import tempfile

    major, minor = torch.cuda.get_device_capability()
    arch = f"{major}{minor}"
    h = hashlib.sha1((CUDA_SRC + CPP_SRC + arch).encode()).hexdigest()[:10]
    bdir = os.path.join(tempfile.gettempdir(), f"h200lab_cuda_{h}")
    os.makedirs(bdir, exist_ok=True)
    saved = os.environ.get("TORCH_CUDA_ARCH_LIST")
    os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"
    t0 = time.time()
    try:
        m = load_inline(name=f"h200lab_cuda_{h}", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC,
                        functions=["occ_clusters", "dsmem_launch", "dram_read"], build_directory=bdir,
                        extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}"],
                        extra_cflags=["-O3"], verbose=False)
    except Exception as e:
        _EXT["err"] = f"build failed: {type(e).__name__}: {str(e)[-300:]}"
        raise
    finally:
        if saved is None:
            os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
        else:
            os.environ["TORCH_CUDA_ARCH_LIST"] = saved
    _EXT["m"] = m
    _EXT["build_s"] = time.time() - t0
    return m


def exp_cluster_occ(budget):
    m = _ext()
    out = [f"build={_EXT.get('build_s', 0):.1f}s"]
    for threads in (128, 256, 384):
        parts = []
        for smem_kb in (0, 32, 64, 100, 116, 160, 200, 227):
            vals = []
            for S in (1, 2, 4, 8, 16):
                n = m.occ_clusters(S, smem_kb * 1024, threads)
                vals.append(str(n) if n >= 0 else f"e{-n}")
            parts.append(f"{smem_kb}KB:" + "/".join(vals))
        out.append(f"thr={threads} maxActiveClusters S=1/2/4/8/16 " + " ".join(parts))
    return out


def _time_launch(fn, reps=5):
    ts = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        rc = fn()
        b.record()
        if rc != 0:
            raise RuntimeError(f"launch rc={rc}")
        torch.cuda.synchronize()
        ts.append(a.elapsed_time(b) * 1e3)
    ts.sort()
    return ts[len(ts) // 2]


def exp_dsmem(budget):
    m = _ext()
    out = []
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    threads = 256
    o = torch.zeros(sms * 16 * threads, device="cuda")
    R1, R2 = 20, 220
    for N in (1024, 4096, 16384):  # floats per CTA: 4 / 16 / 64 KB
        parts = []
        for S in (1, 2, 4, 8, 16):
            nmax = m.occ_clusters(S, N * 4, threads)
            if nmax <= 0:
                parts.append(f"S{S}:occ{nmax}")
                continue
            ncl = min(nmax, max(1, sms // S))
            r = {}
            for mode in (0, 1):
                t1 = _time_launch(lambda: m.dsmem_launch(o, S, ncl, threads, N, R1, mode))
                t2 = _time_launch(lambda: m.dsmem_launch(o, S, ncl, threads, N, R2, mode))
                r[mode] = (t2 - t1) / (R2 - R1) * 1e3  # ns / iter
            red = r[1] - r[0]
            bw = (N * 4 * (S - 1) / S) / (red * 1e-9) / 1e9 if red > 0 and S > 1 else None
            parts.append(f"S{S}(x{ncl}):sync={LU.f1(r[0])}ns red={LU.f1(red)}ns"
                         + (f" {LU.f1(bw)}GB/s/CTA" if bw else ""))
        out.append(f"N={N * 4 >> 10}KB/CTA thr={threads} " + " ".join(parts))
    del o
    return out


def exp_dram_cuda(budget):
    m = _ext()
    out = []
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    nbytes = 256 << 20
    x = torch.ones(nbytes // 4, dtype=torch.int32, device="cuda")
    sink = torch.zeros(16, dtype=torch.int32, device="cuda")
    cfgs = []
    for vec, U in ((4, 1), (4, 8), (8, 4), (16, 1), (16, 2), (16, 4), (16, 8)):
        for threads, bps in ((256, 1), (256, 4), (512, 2), (1024, 2), (1024, 1)):
            cfgs.append((vec, U, threads, bps))
    graphs = []
    for vec, U, threads, bps in cfgs:
        def f(vec=vec, U=U, threads=threads, bps=bps):
            rc = m.dram_read(x, sink, vec, U, sms * bps, threads)
            if rc != 0:
                raise RuntimeError(f"rc={rc}")
        graphs.append(LU.capture(f))
    res = LU.cupti_batch(graphs, reps=8)
    rows = {}
    for (vec, U, threads, bps), r in zip(cfgs, res):
        tb = nbytes / (r["span"] * 1e-6) / 1e12 if r["span"] else None
        infl = threads * bps * vec * U
        rows.setdefault((vec, U), []).append(f"{threads}x{bps}({infl >> 10}K):{LU.f1(tb)}")
    for (vec, U), vals in rows.items():
        out.append(f"256MB V={vec}B U={U} [thr x CTA/SM (inflight/SM): TB/s] " + " ".join(vals))
    del graphs, x
    return out


EXPERIMENTS = [
    dict(name="cluster_occ", fn=exp_cluster_occ, est_s=60, risky=True,
         doc="cudaOccupancyMaxActiveClusters for S=1..16 x smem x threads (includes the ~40 s nvcc build)"),
    dict(name="dsmem", fn=exp_dsmem, est_s=10, risky=True,
         doc="cluster.sync and DSMEM reduce-scatter cost per iteration, S=1..16, 4-64 KB per CTA"),
    dict(name="dram_cuda", fn=exp_dram_cuda, est_s=10, risky=True,
         doc="CUDA __ldg grid-stride read: vector width x unroll x threads x CTAs/SM, 256 MB cold"),
]
