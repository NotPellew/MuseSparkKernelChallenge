// H1 v2 (Opus tie-break, 2026-10-29): Kimi's handoff_probe.cu with its measurement defects fixed and a self-contained
// graph-captured harness. Desk artifact; compile-checked locally only (dev/tools/nvcc13, sm_90a); NOT run.
// Fixes vs v1:
//   F1 separate stamp arrays per arm (v1: pdl_producer overwrote the fused arm's release_ns[0..95] when both arms ran in
//      one stream / graph, so the fused H was computed against PDL stamps);
//   F2 every producer stamps after a CTA barrier (v1's PDL producer stamped on thread 0 before the other warps finished);
//   F3 each arm is its own graph, replayed back to back with a cold-L2 READ (256 MB) between replays, no host sync inside
//      a batch; stamps of every replay go to a per-replay ring, so H / S / T are medians over replays, not one sample;
//   F4 the consumer checks the produced words of THIS replay (epoch-tagged) and counts mismatches (replay hygiene);
//   F5 the PDL consumer optionally does a pre-wait prologue (constant loads only), as attention does with PDLKV off.
// Measures (per replay, then median):  H = min(consumer acquire) - max(producer end)  (handoff latency, both arms)
//   S = max(producer end, fused) - max(producer end, pdl)   (producer slowdown from co-resident spinning consumers)
//   T = H_fused + max(0, S) - H_pdl  (what the fused edge saves vs the PDL edge; negative = fused worse)
// usage: ./handoff_probe_v2 [replays=200]
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {
constexpr int kProd = 96, kCons = 36, kThreads = 288, kSmem = 214 * 1024, kF4 = 18432;   // 96 x 288 KB = 28.3 MB

struct P {
  const uint4* w;
  uint4* produced;          // [kProd]: x ^ epoch tag
  unsigned long long* ready;
  unsigned long long* epochs;   // [kProd + kCons], per CTA, monotonic, never reset
  unsigned long long* rel;      // [replays][kProd]   producer end (after the CTA barrier)
  unsigned long long* acq;      // [replays][kCons]   consumer acquire / wait return
  int* bad;                     // mismatch counter (replay index = the CTA's epoch - 1: no host-side counter needed)
};

__device__ __forceinline__ unsigned long long gt() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

__device__ uint4 stream_weights(const uint4* w) {
  const uint4* src = w + (size_t)blockIdx.x * kF4;
  uint4 acc = make_uint4(0, 0, 0, 0);
  for (int i = threadIdx.x; i < kF4; i += kThreads) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(src + i));
    acc.x ^= v.x; acc.y ^= v.y; acc.z ^= v.z; acc.w ^= v.w;
  }
  return acc;
}

__global__ void __launch_bounds__(kThreads, 1) fused(P p) {
  __shared__ unsigned long long ep;
  __shared__ int rep;
  if (threadIdx.x == 0) {
    ep = p.epochs[blockIdx.x] + 1;   // single writer per CTA index; kernel boundaries make the previous write visible
    p.epochs[blockIdx.x] = ep;
    rep = (int)((ep - 1) % 1000000);
  }
  __syncthreads();
  if (blockIdx.x < kProd) {
    uint4 a = stream_weights(p.w);
    // reduce to thread 0 cheaply (xor over the CTA via shared memory would add a barrier; one lane's value suffices
    // as the tagged payload, the stream itself is what is timed)
    __syncthreads();
    if (threadIdx.x == 0) {
      a.w = (unsigned)ep;                               // epoch tag: the consumer checks it belongs to this replay
      p.produced[blockIdx.x] = a;
      p.rel[(size_t)rep * kProd + blockIdx.x] = gt();
      asm volatile("red.release.gpu.global.add.u64 [%0], %1;" :: "l"(p.ready), "l"(1ull) : "memory");
    }
    return;
  }
  const int c = blockIdx.x - kProd;
  if (threadIdx.x == 0) {
    unsigned long long v;
    do {
      asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(p.ready) : "memory");
    } while (v < ep * kProd);
    p.acq[(size_t)rep * kCons + c] = gt();
  }
  __syncthreads();
  for (int i = threadIdx.x; i < kProd; i += kThreads) {
    const uint4 v = __ldcg(p.produced + i);              // L2 read, never the non-coherent path
    if (v.w != (unsigned)ep) atomicAdd(p.bad, 1);
  }
}

__global__ void __launch_bounds__(kThreads, 1) pdl_prod(P p) {
  __shared__ unsigned long long ep;
  if (threadIdx.x == 0) {
    ep = p.epochs[blockIdx.x] + 1;
    p.epochs[blockIdx.x] = ep;
  }
  __syncthreads();
  uint4 a = stream_weights(p.w);
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");   // as sk2: after the main loop
  __syncthreads();
  if (threadIdx.x == 0) {
    const int rep = (int)((ep - 1) % 1000000);
    a.w = (unsigned)ep;
    p.produced[blockIdx.x] = a;
    p.rel[(size_t)rep * kProd + blockIdx.x] = gt();
  }
}

__global__ void __launch_bounds__(kThreads, 1) pdl_cons(P p) {
  __shared__ unsigned long long ep;
  __shared__ int rep;
  if (threadIdx.x == 0) {   // pre-wait prologue: own epoch (no producer data), as attention's constants with PDLKV off
    ep = p.epochs[kProd + blockIdx.x] + 1;
    p.epochs[kProd + blockIdx.x] = ep;
    rep = (int)((ep - 1) % 1000000);
  }
  asm volatile("griddepcontrol.wait;" ::: "memory");
  if (threadIdx.x == 0) p.acq[(size_t)rep * kCons + blockIdx.x] = gt();
  __syncthreads();
  for (int i = threadIdx.x; i < kProd; i += kThreads) {
    const uint4 v = __ldcg(p.produced + i);
    if (v.w != (unsigned)ep) atomicAdd(p.bad, 1);
  }
}

__global__ void flush_read(const float4* buf, size_t n, float* sink) {   // the judge's cold L2: READ > L2
  float s = 0.f;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    const float4 v = __ldcg(buf + i);
    s += v.x + v.y + v.z + v.w;
  }
  if (s == 1.2345f) *sink = s;
}

double med(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v.empty() ? 0.0 : v[v.size() / 2];
}
}  // namespace

int main(int argc, char** argv) {
  const int R = argc > 1 ? atoi(argv[1]) : 200;
  for (auto k : {(const void*)fused, (const void*)pdl_prod, (const void*)pdl_cons})
    cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem);
  uint4* w; cudaMalloc(&w, (size_t)kProd * kF4 * sizeof(uint4)); cudaMemset(w, 1, (size_t)kProd * kF4 * sizeof(uint4));
  const size_t nflush = (256ull << 20) / sizeof(float4);
  float4* fb; cudaMalloc(&fb, nflush * sizeof(float4)); cudaMemset(fb, 0, nflush * sizeof(float4));
  float* sink; cudaMalloc(&sink, 4);
  P arm[2];   // 0 = fused, 1 = PDL pair: SEPARATE control blocks and stamp arrays (F1)
  for (int a = 0; a < 2; ++a) {
    cudaMalloc(&arm[a].produced, kProd * sizeof(uint4));
    cudaMalloc(&arm[a].ready, 8); cudaMemset(arm[a].ready, 0, 8);
    cudaMalloc(&arm[a].epochs, (kProd + kCons) * 8); cudaMemset(arm[a].epochs, 0, (kProd + kCons) * 8);
    cudaMalloc(&arm[a].rel, (size_t)(R + 8) * kProd * 8); cudaMemset(arm[a].rel, 0, (size_t)(R + 8) * kProd * 8);
    cudaMalloc(&arm[a].acq, (size_t)(R + 8) * kCons * 8); cudaMemset(arm[a].acq, 0, (size_t)(R + 8) * kCons * 8);
    cudaMalloc(&arm[a].bad, 4); cudaMemset(arm[a].bad, 0, 4);
    arm[a].w = w;
  }
  cudaStream_t s; cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
  cudaGraphExec_t g[2];
  for (int a = 0; a < 2; ++a) {   // one graph per arm (F3): flush read, then the arm
    cudaGraph_t gr;
    cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal);
    flush_read<<<264, 512, 0, s>>>(fb, nflush, sink);
    if (a == 0) {
      cudaLaunchConfig_t c = {}; c.gridDim = dim3(kProd + kCons); c.blockDim = dim3(kThreads); c.dynamicSmemBytes = kSmem;
      c.stream = s; cudaLaunchAttribute at; at.id = cudaLaunchAttributeCooperative; at.val.cooperative = 1;
      c.attrs = &at; c.numAttrs = 1; cudaLaunchKernelEx(&c, fused, arm[0]);
    } else {
      pdl_prod<<<kProd, kThreads, kSmem, s>>>(arm[1]);
      cudaLaunchConfig_t c = {}; c.gridDim = dim3(kCons); c.blockDim = dim3(kThreads); c.dynamicSmemBytes = kSmem;
      c.stream = s; cudaLaunchAttribute at; at.id = cudaLaunchAttributeProgrammaticStreamSerialization;
      at.val.programmaticStreamSerializationAllowed = 1; c.attrs = &at; c.numAttrs = 1;
      cudaLaunchKernelEx(&c, pdl_cons, arm[1]);
    }
    cudaStreamEndCapture(s, &gr);
    if (cudaGraphInstantiate(&g[a], gr, 0) != cudaSuccess) { printf("instantiate failed arm %d\n", a); return 1; }
  }
  // warm-up 8 replays per arm, then R replays per arm, interleaved in batches of 20, no host sync inside a batch
  for (int a = 0; a < 2; ++a) for (int i = 0; i < 8; ++i) cudaGraphLaunch(g[a], s);
  for (int done = 0; done < R; done += 20)
    for (int a = 0; a < 2; ++a) for (int i = 0; i < 20 && done + i < R; ++i) cudaGraphLaunch(g[a], s);
  if (cudaStreamSynchronize(s) != cudaSuccess) { printf("run failed: %s\n", cudaGetErrorString(cudaGetLastError())); return 1; }
  std::vector<unsigned long long> rel[2], acq[2];
  int bad[2];
  for (int a = 0; a < 2; ++a) {
    rel[a].resize((size_t)(R + 8) * kProd); acq[a].resize((size_t)(R + 8) * kCons);
    cudaMemcpy(rel[a].data(), arm[a].rel, rel[a].size() * 8, cudaMemcpyDeviceToHost);
    cudaMemcpy(acq[a].data(), arm[a].acq, acq[a].size() * 8, cudaMemcpyDeviceToHost);
    cudaMemcpy(&bad[a], arm[a].bad, 4, cudaMemcpyDeviceToHost);
  }
  std::vector<double> H[2], E[2];
  for (int a = 0; a < 2; ++a)
    for (int r = 8; r < R + 8; ++r) {   // skip the warm-up replays
      unsigned long long rmax = 0, rmin = ~0ull, amin = ~0ull;
      for (int i = 0; i < kProd; ++i) { rmax = std::max(rmax, rel[a][(size_t)r * kProd + i]); rmin = std::min(rmin, rel[a][(size_t)r * kProd + i]); }
      for (int i = 0; i < kCons; ++i) amin = std::min(amin, acq[a][(size_t)r * kCons + i]);
      if (!rmax || amin == ~0ull) continue;
      H[a].push_back(((double)amin - (double)rmax) / 1e3);
      E[a].push_back(((double)rmax - (double)rmin) / 1e3);   // producer end spread (diagnostic)
    }
  const double hf = med(H[0]), hp = med(H[1]);
  printf("replays %d  fused: H %.3f us (n=%zu)  pdl: H %.3f us (n=%zu)  producer-end spread fused %.3f / pdl %.3f us\n",
         R, hf, H[0].size(), hp, H[1].size(), med(E[0]), med(E[1]));
  printf("mismatches fused %d pdl %d   (S, the producer slowdown, needs the arms' absolute starts: see the doc; use nsys spans)\n",
         bad[0], bad[1]);
  printf("T_handoff_saving = H_pdl - H_fused = %.3f us\n", hp - hf);
  return 0;
}
