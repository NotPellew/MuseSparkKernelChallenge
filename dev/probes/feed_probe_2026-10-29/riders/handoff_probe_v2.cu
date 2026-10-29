// Rider R2 = H1 v2 (Opus tie-break, 2026-10-29): Kimi's handoff_probe.cu with its measurement defects fixed and a
// self-contained graph-captured harness (feed_probe riders; compile-checked locally with dev/tools/nvcc13, sm_90a).
// Fixes vs v1:
//   F1 separate stamp arrays per arm (v1: pdl_producer overwrote the fused arm's release_ns[0..95] when both arms ran in
//      one stream / graph, so the fused H was computed against PDL stamps);
//   F2 every producer stamps after a CTA barrier (v1's PDL producer stamped on thread 0 before the other warps finished);
//   F3 each arm is its own graph, replayed back to back with a cold-L2 READ (256 MB) between replays, no host sync inside
//      a batch; stamps of every replay go to a per-replay ring, so H / S / T are medians over replays, not one sample;
//   F4 the consumer checks the produced words of THIS replay (epoch-tagged) and counts mismatches (replay hygiene);
//   F5 the PDL consumer does a pre-wait prologue (its own epoch only), as attention does with PDLKV off;
//   F6 a 1-thread "input" kernel opens every replay's graph and advances a device input word; producers fold it into the
//      payload and consumers check it: fresh input per replay, no host step (the changing-input epoch soak);
//   F7 per-CTA start stamps: S = median producer span (fused) - median producer span (PDL), span = max end - min start.
// Measures (per replay, then median):  H = min(consumer acquire) - max(producer end)  (handoff latency, both arms)
//   S = max(producer end, fused) - max(producer end, pdl)   (producer slowdown from co-resident spinning consumers)
//   T = H_fused + max(0, S) - H_pdl  (what the fused edge saves vs the PDL edge; negative = fused worse)
// usage: ./handoff_probe_v2 time <replays>   |   ./handoff_probe_v2 soak <replays>   (soak: mismatches only)
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {
constexpr int kProd = 96, kCons = 36, kThreads = 288, kSmem = 214 * 1024, kF4 = 18432;   // 96 x 288 KB = 28.3 MB

constexpr int MAXR = 1024;   // stamp ring (replay index modulo MAXR)

struct P {
  const uint4* w;
  const unsigned* in;           // [1] device input word, advanced by the input kernel every replay (F6)
  unsigned long long* st;       // [MAXR][kProd]   producer start (F7)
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
    rep = (int)((ep - 1) % MAXR);
  }
  __syncthreads();
  if (blockIdx.x < kProd) {
    if (threadIdx.x == 0) p.st[(size_t)rep * kProd + blockIdx.x] = gt();
    uint4 a = stream_weights(p.w);
    // reduce to thread 0 cheaply (xor over the CTA via shared memory would add a barrier; one lane's value suffices
    // as the tagged payload, the stream itself is what is timed)
    __syncthreads();
    if (threadIdx.x == 0) {
      a.w = (unsigned)ep;                               // epoch tag: the consumer checks it belongs to this replay
      a.y = __ldcg(p.in);                               // this replay's input (F6)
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
    if (v.w != (unsigned)ep || v.y != __ldcg(p.in)) atomicAdd(p.bad, 1);
  }
}

__global__ void __launch_bounds__(kThreads, 1) pdl_prod(P p) {
  __shared__ unsigned long long ep;
  if (threadIdx.x == 0) {
    ep = p.epochs[blockIdx.x] + 1;
    p.epochs[blockIdx.x] = ep;
  }
  __syncthreads();
  if (threadIdx.x == 0) p.st[(size_t)((ep - 1) % MAXR) * kProd + blockIdx.x] = gt();
  uint4 a = stream_weights(p.w);
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");   // as sk2: after the main loop
  __syncthreads();
  if (threadIdx.x == 0) {
    const int rep = (int)((ep - 1) % MAXR);
    a.w = (unsigned)ep;
    a.y = __ldcg(p.in);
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
    rep = (int)((ep - 1) % MAXR);
  }
  asm volatile("griddepcontrol.wait;" ::: "memory");
  if (threadIdx.x == 0) p.acq[(size_t)rep * kCons + blockIdx.x] = gt();
  __syncthreads();
  for (int i = threadIdx.x; i < kProd; i += kThreads) {
    const uint4 v = __ldcg(p.produced + i);
    if (v.w != (unsigned)ep || v.y != __ldcg(p.in)) atomicAdd(p.bad, 1);
  }
}

__global__ void advance_input(unsigned* in) { *in = *in * 1664525u + 1013904223u; }   // F6: a new input per replay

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

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA ERROR %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); return 1; } } while (0)
int main(int argc, char** argv) {
  const bool soak = argc > 1 && argv[1][0] == 's';
  const int R = argc > 2 ? atoi(argv[2]) : 60;
  for (auto k : {(const void*)fused, (const void*)pdl_prod, (const void*)pdl_cons})
    CK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem));
  uint4* w; CK(cudaMalloc(&w, (size_t)kProd * kF4 * sizeof(uint4))); CK(cudaMemset(w, 1, (size_t)kProd * kF4 * sizeof(uint4)));
  const size_t nflush = (256ull << 20) / sizeof(float4);
  float4* fb; CK(cudaMalloc(&fb, nflush * sizeof(float4))); CK(cudaMemset(fb, 0, nflush * sizeof(float4)));
  float* sink; CK(cudaMalloc(&sink, 4));
  P arm[2];   // 0 = fused, 1 = PDL pair: SEPARATE control blocks, inputs and stamp arrays (F1)
  unsigned* in[2];
  for (int a = 0; a < 2; ++a) {
    CK(cudaMalloc(&in[a], 4)); CK(cudaMemset(in[a], 0, 4));
    CK(cudaMalloc(&arm[a].produced, kProd * sizeof(uint4)));
    CK(cudaMalloc(&arm[a].ready, 8)); CK(cudaMemset(arm[a].ready, 0, 8));
    CK(cudaMalloc(&arm[a].epochs, (kProd + kCons) * 8)); CK(cudaMemset(arm[a].epochs, 0, (kProd + kCons) * 8));
    CK(cudaMalloc(&arm[a].st, (size_t)MAXR * kProd * 8)); CK(cudaMemset(arm[a].st, 0, (size_t)MAXR * kProd * 8));
    CK(cudaMalloc(&arm[a].rel, (size_t)MAXR * kProd * 8)); CK(cudaMemset(arm[a].rel, 0, (size_t)MAXR * kProd * 8));
    CK(cudaMalloc(&arm[a].acq, (size_t)MAXR * kCons * 8)); CK(cudaMemset(arm[a].acq, 0, (size_t)MAXR * kCons * 8));
    CK(cudaMalloc(&arm[a].bad, 4)); CK(cudaMemset(arm[a].bad, 0, 4));
    arm[a].w = w; arm[a].in = in[a];
  }
  cudaStream_t s; CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
  cudaGraphExec_t g[2];
  for (int a = 0; a < 2; ++a) {   // one graph per arm (F3): new input, flush read, then the arm
    cudaGraph_t gr;
    CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
    advance_input<<<1, 1, 0, s>>>(in[a]);
    flush_read<<<264, 512, 0, s>>>(fb, nflush, sink);
    if (a == 0) {
      cudaLaunchConfig_t c = {}; c.gridDim = dim3(kProd + kCons); c.blockDim = dim3(kThreads); c.dynamicSmemBytes = kSmem;
      c.stream = s; cudaLaunchAttribute at; at.id = cudaLaunchAttributeCooperative; at.val.cooperative = 1;
      c.attrs = &at; c.numAttrs = 1; CK(cudaLaunchKernelEx(&c, fused, arm[0]));
    } else {
      pdl_prod<<<kProd, kThreads, kSmem, s>>>(arm[1]);
      cudaLaunchConfig_t c = {}; c.gridDim = dim3(kCons); c.blockDim = dim3(kThreads); c.dynamicSmemBytes = kSmem;
      c.stream = s; cudaLaunchAttribute at; at.id = cudaLaunchAttributeProgrammaticStreamSerialization;
      at.val.programmaticStreamSerializationAllowed = 1; c.attrs = &at; c.numAttrs = 1;
      CK(cudaLaunchKernelEx(&c, pdl_cons, arm[1]));
    }
    CK(cudaStreamEndCapture(s, &gr));
    CK(cudaGraphInstantiate(&g[a], gr, 0));
  }
  const int W = 8;   // warm-up replays per arm (stamp indices 0..7)
  for (int a = 0; a < 2; ++a) for (int i = 0; i < W; ++i) CK(cudaGraphLaunch(g[a], s));
  // interleaved batches of 20 per arm, back to back, no host sync inside the loop
  for (int done = 0; done < R; done += 20)
    for (int a = 0; a < 2; ++a) for (int i = 0; i < 20 && done + i < R; ++i) CK(cudaGraphLaunch(g[a], s));
  CK(cudaStreamSynchronize(s));
  int bad[2];
  for (int a = 0; a < 2; ++a) CK(cudaMemcpy(&bad[a], arm[a].bad, 4, cudaMemcpyDeviceToHost));
  if (soak) {
    printf("R2_SOAK replays %d per arm  mismatches fused %d pdl %d  %s\n", R + W, bad[0], bad[1], (bad[0] || bad[1]) ? "FAIL" : "OK");
    return (bad[0] || bad[1]) ? 2 : 0;
  }
  if (R + W > MAXR) { printf("too many replays for the stamp ring\n"); return 1; }
  std::vector<double> H[2], SP[2];
  for (int a = 0; a < 2; ++a) {
    std::vector<unsigned long long> st((size_t)MAXR * kProd), rel((size_t)MAXR * kProd), acq((size_t)MAXR * kCons);
    CK(cudaMemcpy(st.data(), arm[a].st, st.size() * 8, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(rel.data(), arm[a].rel, rel.size() * 8, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(acq.data(), arm[a].acq, acq.size() * 8, cudaMemcpyDeviceToHost));
    for (int r = W; r < R + W; ++r) {
      unsigned long long rmax = 0, smin = ~0ull, amin = ~0ull;
      bool ok = true;
      for (int i = 0; i < kProd; ++i) {
        const auto e = rel[(size_t)r * kProd + i], b = st[(size_t)r * kProd + i];
        if (!e || !b) ok = false;
        rmax = std::max(rmax, e); smin = std::min(smin, b);
      }
      for (int i = 0; i < kCons; ++i) { const auto v = acq[(size_t)r * kCons + i]; if (!v) ok = false; amin = std::min(amin, v); }
      if (!ok) continue;
      H[a].push_back(((double)amin - (double)rmax) / 1e3);
      SP[a].push_back(((double)rmax - (double)smin) / 1e3);
    }
  }
  if (H[0].size() < (size_t)R * 9 / 10 || H[1].size() < (size_t)R * 9 / 10) { printf("FAIL: incomplete stamp sets %zu / %zu\n", H[0].size(), H[1].size()); return 2; }
  const double hf = med(H[0]), hp = med(H[1]), S = med(SP[0]) - med(SP[1]);
  const double T = hf - hp + std::max(0.0, S);
  printf("R2_TIME replays %d  H_fused %.3f  H_pdl %.3f  span_fused %.3f  span_pdl %.3f  S %+.3f  T %+.3f us  mismatches %d/%d\n",
         R, hf, hp, med(SP[0]), med(SP[1]), S, T, bad[0], bad[1]);
  printf("R2_TABS (Kimi's absolute form H_fused + max(0,S)) %.3f us\n", hf + std::max(0.0, S));
  return (bad[0] || bad[1]) ? 2 : 0;
}
