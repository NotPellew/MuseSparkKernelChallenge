// kl_probe harness: times the r19 moe_gemm K1/K2 configs (DEFAULTS buckets 1, 8, 32) with lab variants
//   PR0 = as shipped, PR1 = loads only (+65536), PR2 = compute only (+131072), and (binary built with -DKL_NODQ)
//   no-dequant-ALU. Plus a stream-read ceiling. Synthetic random weights (timing only, numerics meaningless).
#define MOE_PF 0
#define MOE_EVF 0
#define MOE_W2PF 0
#define MOE_XPF 0
#define MOE_TIM 0
#define MOE_FUSE 0
#include "moe_src.cuh"
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <random>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA %s @%d: %s\n", #x, __LINE__, cudaGetErrorString(e_)); exit(1);} } while (0)
using namespace moe;
struct V { const char* name; const void* fn; int nw, ks, rb, nt8, dss, gated, minb, cps; };
#define MK(NAME, NW, KS, RB, NT8, DSS, G, MINB, AD, CPS) \
  {NAME, (const void*)moe_gemm<NW, KS, RB, NT8, DSS, G, MINB, false, AD>, NW, KS, RB, NT8, DSS, G, MINB, CPS}
#define TRIO(NAME, NW, KS, RB, NT8, DSS, G, MINB, AD, CPS) \
  MK(NAME " PR0", NW, KS, RB, NT8, DSS, G, MINB, AD, CPS), \
  MK(NAME " PR1", NW, KS, RB, NT8, DSS + 65536, G, MINB, AD, CPS), \
  MK(NAME " PR2", NW, KS, RB, NT8, DSS + 131072, G, MINB, AD, CPS)
// DEFAULTS (cand_r19_fc.py): bucket -> K1, K2 (nw, ks, rb, nt8, dss, adapt, minb), cps
static V VS[] = {
  TRIO("b1  K1", 8, 8, 2, 1, 2049, true, 2, false, 2),
  TRIO("b1  K2", 8, 4, 1, 1, 18945, false, 3, false, 3),
  TRIO("b8  K1", 8, 2, 2, 1, 67110913, true, 2, false, 2),
  TRIO("b8  K2", 8, 4, 2, 1, 67127809, false, 2, false, 2),
  TRIO("b32 K1", 8, 2, 2, 2, 67110913, true, 2, true, 2),
  TRIO("b32 K2", 8, 2, 2, 2, 67127809, false, 2, true, 2),
};
static size_t smem_bytes(const V& v, int bs) {   // = smem_bytes() in HOST_TMPL (sfgen off)
  const int rbg = v.nw / v.ks;
  const size_t red = v.ks > 1 ? (size_t)(v.ks - 1) * rbg * v.rb * v.nt8 * 4 * 32 * 4 : 0;
  const int mw = (bs + 31) / 32;
  size_t b = SI_N * 4 + 2 * red + 32 * (size_t)mw * 4 + (size_t)((bs * 8 + 7) & ~7) * 2 + (size_t)bs * 8;
  b = ((b + 15) & ~(size_t)15) + (size_t)(v.nw * 32 + 4) * 4 + (size_t)(v.nw * 8 + 8) * 4;
  if (v.dss % 64 >= 16) b = ((b + 15) & ~(size_t)15) + (size_t)v.nw * (v.dss % 64 - 16) * v.rb * CPA_SLOT;
  const int xr_ = (v.dss / 1024) % 4;
  const bool bk_ = (v.dss / 1048576) % 2, pt_ = (v.dss / 2097152) % 2;
  const int xsl_ = (v.dss % 64 >= 16 && xr_ == 2 && !bk_ && !pt_) ? (v.dss % 64 - 16 + 1) : (xr_ == 3 ? 3 : 2);
  if (xr_) b = ((b + 15) & ~(size_t)15) + (size_t)(xr_ == 1 ? v.nw : v.ks) * xsl_ * v.nt8 * 4096;
  if (bk_) b = ((b + 15) & ~(size_t)15) + (size_t)v.nw * (v.dss % 64 - 16) * 8;
  if (pt_) b = ((b + 15) & ~(size_t)15) + (size_t)2 * (v.dss % 64 - 16) * 8;
  return (b + 15) & ~(size_t)15;
}
__global__ void stream_read(const uint4* p, size_t n, unsigned* sink) {
  uint32_t acc = 0;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    uint4 v; asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p + i));
    acc ^= v.x ^ v.y ^ v.z ^ v.w;
  }
  if (acc == 0x12345678u) *sink = acc;
}
static void fill(void* p, size_t n, unsigned seed) {   // random bytes, generated on the host in chunks
  std::vector<uint32_t> h(1 << 22); std::mt19937 g(seed);
  for (size_t off = 0; off < n; off += h.size() * 4) {
    const size_t c = std::min(n - off, h.size() * 4);
    for (auto& w : h) w = g() & 0x3F7F3F7Fu;   // keep E4M3 scale bytes / bf16 well away from NaN patterns
    CK(cudaMemcpy((char*)p + off, h.data(), c, cudaMemcpyHostToDevice));
  }
}
int main(int argc, char** argv) {
  int dev = 0; cudaDeviceProp pr; CK(cudaGetDeviceProperties(&pr, dev));
  const int nsm = pr.multiProcessorCount;
  printf("# %s  SMs %d  L2 %d MB  %s\n", pr.name, nsm, pr.l2CacheSize >> 20,
#ifdef KL_NODQ
         "KL_NODQ build (variant i: dequant ALU removed)"
#else
         "stock build"
#endif
  );
  const int NL = 32, H = 4096, I = 4096;
  const size_t nrb1 = 2 * I / 16, nrb2 = H / 16, RBQ = 32768, RBS = 4096;
  uint4 *q1, *s1, *q2, *s2; float* gsc; __nv_bfloat16 *x, *inter, *zrow; float* y; int* ids; unsigned* sink; char* flush;
  CK(cudaMalloc(&q1, NL * nrb1 * RBQ)); CK(cudaMalloc(&s1, NL * nrb1 * RBS));
  CK(cudaMalloc(&q2, NL * nrb2 * RBQ)); CK(cudaMalloc(&s2, NL * nrb2 * RBS));
  fill(q1, NL * nrb1 * RBQ, 1); fill(s1, NL * nrb1 * RBS, 2); fill(q2, NL * nrb2 * RBQ, 3); fill(s2, NL * nrb2 * RBS, 4);
  { std::vector<float> g(32, 1.f / 256); CK(cudaMalloc(&gsc, 128)); CK(cudaMemcpy(gsc, g.data(), 128, cudaMemcpyHostToDevice)); }
  const int MAXBS = 32;
  CK(cudaMalloc(&x, MAXBS * H * 2)); fill(x, MAXBS * H * 2, 5);
  CK(cudaMalloc(&inter, MAXBS * 8 * H * 2)); fill(inter, MAXBS * 8 * H * 2, 6);
  CK(cudaMalloc(&y, MAXBS * 8 * H * 4)); CK(cudaMalloc(&zrow, H * 2)); CK(cudaMemset(zrow, 0, H * 2));
  CK(cudaMalloc(&ids, MAXBS * 8 * 4)); CK(cudaMalloc(&sink, 4));
  const size_t FL = 256u << 20; CK(cudaMalloc(&flush, FL));
  cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
  const int REPS = 25;
  auto timed = [&](auto&& launch) {   // cold-L2 median of REPS single launches (memset of 256 MB in between)
    std::vector<float> t;
    for (int r = 0; r < REPS + 2; r++) {
      CK(cudaMemsetAsync(flush, r, FL));
      CK(cudaEventRecord(e0)); launch(); CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
      float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); if (r >= 2) t.push_back(ms * 1000.f);
    }
    CK(cudaGetLastError());
    std::sort(t.begin(), t.end()); return t[t.size() / 2];
  };
  // stream-read ceiling
  for (size_t mb : {20, 57, 160, 512}) {
    const size_t n = (mb << 20) / 16;
    const float us = timed([&] { stream_read<<<nsm * 8, 512>>>(q1, n, sink); });
    printf("stream_read %4zu MB  %8.1f us  %6.1f GB/s\n", mb, us, (double)(mb << 20) / us / 1e3);
  }
  { const float us = timed([&] { CK(cudaMemcpyAsync(q2, q1, 256u << 20, cudaMemcpyDeviceToDevice)); });
    printf("memcpy D2D 256 MB   %8.1f us  %6.1f GB/s (read+write)\n", us, 2.0 * (256u << 20) / us / 1e3); }
  fill(q2, NL * nrb2 * RBQ, 3);
  for (int bs : {1, 8, 32}) {
    // routing like reference.generate_input: 8 distinct random experts of 256 per token; local = busiest 32-block
    std::mt19937 g(1000 + bs); std::vector<int> h(bs * 8), cntb(8, 0);
    for (int t = 0; t < bs; t++) {
      std::vector<int> e(256); for (int i = 0; i < 256; i++) e[i] = i; std::shuffle(e.begin(), e.end(), g);
      for (int k = 0; k < 8; k++) { h[t * 8 + k] = e[k]; cntb[e[k] / 32]++; }
    }
    const int lb = (int)(std::max_element(cntb.begin(), cntb.end()) - cntb.begin());
    std::vector<int> used(32, 0); int nroute = 0;
    for (int v : h) if (v / 32 == lb) { used[v % 32] = 1; nroute++; }
    int D = 0; for (int u : used) D += u;
    CK(cudaMemcpy(ids, h.data(), bs * 32, cudaMemcpyHostToDevice));
    const double b1 = D * (double)nrb1 * (RBQ + RBS), b2 = D * (double)nrb2 * (RBQ + RBS);
    printf("\nbs %d: local routes %d, distinct local experts %d  (K1 %.1f MB, K2 %.1f MB of weights)\n", bs, nroute, D, b1 / 1e6, b2 / 1e6);
    char tag[8]; snprintf(tag, sizeof tag, "b%d ", bs);
    for (auto& v : VS) {
      if (strncmp(v.name, tag, strlen(tag)) != 0 || (bs < 10 && v.name[2] != ' ' && v.name[3] != ' ')) continue;
      const size_t sm = smem_bytes(v, bs);
      CK(cudaFuncSetAttribute(v.fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm));
      int occ = 0; CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, v.fn, v.nw * 32, sm));
      cudaFuncAttributes at; CK(cudaFuncGetAttributes(&at, v.fn));
      const int grid = nsm * std::max(1, std::min(v.cps, occ));
      GemmArgs a = {};
      a.ids = ids; a.gsc = gsc; a.zrow = zrow; a.bs = bs; a.lstart = lb * 32; a.lcount = 32;
      if (v.gated) { a.wq = q1; a.wsf = s1; a.x = x; a.out = inter; a.nrb = (int)nrb1; }
      else { a.wq = q2; a.wsf = s2; a.x = inter; a.out = y; a.nrb = (int)nrb2; }
      void* args[] = {&a};
      const float us = timed([&] { CK(cudaLaunchKernel(v.fn, dim3(grid), dim3(v.nw * 32), args, sm, 0)); });
      const double bytes = v.gated ? b1 : b2;
      printf("  %-10s grid %4d (occ %d) regs %3d smem %6zu  %8.2f us  %7.1f GB/s\n", v.name, grid, occ, at.numRegs, sm, us, bytes / us / 1e3);
    }
  }
  return 0;
}
