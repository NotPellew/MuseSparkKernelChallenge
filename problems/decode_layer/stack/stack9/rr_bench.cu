// Routing-warp selection micro-benchmark + bit-identity test (local GPU; device code portable sm_80+).
//   A = stack8d's np_rr_route_warp (verbatim)
//   B = presorted: each lane sorts its 8 (key, expert, score) triples once (largest key first, ties: lower expert id),
//       then 8 rounds pop the lanes' heads. The same picks by construction: the global max key's holders all have it as
//       their head, and within a lane the head is the lowest expert id among equal keys.
// usage: rr_bench <calls> ; prints cycles per call for T = 1 / 2 / 4 tokens per warp and the ids / wts mismatches
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>

__device__ __forceinline__ unsigned np_rr_key(float v) {
  const unsigned u = __float_as_uint(v);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// ---- A: verbatim from cand_stack8d.py (np_rr_route_warp)
__device__ __forceinline__ void np_rr_route_warp(const float* __restrict__ logits, const float* __restrict__ bias, int ls,
                                                 int M, int t0, int dt, int* __restrict__ ids, int* __restrict__ lids,
                                                 float* __restrict__ wts) {
  const int lane = threadIdx.x & 31;
  float bj[8], cur[8], nxt[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) { bj[j] = __ldg(bias + j * 32 + lane); cur[j] = 0.f; nxt[j] = 0.f; }
  if (t0 < M) {
#pragma unroll
    for (int j = 0; j < 8; ++j) cur[j] = __ldcg(logits + (size_t)t0 * 256 + j * 32 + lane);
  }
#pragma unroll 1
  for (int t = t0; t < M; t += dt) {
    if (t + dt < M) {
#pragma unroll
      for (int j = 0; j < 8; ++j) nxt[j] = __ldcg(logits + (size_t)(t + dt) * 256 + j * 32 + lane);
    }
    float sc[8];
    unsigned k[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      sc[j] = 1.f / (1.f + __expf(-cur[j] * 0.1767766952966369f));
      k[j] = np_rr_key(sc[j] + bj[j]);
    }
    int myid = 0;
    float myw = 0.f;
#pragma unroll 1
    for (int kk = 0; kk < 8; ++kk) {
      unsigned b = k[0];
      int jb = 0;
#pragma unroll
      for (int j = 1; j < 8; ++j) if (k[j] > b) { b = k[j]; jb = j; }
      const unsigned m = __reduce_max_sync(0xffffffffu, b);
      const unsigned e = __reduce_min_sync(0xffffffffu, b == m ? (unsigned)(jb * 32 + lane) : 0xffffu);
      float sv = 0.f;
#pragma unroll
      for (int j = 0; j < 8; ++j) if (j == jb) sv = sc[j];
      const float val = __shfl_sync(0xffffffffu, sv, (int)(e & 31u));
#pragma unroll
      for (int j = 0; j < 8; ++j) if ((unsigned)(j * 32 + lane) == e) k[j] = 0u;
      if (lane == kk) { myid = (int)e; myw = val; }
    }
    float ws = lane < 8 ? myw : 0.f;
#pragma unroll
    for (int o = 4; o; o >>= 1) ws += __shfl_xor_sync(0xffffffffu, ws, o);
    if (lane < 8) {
      const int lid = (myid - ls + 256) & 255;
      ids[t * 8 + lane] = myid;
      lids[t * 8 + lane] = lid < 32 ? lid : -1;
      wts[t * 8 + lane] = myw / (ws + 1e-15f);
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) cur[j] = nxt[j];
  }
}

// ---- B: presorted lanes
#define NP_CX(a, b)                                                                                        \
  if (k[b] > k[a] || (k[b] == k[a] && e[b] < e[a])) {                                                       \
    const unsigned tk = k[a]; k[a] = k[b]; k[b] = tk;                                                        \
    const int te = e[a]; e[a] = e[b]; e[b] = te;                                                             \
    const float ts = sc[a]; sc[a] = sc[b]; sc[b] = ts;                                                       \
  }
__device__ __forceinline__ void np_rr_route_warp_ps(const float* __restrict__ logits, const float* __restrict__ bias, int ls,
                                                    int M, int t0, int dt, int* __restrict__ ids, int* __restrict__ lids,
                                                    float* __restrict__ wts) {
  const int lane = threadIdx.x & 31;
  float bj[8], cur[8], nxt[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) { bj[j] = __ldg(bias + j * 32 + lane); cur[j] = 0.f; nxt[j] = 0.f; }
  if (t0 < M) {
#pragma unroll
    for (int j = 0; j < 8; ++j) cur[j] = __ldcg(logits + (size_t)t0 * 256 + j * 32 + lane);
  }
#pragma unroll 1
  for (int t = t0; t < M; t += dt) {
    if (t + dt < M) {
#pragma unroll
      for (int j = 0; j < 8; ++j) nxt[j] = __ldcg(logits + (size_t)(t + dt) * 256 + j * 32 + lane);
    }
    float sc[8];
    unsigned k[8];
    int e[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      sc[j] = 1.f / (1.f + __expf(-cur[j] * 0.1767766952966369f));
      k[j] = np_rr_key(sc[j] + bj[j]);
      e[j] = j * 32 + lane;
    }
    // Batcher odd-even merge sort, 8 inputs, 19 compare-exchanges: descending key, ascending expert id on ties
    NP_CX(0, 1) NP_CX(2, 3) NP_CX(4, 5) NP_CX(6, 7)
    NP_CX(0, 2) NP_CX(1, 3) NP_CX(4, 6) NP_CX(5, 7)
    NP_CX(1, 2) NP_CX(5, 6)
    NP_CX(0, 4) NP_CX(1, 5) NP_CX(2, 6) NP_CX(3, 7)
    NP_CX(2, 4) NP_CX(3, 5)
    NP_CX(1, 2) NP_CX(3, 4) NP_CX(5, 6)
    int myid = 0;
    float myw = 0.f;
#pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
      const unsigned m = __reduce_max_sync(0xffffffffu, k[0]);
      const unsigned w = __reduce_min_sync(0xffffffffu, k[0] == m ? (unsigned)e[0] : 0xffffu);
      const float val = __shfl_sync(0xffffffffu, sc[0], (int)(w & 31u));
      if (lane == kk) { myid = (int)w; myw = val; }
      if ((unsigned)e[0] == w) {   // this lane's head was taken: pop it
#pragma unroll
        for (int j = 0; j < 7; ++j) { k[j] = k[j + 1]; e[j] = e[j + 1]; sc[j] = sc[j + 1]; }
        k[7] = 0u; e[7] = 0xffff; sc[7] = 0.f;
      }
    }
    float ws = lane < 8 ? myw : 0.f;
#pragma unroll
    for (int o = 4; o; o >>= 1) ws += __shfl_xor_sync(0xffffffffu, ws, o);
    if (lane < 8) {
      const int lid = (myid - ls + 256) & 255;
      ids[t * 8 + lane] = myid;
      lids[t * 8 + lane] = lid < 32 ? lid : -1;
      wts[t * 8 + lane] = myw / (ws + 1e-15f);
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) cur[j] = nxt[j];
  }
}

// one warp per block; block b routes problem b (M tokens); per-call cycles of lane 0 -> cyc[b]
template <bool PS>
__global__ void bench(const float* logits, const float* bias, int M, int ls, int* ids, int* lids, float* wts,
                      long long* cyc, int reps) {
  const float* lg = logits + (size_t)blockIdx.x * M * 256;
  int* id = ids + (size_t)blockIdx.x * M * 8;
  int* li = lids + (size_t)blockIdx.x * M * 8;
  float* wt = wts + (size_t)blockIdx.x * M * 8;
  long long best = 1LL << 60;
  for (int r = 0; r < reps; ++r) {
    __syncwarp();
    const long long t0 = clock64();
    if (PS) np_rr_route_warp_ps(lg, bias, ls, M, 0, 1, id, li, wt);
    else np_rr_route_warp(lg, bias, ls, M, 0, 1, id, li, wt);
    __syncwarp();
    const long long t1 = clock64();
    if (t1 - t0 < best) best = t1 - t0;
  }
  if (threadIdx.x == 0) cyc[blockIdx.x] = best;
}

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA ERROR %s at %d\n", cudaGetErrorString(e_), __LINE__); exit(1); } } while (0)

int main(int argc, char** argv) {
  const int P = argc > 1 ? atoi(argv[1]) : 4096;   // problems (random logits sets) per T
  srand(12345);
  long long total_bad = 0;
  for (int M : {1, 2, 4, 8}) {
    std::vector<float> lg((size_t)P * M * 256), bias(256);
    for (int i = 0; i < 256; ++i) bias[i] = (rand() % 2000 - 1000) * 1e-4f;
    for (size_t i = 0; i < lg.size(); ++i) {
      // a third of the problems are quantized hard so exact ties (equal keys) occur, the rest are continuous
      const int pb = (int)(i / ((size_t)M * 256));
      float v = (rand() / (float)RAND_MAX - 0.5f) * 8.f;
      if (pb % 3 == 0) v = (float)((rand() % 9) - 4);
      lg[i] = v;
    }
    if (M == 1) for (int i = 0; i < 256; ++i) bias[i] = (i % 3 == 0) ? 0.f : bias[i];
    float *d_lg, *d_b, *d_w[2];
    int *d_id[2], *d_li[2];
    long long* d_c[2];
    CK(cudaMalloc(&d_lg, lg.size() * 4));
    CK(cudaMalloc(&d_b, 1024));
    CK(cudaMemcpy(d_lg, lg.data(), lg.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_b, bias.data(), 1024, cudaMemcpyHostToDevice));
    for (int v = 0; v < 2; ++v) {
      CK(cudaMalloc(&d_id[v], (size_t)P * M * 8 * 4));
      CK(cudaMalloc(&d_li[v], (size_t)P * M * 8 * 4));
      CK(cudaMalloc(&d_w[v], (size_t)P * M * 8 * 4));
      CK(cudaMalloc(&d_c[v], (size_t)P * 8));
    }
    const int ls = 96;
    bench<false><<<P, 32>>>(d_lg, d_b, M, ls, d_id[0], d_li[0], d_w[0], d_c[0], 8);
    bench<true><<<P, 32>>>(d_lg, d_b, M, ls, d_id[1], d_li[1], d_w[1], d_c[1], 8);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    std::vector<int> ia((size_t)P * M * 8), ib(ia.size()), la(ia.size()), lb(ia.size());
    std::vector<float> wa(ia.size()), wb(ia.size());
    std::vector<long long> ca(P), cb(P);
    CK(cudaMemcpy(ia.data(), d_id[0], ia.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(ib.data(), d_id[1], ia.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(la.data(), d_li[0], ia.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(lb.data(), d_li[1], ia.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(wa.data(), d_w[0], ia.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(wb.data(), d_w[1], ia.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(ca.data(), d_c[0], P * 8, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(cb.data(), d_c[1], P * 8, cudaMemcpyDeviceToHost));
    long long bad = 0;
    for (size_t i = 0; i < ia.size(); ++i)
      if (ia[i] != ib[i] || la[i] != lb[i] || memcmp(&wa[i], &wb[i], 4) != 0) ++bad;
    total_bad += bad;
    std::vector<long long> sa(ca), sb(cb);
    std::sort(sa.begin(), sa.end());
    std::sort(sb.begin(), sb.end());
    printf("T%d (tokens per warp): cycles per call median A %lld  B %lld  (B/A %.3f); id/lid/wt mismatches %lld of %zu\n",
           M, sa[P / 2], sb[P / 2], (double)sb[P / 2] / sa[P / 2], bad, ia.size());
    cudaFree(d_lg); cudaFree(d_b);
    for (int v = 0; v < 2; ++v) { cudaFree(d_id[v]); cudaFree(d_li[v]); cudaFree(d_w[v]); cudaFree(d_c[v]); }
  }
  printf(total_bad == 0 ? "RR_BENCH BIT-IDENTICAL OK\n" : "RR_BENCH MISMATCH\n");
  return total_bad == 0 ? 0 : 1;
}
