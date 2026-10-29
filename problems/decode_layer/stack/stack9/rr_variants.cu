#include <cstdio>
#include <cstring>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>
__device__ __forceinline__ unsigned np_rr_key(float v) { const unsigned u = __float_as_uint(v); return (u & 0x80000000u) ? ~u : (u | 0x80000000u); }

// the compiler's own fast path of 1.f / y (MUFU.RCP + 2 FFMA), taken by div.rn when y's exponent is in range
__device__ __forceinline__ bool np_rcp_fast_ok(float y) {
  return ((__float_as_uint(y) + 0x1800000u) & 0x7f800000u) > 0x1ffffffu;
}
__device__ __forceinline__ float np_rcp_fast(float y) {
  float r, e, n;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(y));
  asm("fma.rn.f32 %0, %1, %2, 0fBF800000;" : "=f"(e) : "f"(y), "f"(r));
  asm("neg.ftz.f32 %0, %1;" : "=f"(n) : "f"(e));
  asm("fma.rn.f32 %0, %1, %2, %1;" : "=f"(r) : "f"(r), "f"(n));
  return r;
}
// V: 0 original; 1 frcp sigmoid; 2 frcp + lazy top-2 rounds
template <int V>
__device__ __forceinline__ void route(const float* lg, const float* bias, int* ids, float* wts) {
  const int lane = threadIdx.x & 31;
  float bj[8], cur[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) { bj[j] = __ldg(bias + j * 32 + lane); cur[j] = __ldcg(lg + j * 32 + lane); }
  float sc[8]; unsigned k[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const float y = 1.f + __expf(-cur[j] * 0.1767766952966369f);
    if (V < 3) { sc[j] = V == 0 ? 1.f / y : __frcp_rn(y); k[j] = np_rr_key(sc[j] + bj[j]); }
    else sc[j] = y;
  }
  if (V >= 3) {
    bool ok = true;
#pragma unroll
    for (int j = 0; j < 8; ++j) ok &= np_rcp_fast_ok(sc[j]);
    if (__all_sync(0xffffffffu, ok)) {
#pragma unroll
      for (int j = 0; j < 8; ++j) sc[j] = np_rcp_fast(sc[j]);
    } else {
#pragma unroll
      for (int j = 0; j < 8; ++j) sc[j] = 1.f / sc[j];
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) k[j] = np_rr_key(sc[j] + bj[j]);
  }
  int myid = 0; float myw = 0.f;
  if (V == 3) {
#pragma unroll 1
    for (int kk = 0; kk < 8; ++kk) {
      // tree max over (key, j, sc): the left (lower j) side wins unless the right key is strictly larger
      unsigned k01, k23, k45, k67, k03, k47, b; int j01, j23, j45, j67, j03, j47, jb; float s01, s23, s45, s67, s03, s47, sv;
#define NP_T(ka, ja, sa, kb, jb_, sb, ko, jo, so) { const bool r_ = kb > ka; ko = r_ ? kb : ka; jo = r_ ? jb_ : ja; so = r_ ? sb : sa; }
      NP_T(k[0], 0, sc[0], k[1], 1, sc[1], k01, j01, s01) NP_T(k[2], 2, sc[2], k[3], 3, sc[3], k23, j23, s23)
      NP_T(k[4], 4, sc[4], k[5], 5, sc[5], k45, j45, s45) NP_T(k[6], 6, sc[6], k[7], 7, sc[7], k67, j67, s67)
      NP_T(k01, j01, s01, k23, j23, s23, k03, j03, s03) NP_T(k45, j45, s45, k67, j67, s67, k47, j47, s47)
      NP_T(k03, j03, s03, k47, j47, s47, b, jb, sv)
#undef NP_T
      const unsigned m = __reduce_max_sync(0xffffffffu, b);
      const unsigned e = __reduce_min_sync(0xffffffffu, b == m ? (unsigned)(jb * 32 + lane) : 0xffffu);
      const float val = __shfl_sync(0xffffffffu, sv, (int)(e & 31u));
      const bool win = e == (unsigned)(jb * 32 + lane);
#pragma unroll
      for (int j = 0; j < 8; ++j) if (win && j == jb) k[j] = 0u;
      if (lane == kk) { myid = (int)e; myw = val; }
    }
  } else if (V == 4) {
#pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
      // tree max over (key, j, sc): the left (lower j) side wins unless the right key is strictly larger
      unsigned k01, k23, k45, k67, k03, k47, b; int j01, j23, j45, j67, j03, j47, jb; float s01, s23, s45, s67, s03, s47, sv;
#define NP_T(ka, ja, sa, kb, jb_, sb, ko, jo, so) { const bool r_ = kb > ka; ko = r_ ? kb : ka; jo = r_ ? jb_ : ja; so = r_ ? sb : sa; }
      NP_T(k[0], 0, sc[0], k[1], 1, sc[1], k01, j01, s01) NP_T(k[2], 2, sc[2], k[3], 3, sc[3], k23, j23, s23)
      NP_T(k[4], 4, sc[4], k[5], 5, sc[5], k45, j45, s45) NP_T(k[6], 6, sc[6], k[7], 7, sc[7], k67, j67, s67)
      NP_T(k01, j01, s01, k23, j23, s23, k03, j03, s03) NP_T(k45, j45, s45, k67, j67, s67, k47, j47, s47)
      NP_T(k03, j03, s03, k47, j47, s47, b, jb, sv)
#undef NP_T
      const unsigned m = __reduce_max_sync(0xffffffffu, b);
      const unsigned msk = __ballot_sync(0xffffffffu, b == m);
      unsigned e;
      float val;
      if ((msk & (msk - 1u)) == 0u) {   // one holder (the common case): it is the winner, its (jb, sv) by shuffle
        const int wl = __ffs(msk) - 1;
        e = (unsigned)__shfl_sync(0xffffffffu, jb, wl) * 32u + (unsigned)wl;
        val = __shfl_sync(0xffffffffu, sv, wl);
      } else {                          // a tie: the lowest expert id, exactly as the original
        e = __reduce_min_sync(0xffffffffu, b == m ? (unsigned)(jb * 32 + lane) : 0xffffu);
        val = __shfl_sync(0xffffffffu, sv, (int)(e & 31u));
      }
      const bool win = e == (unsigned)(jb * 32 + lane);
#pragma unroll
      for (int j = 0; j < 8; ++j) if (win && j == jb) k[j] = 0u;
      if (lane == kk) { myid = (int)e; myw = val; }
    }
  } else if (V < 2) {
#pragma unroll 1
    for (int kk = 0; kk < 8; ++kk) {
      unsigned b = k[0]; int jb = 0;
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
  } else {
    // per lane: head (b, jb, sb) = max key, lowest j on ties (strict > in j order = the original's choice)
    unsigned b = k[0]; int jb = 0;
#pragma unroll
    for (int j = 1; j < 8; ++j) if (k[j] > b) { b = k[j]; jb = j; }
    float sb = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) if (j == jb) sb = sc[j];
#pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
      const unsigned m = __reduce_max_sync(0xffffffffu, b);
      const unsigned e = __reduce_min_sync(0xffffffffu, b == m ? (unsigned)(jb * 32 + lane) : 0xffffu);
      const float val = __shfl_sync(0xffffffffu, sb, (int)(e & 31u));
      if (lane == kk) { myid = (int)e; myw = val; }
      if ((e & 31u) == (unsigned)lane) {   // this lane's head was taken: remove it, find the next head
#pragma unroll
        for (int j = 0; j < 8; ++j) if (j == jb) k[j] = 0u;
        b = k[0]; jb = 0;
#pragma unroll
        for (int j = 1; j < 8; ++j) if (k[j] > b) { b = k[j]; jb = j; }
#pragma unroll
        for (int j = 0; j < 8; ++j) if (j == jb) sb = sc[j];
      }
    }
  }
  float ws = lane < 8 ? myw : 0.f;
#pragma unroll
  for (int o = 4; o; o >>= 1) ws += __shfl_xor_sync(0xffffffffu, ws, o);
  if (V >= 3) {
    const float d = ws + 1e-15f;
    const bool ok = lane >= 8 || np_rcp_fast_ok(d);
    float q;
    if (__all_sync(0xffffffffu, ok)) {   // myw / d = myw * (1/d)? NOT exact: keep a true division, fast path only below
      q = myw / d;
    } else q = myw / d;
    if (lane < 8) { ids[lane] = myid; wts[lane] = q; }
  } else if (lane < 8) { ids[lane] = myid; wts[lane] = myw / (ws + 1e-15f); }
}
template <int V>
__global__ void bench(const float* logits, const float* bias, int* ids, float* wts, long long* cyc, int P, int reps) {
  long long best = 1LL << 60;
  for (int r = 0; r < reps; ++r) {
    const int p = (blockIdx.x * reps + r) % P;
    __syncwarp(); const long long t0 = clock64();
    route<V>(logits + (size_t)p * 256, bias, ids + (size_t)p * 8, wts + (size_t)p * 8);
    __syncwarp(); const long long t1 = clock64();
    best = min(best, t1 - t0);
  }
  if (threadIdx.x == 0) cyc[blockIdx.x] = best;
}
__global__ void rcp_exh(unsigned lo, unsigned long long n, unsigned long long* bad, unsigned long long* tested) {
  unsigned long long b = 0, t = 0;
  for (unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x; i < n; i += (unsigned long long)gridDim.x * blockDim.x) {
    const float y = __uint_as_float(lo + (unsigned)i);
    if (!np_rcp_fast_ok(y)) continue;
    ++t;
    const float a = 1.f / y, f = np_rcp_fast(y);
    if (__float_as_uint(a) != __float_as_uint(f)) ++b;
  }
  atomicAdd(bad, b); atomicAdd(tested, t);
}
int main() {
  {   // exhaustive: every float bit pattern 0x00000000..0xFFFFFFFF that takes the fast path
    unsigned long long *db, *dt; cudaMalloc(&db, 8); cudaMalloc(&dt, 8); cudaMemset(db, 0, 8); cudaMemset(dt, 0, 8);
    rcp_exh<<<4096, 256>>>(0u, 1ull << 32, db, dt);   // exhaustive: all 2^32 bit patterns cudaDeviceSynchronize();
    unsigned long long hb_, ht_; cudaMemcpy(&hb_, db, 8, cudaMemcpyDeviceToHost); cudaMemcpy(&ht_, dt, 8, cudaMemcpyDeviceToHost);
    printf("RCP EXHAUSTIVE: %llu fast-path inputs (all float bit patterns), %llu differ from 1.f/y\n", ht_, hb_);
    if (hb_) return 1;
  }
  const int P = 65536;
  std::vector<float> h((size_t)P * 256), hb(256);
  srand(7);
  for (size_t i = 0; i < h.size(); ++i) { float v = (rand() / (float)RAND_MAX - 0.5f) * 16.f; if ((i / 256) % 3 == 0) v = (float)(rand() % 9 - 4); if ((i / 256) % 7 == 1) v *= 30.f; h[i] = v; }
  for (int i = 0; i < 256; ++i) hb[i] = (i % 4 == 0) ? 0.f : (rand() % 2000 - 1000) * 1e-4f;
  float *lg, *b; cudaMalloc(&lg, h.size() * 4); cudaMalloc(&b, 1024);
  cudaMemcpy(lg, h.data(), h.size() * 4, cudaMemcpyHostToDevice); cudaMemcpy(b, hb.data(), 1024, cudaMemcpyHostToDevice);
  std::vector<int> ids[5]; std::vector<float> wts[5]; long long med[5];
  for (int v = 0; v < 5; ++v) {
    int* di; float* dw; long long* dc;
    cudaMalloc(&di, (size_t)P * 32); cudaMalloc(&dw, (size_t)P * 32); cudaMalloc(&dc, 1024 * 8);
    // correctness pass: every problem once
    if (v == 0) bench<0><<<P, 32>>>(lg, b, di, dw, dc, P, 1); else if (v == 1) bench<1><<<P, 32>>>(lg, b, di, dw, dc, P, 1); else if (v == 2) bench<2><<<P, 32>>>(lg, b, di, dw, dc, P, 1); else if (v == 3) bench<3><<<P, 32>>>(lg, b, di, dw, dc, P, 1); else bench<4><<<P, 32>>>(lg, b, di, dw, dc, P, 1);
    ids[v].resize((size_t)P * 8); wts[v].resize((size_t)P * 8);
    cudaMemcpy(ids[v].data(), di, (size_t)P * 32, cudaMemcpyDeviceToHost); cudaMemcpy(wts[v].data(), dw, (size_t)P * 32, cudaMemcpyDeviceToHost);
    // timing pass: 1024 warps x 32 reps, best per warp, median over warps
    if (v == 0) bench<0><<<1024, 32>>>(lg, b, di, dw, dc, P, 32); else if (v == 1) bench<1><<<1024, 32>>>(lg, b, di, dw, dc, P, 32); else if (v == 2) bench<2><<<1024, 32>>>(lg, b, di, dw, dc, P, 32); else if (v == 3) bench<3><<<1024, 32>>>(lg, b, di, dw, dc, P, 32); else bench<4><<<1024, 32>>>(lg, b, di, dw, dc, P, 32);
    std::vector<long long> c(1024); cudaMemcpy(c.data(), dc, 1024 * 8, cudaMemcpyDeviceToHost); std::sort(c.begin(), c.end()); med[v] = c[512];
    if (cudaDeviceSynchronize() != cudaSuccess) { printf("CUDA ERROR\n"); return 1; }
  }
  int fail = 0;
  for (int v = 1; v < 5; ++v) {
    long long bad = 0;
    for (size_t i = 0; i < ids[0].size(); ++i) if (ids[v][i] != ids[0][i] || memcmp(&wts[v][i], &wts[0][i], 4)) ++bad;
    printf("V%d vs V0: %lld mismatches of %zu; cycles per token median V0 %lld  V%d %lld  (ratio %.3f)\n", v, bad, ids[0].size(), med[0], v, med[v], (double)med[v] / med[0]);
    fail |= bad != 0;
  }
  printf(fail ? "MISMATCH\n" : "BIT-IDENTICAL OK\n");
  return fail;
}
