#include <cstdio>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>
__device__ __forceinline__ unsigned np_rr_key(float v) { const unsigned u = __float_as_uint(v); return (u & 0x80000000u) ? ~u : (u | 0x80000000u); }
__global__ void seg(const float* logits, const float* bias, int* ids, float* wts, long long* out, int reps) {
  const int lane = threadIdx.x & 31;
  long long acc[5] = {0, 0, 0, 0, 0};
  for (int r = 0; r < reps; ++r) {
    const float* lg = logits + (size_t)(blockIdx.x * reps + r) % 4096 * 256;
    __syncwarp(); long long t0 = clock64();
    float bj[8], cur[8];
    for (int j = 0; j < 8; ++j) { bj[j] = __ldg(bias + j * 32 + lane); cur[j] = __ldcg(lg + j * 32 + lane); }
    float s = 0; for (int j = 0; j < 8; ++j) s += bj[j] + cur[j];
    if (s == 12345.f) ids[0] = 1;
    __syncwarp(); long long t1 = clock64();
    float sc[8]; unsigned k[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) { sc[j] = 1.f / (1.f + __expf(-cur[j] * 0.1767766952966369f)); k[j] = np_rr_key(sc[j] + bj[j]); }
    if (k[0] == 7u) ids[1] = 1;
    __syncwarp(); long long t2 = clock64();
    int myid = 0; float myw = 0.f;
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
    __syncwarp(); long long t3 = clock64();
    float ws = lane < 8 ? myw : 0.f;
    for (int o = 4; o; o >>= 1) ws += __shfl_xor_sync(0xffffffffu, ws, o);
    if (lane < 8) { ids[blockIdx.x * 8 + lane] = myid; wts[blockIdx.x * 8 + lane] = myw / (ws + 1e-15f); }
    __syncwarp(); long long t4 = clock64();
    acc[0] += t1 - t0; acc[1] += t2 - t1; acc[2] += t3 - t2; acc[3] += t4 - t3;
    // one round alone: a chain of 8 x (reduce_max -> reduce_min -> shfl) without the local loops
    unsigned x = k[1] | 1u;
    __syncwarp(); long long t5 = clock64();
#pragma unroll 1
    for (int kk = 0; kk < 8; ++kk) { unsigned m = __reduce_max_sync(0xffffffffu, x); unsigned e = __reduce_min_sync(0xffffffffu, m ^ lane); x = __shfl_sync(0xffffffffu, e, 0) + lane; }
    __syncwarp(); long long t6 = clock64();
    if (x == 3u) ids[2] = 1;
    acc[4] += t6 - t5;
  }
  if (lane == 0) for (int i = 0; i < 5; ++i) out[blockIdx.x * 5 + i] = acc[i] / reps;
}
int main() {
  const int B = 264; std::vector<float> h(4096 * 256), hb(256);
  for (auto& v : h) v = (rand() / (float)RAND_MAX - 0.5f) * 8.f; for (auto& v : hb) v = (rand() % 2000 - 1000) * 1e-4f;
  float *lg, *b, *w; int* id; long long* o;
  cudaMalloc(&lg, h.size() * 4); cudaMalloc(&b, 1024); cudaMalloc(&w, B * 8 * 4); cudaMalloc(&id, B * 8 * 4); cudaMalloc(&o, B * 5 * 8);
  cudaMemcpy(lg, h.data(), h.size() * 4, cudaMemcpyHostToDevice); cudaMemcpy(b, hb.data(), 1024, cudaMemcpyHostToDevice);
  seg<<<B, 32>>>(lg, b, id, w, o, 64); cudaDeviceSynchronize();
  std::vector<long long> r(B * 5); cudaMemcpy(r.data(), o, B * 5 * 8, cudaMemcpyDeviceToHost);
  const char* nm[5] = {"loads (bias+logits)", "sigmoid+key x8", "8 selection rounds", "ws reduce + stores", "bare chain 8x(redux max, redux min, shfl)"};
  for (int i = 0; i < 5; ++i) { std::vector<long long> v; for (int k = 0; k < B; ++k) v.push_back(r[k * 5 + i]); std::sort(v.begin(), v.end()); printf("%-45s median %lld cycles\n", nm[i], v[B / 2]); }
}
