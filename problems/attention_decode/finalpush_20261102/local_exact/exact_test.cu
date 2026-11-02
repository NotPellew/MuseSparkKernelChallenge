#include <cstdio>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#define OKC_PACK4 0
__device__ __forceinline__ float qk_bf16_rn(float x) {
  return __bfloat162float(__float2bfloat16_rn(x));
}
__device__ __forceinline__ void qk_bf16_rn2(float& a, float& b) {
  const float2 f = __bfloat1622float2(__floats2bfloat162_rn(a, b));
  a = f.x;
  b = f.y;
}
__device__ __forceinline__ uint8_t to_e4m3(float x) {
  return (uint8_t)__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
}
__device__ __forceinline__ uint32_t e4m3x4f(float x0, float x1, float x2, float x3) {
#if OKC_PACK4
  // both halves packed in PTX (mov.b32 {lo, hi}): ptxas can place the two conversions in one register's halves
  // instead of a shift + or
  uint32_t r;
  asm("{\n.reg .b16 l, h;\n"
      "cvt.rn.satfinite.e4m3x2.f32 l, %2, %1;\n"
      "cvt.rn.satfinite.e4m3x2.f32 h, %4, %3;\n"
      "mov.b32 %0, {l, h};\n}"
      : "=r"(r) : "f"(x0), "f"(x1), "f"(x2), "f"(x3));
  return r;
#else
  uint16_t lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(lo) : "f"(x0), "f"(x1));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(hi) : "f"(x2), "f"(x3));
  return (uint32_t)lo | ((uint32_t)hi << 16);
#endif
}
__device__ unsigned long long bad[4];
__device__ unsigned int first[4];
__global__ void t(uint32_t base) {
  const uint32_t u = base + blockIdx.x * blockDim.x + threadIdx.x;
  const float x = __uint_as_float(u);
  const float y = __uint_as_float(__brev(u));
  // T1
  float a = x, b = y;
  qk_bf16_rn2(a, b);
  float c = y, d = x;
  qk_bf16_rn2(c, d);
  const float rx = qk_bf16_rn(x), ry = qk_bf16_rn(y);
  if (__float_as_uint(a) != __float_as_uint(rx) || __float_as_uint(b) != __float_as_uint(ry) ||
      __float_as_uint(c) != __float_as_uint(ry) || __float_as_uint(d) != __float_as_uint(rx)) {
    if (atomicAdd(&bad[0], 1ull) == 0) first[0] = u;
  }
  // T2
  if (__float_as_uint(qk_bf16_rn(rx)) != __float_as_uint(rx)) { if (atomicAdd(&bad[1], 1ull) == 0) first[1] = u; }
  // T3: x in every lane of e4m3x4f, the other lanes y
  const uint32_t w0 = e4m3x4f(x, y, y, y), w1 = e4m3x4f(y, x, y, y), w2 = e4m3x4f(y, y, x, y), w3 = e4m3x4f(y, y, y, x);
  const uint32_t ex = to_e4m3(x), ey = to_e4m3(y);
  const uint32_t want0 = ex | (ey << 8) | (ey << 16) | (ey << 24), want1 = ey | (ex << 8) | (ey << 16) | (ey << 24);
  const uint32_t want2 = ey | (ey << 8) | (ex << 16) | (ey << 24), want3 = ey | (ey << 8) | (ey << 16) | (ex << 24);
  if (w0 != want0 || w1 != want1 || w2 != want2 || w3 != want3) { if (atomicAdd(&bad[2], 1ull) == 0) first[2] = u; }
  // T4: hard3_pf's F5 writer (pairs, then e4m3x4f) vs hard3_p's (per element)
  float p0 = x, p1 = y;
  qk_bf16_rn2(p0, p1);
  const uint32_t wf = e4m3x4f(p0, p1, p1, p0);
  const uint32_t wp = (uint32_t)to_e4m3(qk_bf16_rn(x)) | ((uint32_t)to_e4m3(qk_bf16_rn(y)) << 8) |
                      ((uint32_t)to_e4m3(qk_bf16_rn(y)) << 16) | ((uint32_t)to_e4m3(qk_bf16_rn(x)) << 24);
  if (wf != wp) { if (atomicAdd(&bad[3], 1ull) == 0) first[3] = u; }
}
int main() {
  unsigned long long z[4] = {0, 0, 0, 0};
  cudaMemcpyToSymbol(bad, z, sizeof(z));
  const uint32_t per = 1u << 28;
  for (uint32_t s = 0; s < 16; ++s) t<<<per / 256, 256>>>(s * per);
  cudaError_t e = cudaDeviceSynchronize();
  if (e != cudaSuccess) { printf("CUDA error %s\n", cudaGetErrorString(e)); return 2; }
  unsigned long long h[4]; unsigned int f[4];
  cudaMemcpyFromSymbol(h, bad, sizeof(h));
  cudaMemcpyFromSymbol(f, first, sizeof(f));
  const char* nm[4] = {"T1 PF1 pair == per-element BF16", "T2 PF2 BF16 idempotent", "T3 PF3 e4m3x4f lanes == to_e4m3",
                       "T4 F5 paired chain == per-element chain"};
  int rc = 0;
  for (int i = 0; i < 4; ++i) {
    printf("%-42s patterns 2^32  mismatches %llu%s\n", nm[i], h[i], h[i] ? "" : "  PASS");
    if (h[i]) { printf("   first mismatch u=0x%08x\n", f[i]); rc = 1; }
  }
  return rc;
}
