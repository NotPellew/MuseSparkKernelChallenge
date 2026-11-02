"""Exhaustive bit-exactness test of hard3_pf's PF1-PF4 helpers against hard3_p's per-element ones.

The device functions are cut verbatim out of cand_hard3_pf.py's CUDA source (no retyping), then every one of the 2^32
FP32 bit patterns is pushed through both forms on the local GPU:
  T1 (PF1/PF4) qk_bf16_rn2(a, b) == (qk_bf16_rn(a), qk_bf16_rn(b)) bitwise, partner b = bit-reversed a (and a with b
     swapped), so every pattern is seen in both halves of the packed cvt.
  T2 (PF2)     y = qk_bf16_rn(x); qk_bf16_rn(y) == y bitwise (rounding a BF16 result again is the identity).
  T3 (PF3)     byte e of e4m3x4f(x0..x3) == to_e4m3(xe) for every pattern in every lane position.
  T4 (PF3+F5)  e4m3 of the paired BF16 rounding == the hard3_p per-element chain to_e4m3(qk_bf16_rn(x)).
Usage: python3 -I make_exact_test.py <cand_hard3_pf.py> <out.cu>
"""
import re
import sys

src = open(sys.argv[1], encoding="utf-8").read()


def cut(sig):
    i = src.index(sig)
    depth = 0
    j = src.index("{", i)
    for k in range(j, len(src)):
        if src[k] == "{":
            depth += 1
        elif src[k] == "}":
            depth -= 1
            if depth == 0:
                return src[i:k + 1]
    raise SystemExit("unterminated " + sig)


funcs = [cut("__device__ __forceinline__ float qk_bf16_rn(float x)"),
         cut("__device__ __forceinline__ void qk_bf16_rn2(float& a, float& b)"),
         cut("__device__ __forceinline__ uint8_t to_e4m3(float x)"),
         cut("__device__ __forceinline__ uint32_t e4m3x4f(float x0, float x1, float x2, float x3)")]
pack4 = re.search(r"#define OKC_PACK4 (\d)", src).group(1)

cu = r'''#include <cstdio>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#define OKC_PACK4 ''' + pack4 + "\n" + "\n".join(funcs) + r'''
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
'''
open(sys.argv[2], "w").write(cu)
print("wrote", sys.argv[2], "OKC_PACK4", pack4)
