#include <cstdio>
#include <cstdint>
#include <cuda_bf16.h>
__device__ __forceinline__ float bf16r(float x) {
  return __bfloat162float(__float2bfloat16_rn(x));
}
__device__ __forceinline__ void bf16r2(float& a, float& b) {
  const float2 r = __bfloat1622float2(__floats2bfloat162_rn(a, b));
  a = r.x;
  b = r.y;
}
struct SArr { const float* cs; const float* sn; };
struct PArr { int rope; };
__device__ __noinline__ void b2_old(float* xio, float r, SArr S, PArr p, int j, int q4) {
  float x[16];
#pragma unroll
  for (int e = 0; e < 16; ++e) x[e] = xio[e];
#pragma unroll
      for (int e = 0; e < 16; ++e) x[e] = bf16r(x[e] * r);
      if (p.rope) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const int i = q4 * 8 + e;
          const float c = S.cs[j * 32 + i], sn = S.sn[j * 32 + i];
          const float a0 = x[2 * e], a1 = x[2 * e + 1];
          x[2 * e] = a0 * c - a1 * sn;
          x[2 * e + 1] = a0 * sn + a1 * c;
        }
      }
      for (int e = 0; e < 16; ++e) x[e] = bf16r(x[e]);

#pragma unroll
  for (int e = 0; e < 16; ++e) xio[e] = x[e];
}
__device__ __noinline__ void b2_new(float* xio, float r, SArr S, PArr p, int j, int q4) {
  float x[16];
#pragma unroll
  for (int e = 0; e < 16; ++e) x[e] = xio[e];
#pragma unroll
      for (int e = 0; e < 16; ++e) x[e] *= r;
#pragma unroll
      for (int e = 0; e < 8; ++e) bf16r2(x[2 * e], x[2 * e + 1]);
      if (p.rope) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const int i = q4 * 8 + e;
          const float c = S.cs[j * 32 + i], sn = S.sn[j * 32 + i];
          const float a0 = x[2 * e], a1 = x[2 * e + 1];
          x[2 * e] = a0 * c - a1 * sn;
          x[2 * e + 1] = a0 * sn + a1 * c;
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) bf16r2(x[2 * e], x[2 * e + 1]);   // (no RoPE: x is already B(x))
      }

#pragma unroll
  for (int e = 0; e < 16; ++e) xio[e] = x[e];
}
__device__ __noinline__ void b3_old(float* xio, float r, SArr S, PArr p, int j, int partL) {
  float x[8];
#pragma unroll
  for (int e = 0; e < 8; ++e) x[e] = xio[e];
#pragma unroll
    for (int e = 0; e < 8; ++e) x[e] = bf16r(x[e] * r);
    if (p.rope) {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int i = partL * 4 + e;
        const float c = S.cs[j * 32 + i], sn = S.sn[j * 32 + i];
        const float a0 = x[2 * e], a1 = x[2 * e + 1];
        x[2 * e] = a0 * c - a1 * sn;
        x[2 * e + 1] = a0 * sn + a1 * c;
      }
    }
    for (int e = 0; e < 8; ++e) x[e] = bf16r(x[e]);

#pragma unroll
  for (int e = 0; e < 8; ++e) xio[e] = x[e];
}
__device__ __noinline__ void b3_new(float* xio, float r, SArr S, PArr p, int j, int partL) {
  float x[8];
#pragma unroll
  for (int e = 0; e < 8; ++e) x[e] = xio[e];
#pragma unroll
    for (int e = 0; e < 8; ++e) x[e] *= r;
#pragma unroll
    for (int e = 0; e < 4; ++e) bf16r2(x[2 * e], x[2 * e + 1]);
    if (p.rope) {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int i = partL * 4 + e;
        const float c = S.cs[j * 32 + i], sn = S.sn[j * 32 + i];
        const float a0 = x[2 * e], a1 = x[2 * e + 1];
        x[2 * e] = a0 * c - a1 * sn;
        x[2 * e + 1] = a0 * sn + a1 * c;
      }
#pragma unroll
      for (int e = 0; e < 4; ++e) bf16r2(x[2 * e], x[2 * e + 1]);   // (no RoPE: x is already B(x))
    }

#pragma unroll
  for (int e = 0; e < 8; ++e) xio[e] = x[e];
}
__device__ __noinline__ void b4_old(float* xio, float r, SArr S, PArr p, int jj, int partL, bool live) {
  float x[8];
#pragma unroll
  for (int e = 0; e < 8; ++e) x[e] = xio[e];
#pragma unroll
        for (int e = 0; e < 8; ++e) x[e] = bf16r(x[e] * r);
        if (p.rope && live) {
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const int i = partL * 4 + e;
            const float c = S.cs[jj * 32 + i], sn = S.sn[jj * 32 + i];
            const float a0 = x[2 * e], a1 = x[2 * e + 1];
            x[2 * e] = a0 * c - a1 * sn;
            x[2 * e + 1] = a0 * sn + a1 * c;
          }
        }
        for (int e = 0; e < 8; ++e) x[e] = bf16r(x[e]);

#pragma unroll
  for (int e = 0; e < 8; ++e) xio[e] = x[e];
}
__device__ __noinline__ void b4_new(float* xio, float r, SArr S, PArr p, int jj, int partL, bool live) {
  float x[8];
#pragma unroll
  for (int e = 0; e < 8; ++e) x[e] = xio[e];
#pragma unroll
        for (int e = 0; e < 8; ++e) x[e] *= r;
#pragma unroll
        for (int e = 0; e < 4; ++e) bf16r2(x[2 * e], x[2 * e + 1]);
        if (p.rope && live) {
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const int i = partL * 4 + e;
            const float c = S.cs[jj * 32 + i], sn = S.sn[jj * 32 + i];
            const float a0 = x[2 * e], a1 = x[2 * e + 1];
            x[2 * e] = a0 * c - a1 * sn;
            x[2 * e + 1] = a0 * sn + a1 * c;
          }
#pragma unroll
          for (int e = 0; e < 4; ++e) bf16r2(x[2 * e], x[2 * e + 1]);   // (no RoPE or a dead row: x is already B(x))
        }

#pragma unroll
  for (int e = 0; e < 8; ++e) xio[e] = x[e];
}
__device__ __noinline__ void b5_old(float* xio, float inv) {
  const float4 a = make_float4(xio[0], xio[1], xio[2], xio[3]);
      float y[4] = {bf16r(a.x * inv), bf16r(a.y * inv), bf16r(a.z * inv), bf16r(a.w * inv)};

#pragma unroll
  for (int e = 0; e < 4; ++e) xio[e] = y[e];
}
__device__ __noinline__ void b5_new(float* xio, float inv) {
  const float4 a = make_float4(xio[0], xio[1], xio[2], xio[3]);
      float y[4] = {a.x * inv, a.y * inv, a.z * inv, a.w * inv};
      bf16r2(y[0], y[1]);
      bf16r2(y[2], y[3]);

#pragma unroll
  for (int e = 0; e < 4; ++e) xio[e] = y[e];
}
__device__ __noinline__ void b6_old(float* xio, float inv) {
  float4 xa[1], xb[1];
  const int u = 0;
  xa[0] = make_float4(xio[0], xio[1], xio[2], xio[3]);
  xb[0] = make_float4(xio[4], xio[5], xio[6], xio[7]);
      float y[8] = {bf16r(xa[u].x * inv), bf16r(xa[u].y * inv), bf16r(xa[u].z * inv), bf16r(xa[u].w * inv),
                    bf16r(xb[u].x * inv), bf16r(xb[u].y * inv), bf16r(xb[u].z * inv), bf16r(xb[u].w * inv)};

#pragma unroll
  for (int e = 0; e < 8; ++e) xio[e] = y[e];
}
__device__ __noinline__ void b6_new(float* xio, float inv) {
  float4 xa[1], xb[1];
  const int u = 0;
  xa[0] = make_float4(xio[0], xio[1], xio[2], xio[3]);
  xb[0] = make_float4(xio[4], xio[5], xio[6], xio[7]);
      float y[8] = {xa[u].x * inv, xa[u].y * inv, xa[u].z * inv, xa[u].w * inv,
                    xb[u].x * inv, xb[u].y * inv, xb[u].z * inv, xb[u].w * inv};
#pragma unroll
      for (int e = 0; e < 4; ++e) bf16r2(y[2 * e], y[2 * e + 1]);

#pragma unroll
  for (int e = 0; e < 8; ++e) xio[e] = y[e];
}
__device__ __noinline__ void b7a_old(float* xio, float inv) {
  float y[8];
#pragma unroll
  for (int e = 0; e < 8; ++e) y[e] = xio[e];
  float ss = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) { y[e] = bf16r(y[e] * inv); ss += y[e] * y[e]; }

#pragma unroll
  for (int e = 0; e < 8; ++e) xio[e] = y[e];
  xio[8] = ss;
}
__device__ __noinline__ void b7a_new(float* xio, float inv) {
  float y[8];
#pragma unroll
  for (int e = 0; e < 8; ++e) y[e] = xio[e];
  float ss = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) y[e] *= inv;
#pragma unroll
      for (int e = 0; e < 4; ++e) bf16r2(y[2 * e], y[2 * e + 1]);
#pragma unroll
      for (int e = 0; e < 8; ++e) ss += y[e] * y[e];

#pragma unroll
  for (int e = 0; e < 8; ++e) xio[e] = y[e];
  xio[8] = ss;
}
__device__ __noinline__ void b7b_old(float* xio, float inv) {
  float y[8];
#pragma unroll
  for (int e = 0; e < 8; ++e) y[e] = xio[e];
  float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) { y[e] = bf16r(y[e] * inv); ss += y[e] * y[e]; }

#pragma unroll
  for (int e = 0; e < 8; ++e) xio[e] = y[e];
  xio[8] = ss;
}
__device__ __noinline__ void b7b_new(float* xio, float inv) {
  float y[8];
#pragma unroll
  for (int e = 0; e < 8; ++e) y[e] = xio[e];
  float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) y[e] *= inv;
#pragma unroll
    for (int e = 0; e < 4; ++e) bf16r2(y[2 * e], y[2 * e + 1]);
#pragma unroll
    for (int e = 0; e < 8; ++e) ss += y[e] * y[e];

#pragma unroll
  for (int e = 0; e < 8; ++e) xio[e] = y[e];
  xio[8] = ss;
}

__device__ unsigned long long bad[16];
__device__ __forceinline__ uint32_t mix(uint32_t x) { x ^= x >> 16; x *= 0x7feb352dU; x ^= x >> 15; x *= 0x846ca68bU; x ^= x >> 16; return x; }
__device__ __forceinline__ float rnd(uint32_t h) {
  // random bit patterns (1/4), wide-range finite values (1/2), specials (1/4)
  const uint32_t k = h & 3u, m = mix(h);
  if (k == 0) return __uint_as_float(m);
  if (k == 3) {
    const uint32_t s = m & 7u;
    const float sp[8] = {0.f, -0.f, 1.17549435e-38f, -1.4e-45f, 3.0e38f, -INFINITY, INFINITY, __uint_as_float(0x7fc00001u)};
    return sp[s];
  }
  const float mag = __uint_as_float(((m >> 9) & 0x007fffffu) | (((m % 120u) + 67u) << 23));  // 2^-60 .. 2^59
  return (m & 1u) ? -mag : mag;
}
__global__ void eh(uint32_t base) {   // E1 / E2 over all patterns
  const uint32_t u = base + blockIdx.x * blockDim.x + threadIdx.x;
  const float x = __uint_as_float(u), y = __uint_as_float(__brev(u));
  float a = x, b = y, c = y, d = x;
  bf16r2(a, b);
  bf16r2(c, d);
  const float rx = bf16r(x), ry = bf16r(y);
  if (__float_as_uint(a) != __float_as_uint(rx) || __float_as_uint(b) != __float_as_uint(ry) ||
      __float_as_uint(c) != __float_as_uint(ry) || __float_as_uint(d) != __float_as_uint(rx)) atomicAdd(&bad[0], 1ull);
  if (__float_as_uint(bf16r(rx)) != __float_as_uint(rx)) atomicAdd(&bad[1], 1ull);
}
__global__ void bt(uint32_t base, int which) {
  const uint32_t id = base + blockIdx.x * blockDim.x + threadIdx.x;
  uint32_t h = mix(id * 2654435761u + (uint32_t)which * 97u);
  float in[16], o1[16], o2[16];
#pragma unroll
  for (int e = 0; e < 16; ++e) { h = mix(h + e); in[e] = rnd(h); o1[e] = in[e]; o2[e] = in[e]; }
  h = mix(h);
  float r = rnd(h);
  if ((h >> 8) % 3 == 0) r = __uint_as_float(((mix(h) >> 9) & 0x7fffff) | (127u << 23));  // r in [1, 2)
  __shared__ float cs[512], sn[512];
  for (int i = threadIdx.x; i < 512; i += blockDim.x) { const float t = 0.37f * i + 0.011f * (base >> 20); cs[i] = __cosf(t); sn[i] = __sinf(t); }
  __syncthreads();
  SArr S{cs, sn};
  PArr p{(int)((h >> 4) & 1u)};
  const int j = (h >> 5) & 7, q4 = (h >> 8) & 3, partL = (h >> 10) & 7;
  const bool live = (h >> 13) & 1u;
  int nout = 16;
  switch (which) {
    case 2: b2_old(o1, r, S, p, j, q4); b2_new(o2, r, S, p, j, q4); break;
    case 3: b3_old(o1, r, S, p, j, partL); b3_new(o2, r, S, p, j, partL); nout = 8; break;
    case 4: b4_old(o1, r, S, p, j, partL, live); b4_new(o2, r, S, p, j, partL, live); nout = 8;
            if (!live) nout = 0; break;   // dead K rows are never stored (the kernel checks live before writing)
    case 5: b5_old(o1, r); b5_new(o2, r); nout = 4; break;
    case 6: b6_old(o1, r); b6_new(o2, r); nout = 8; break;
    case 7: b7a_old(o1, r); b7a_new(o2, r); nout = 9; break;
    case 8: b7b_old(o1, r); b7b_new(o2, r); nout = 9; break;
  }
  for (int e = 0; e < nout; ++e)
    if (__float_as_uint(o1[e]) != __float_as_uint(o2[e])) { atomicAdd(&bad[which], 1ull); break; }
}
int main() {
  unsigned long long z[16] = {0};
  cudaMemcpyToSymbol(bad, z, sizeof(z));
  const uint32_t per = 1u << 28;
  for (uint32_t s = 0; s < 16; ++s) eh<<<per / 256, 256>>>(s * per);
  for (int w = 2; w <= 8; ++w)
    for (uint32_t s = 0; s < 4; ++s) bt<<<(1u << 22) / 256, 256>>>(s << 22, w);
  cudaError_t e = cudaDeviceSynchronize();
  if (e != cudaSuccess) { printf("CUDA error %s\n", cudaGetErrorString(e)); return 2; }
  unsigned long long b[16];
  cudaMemcpyFromSymbol(b, bad, sizeof(b));
  const char* names[9] = {"E1 bf16r2 == per-element bf16r (2^32, both halves)", "E2 bf16r idempotent (2^32)",
                          "B2 A2 q_len-8 Q pass (2^24 inputs)", "B3 A3 generic Q pass (2^24)",
                          "B4 A4 new-K pass, live rows (2^24)", "B5 A5 finalize y[4] (2^24)", "B6 A6 finalize y[8] (2^24)",
                          "B7a A7 finalize loop + ss, 6-space sites (2^24)", "B7b A7 finalize loop + ss, 4-space site (2^24)"};
  int fail = 0;
  for (int i = 0; i < 9; ++i) {
    printf("%-58s mismatches %llu  %s\n", names[i], b[i], b[i] ? "FAIL" : "PASS");
    fail |= b[i] != 0;
  }
  return fail;
}
