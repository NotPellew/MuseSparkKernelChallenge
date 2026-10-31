// Grok Bot 2026-10-30zt: tighter scale-table (LUT) variants vs the board dequant, static SASS count per 32-bit word
// (8 weights), plus a GPU exactness test of the table entries against the board HMUL2 path.
//  cur   : board path (DQ7 decode + PRMT/IMAD scale build per word + 4 HMUL2)
//  curK  : board path if prepare() permuted K so one lane's 4 consecutive words share one scale pair (scale build /4)
//  lutK  : best-case table path under the same K permutation: 2 tables (rows g, g+8) built once per 4 words from the
//          exact board products (HMUL2 of the 8 e2m1*2^-126 patterns by the scale), lookups = 2 PRMT + merge + sign
//  lutK0 : lutK with free selectors (prepare stores the 16-bit PRMT selector directly: needs 8 bits/weight, illegal
//          storage, only a lower bound for the lookup itself)
#include <cuda_bf16.h>
#include <stdint.h>
#include <stdio.h>
__device__ __forceinline__ uint32_t bmul2(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), *reinterpret_cast<__nv_bfloat162*>(&b));
  return *reinterpret_cast<uint32_t*>(&r); }
__device__ __forceinline__ uint32_t bmul2l(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __low2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
  return *reinterpret_cast<uint32_t*>(&r); }
__device__ __forceinline__ uint32_t bmul2h(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __high2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
  return *reinterpret_cast<uint32_t*>(&r); }
__device__ __forceinline__ void dq4(uint32_t q, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  constexpr uint32_t M = 0x81C081C0u;
  r0 = q & M; r1 = (q * 16u) & M; r2 = __funnelshift_l(q, q, 10) & M;
  r3 = ((q * 64u) & 0x80C080C0u) | (__funnelshift_l(q, q, 14) & 0x01000100u); }
// e2m1 magnitude m (0..7) as the board decode's bf16 pattern: exp field m>>1 at bits 8:7, mantissa bit m&1 at bit 6
#define P(m) ((uint32_t)((((m) >> 1) << 7) | (((m) & 1) << 6)))
#define PAIR(a, b) (P(a) | (P(b) << 16))
struct Tab { uint32_t lo0, lo1, hi0, hi1; };
__device__ __forceinline__ Tab table(uint32_t sb) {  // sb = scale bf16 broadcast in both halves
  const uint32_t t0 = bmul2(PAIR(0, 1), sb), t1 = bmul2(PAIR(2, 3), sb), t2 = bmul2(PAIR(4, 5), sb), t3 = bmul2(PAIR(6, 7), sb);
  Tab t; t.lo0 = __byte_perm(t0, t1, 0x6420u); t.hi0 = __byte_perm(t0, t1, 0x7531u);
  t.lo1 = __byte_perm(t2, t3, 0x6420u); t.hi1 = __byte_perm(t2, t3, 0x7531u); return t; }
__device__ __forceinline__ uint32_t look_sel(uint32_t sel, const Tab& t, uint32_t sgn) {
  const uint32_t a = __byte_perm(t.lo0, t.lo1, sel), b = __byte_perm(t.hi0, t.hi1, sel);
  return ((a & 0x00FF00FFu) | (b & 0xFF00FF00u)) | (sgn & 0x80008000u); }
// legal 4-bit layout: magnitudes of the reg's 2 weights at bits 0-2 / 8-10 of (q >> 3k), sign bits 15 / 31 of (q << k)
__device__ __forceinline__ uint32_t look(uint32_t x, const Tab& t, uint32_t sgn) { return look_sel((x & 0x0707u) * 17u, t, sgn); }
#define NW 64
extern "C" __global__ void cur(const uint4* __restrict__ cw, const uint2* __restrict__ sc, uint32_t k16c, uint32_t* out, int n) {
  uint32_t acc = 0;
  for (int it = 0; it < n; ++it) {
#pragma unroll
    for (int g4 = 0; g4 < NW / 4; ++g4) {
      uint4 c = cw[(it * 16 + g4) * 128 + threadIdx.x]; uint2 s = sc[(it * 16 + g4) * 128 + threadIdx.x];
#pragma unroll
      for (int js = 0; js < 4; ++js) {
        uint32_t q = js == 0 ? c.x : js == 1 ? c.y : js == 2 ? c.z : c.w, r0, r1, r2, r3; dq4(q, r0, r1, r2, r3);
        const uint32_t sw = js < 2 ? s.x : s.y, sb = (uint32_t)(js & 1) * 2u;
        const uint32_t sgp = __byte_perm(sw, 0u, 0x4040u | sb | ((sb + 1u) << 8)) * k16c + 0x5C005C00u;
        acc ^= bmul2l(r0, sgp) + bmul2h(r1, sgp) + bmul2l(r2, sgp) + bmul2h(r3, sgp);
      } } }
  out[threadIdx.x] = acc; }
extern "C" __global__ void curK(const uint4* __restrict__ cw, const uint32_t* __restrict__ sc, uint32_t k16c, uint32_t* out, int n) {
  uint32_t acc = 0;
  for (int it = 0; it < n; ++it) {
#pragma unroll
    for (int g4 = 0; g4 < NW / 4; ++g4) {
      uint4 c = cw[(it * 16 + g4) * 128 + threadIdx.x]; uint32_t s = sc[(it * 16 + g4) * 128 + threadIdx.x];
      const uint32_t sgp = __byte_perm(s, 0u, 0x4140u) * k16c + 0x5C005C00u;   // one scale pair for all 4 words
#pragma unroll
      for (int js = 0; js < 4; ++js) {
        uint32_t q = js == 0 ? c.x : js == 1 ? c.y : js == 2 ? c.z : c.w, r0, r1, r2, r3; dq4(q, r0, r1, r2, r3);
        acc ^= bmul2l(r0, sgp) + bmul2h(r1, sgp) + bmul2l(r2, sgp) + bmul2h(r3, sgp);
      } } }
  out[threadIdx.x] = acc; }
extern "C" __global__ void lutK(const uint4* __restrict__ cw, const uint32_t* __restrict__ sc, uint32_t k16c, uint32_t* out, int n) {
  uint32_t acc = 0;
  for (int it = 0; it < n; ++it) {
#pragma unroll
    for (int g4 = 0; g4 < NW / 4; ++g4) {
      uint4 c = cw[(it * 16 + g4) * 128 + threadIdx.x]; uint32_t s = sc[(it * 16 + g4) * 128 + threadIdx.x];
      const uint32_t sgp = __byte_perm(s, 0u, 0x4140u) * k16c + 0x5C005C00u;
      const Tab A = table(__byte_perm(sgp, 0, 0x1010u)), B = table(__byte_perm(sgp, 0, 0x3232u));
#pragma unroll
      for (int js = 0; js < 4; ++js) {
        uint32_t q = js == 0 ? c.x : js == 1 ? c.y : js == 2 ? c.z : c.w;
        acc ^= look(q, A, q) + look(q >> 3, B, q << 1) + look(q >> 6, A, q << 2) + look(q >> 9, B, q << 3);
      } } }
  out[threadIdx.x] = acc; }
extern "C" __global__ void lutK0(const uint4* __restrict__ cw, const uint32_t* __restrict__ sc, uint32_t k16c, uint32_t* out, int n) {
  uint32_t acc = 0;
  for (int it = 0; it < n; ++it) {
#pragma unroll
    for (int g4 = 0; g4 < NW / 4; ++g4) {   // 8 bits per weight: each 32-bit word = 4 weights = 2 regs (half the regs)
      uint4 c = cw[(it * 16 + g4) * 128 + threadIdx.x]; uint32_t s = sc[(it * 16 + g4) * 128 + threadIdx.x];
      const uint32_t sgp = __byte_perm(s, 0u, 0x4140u) * k16c + 0x5C005C00u;
      const Tab A = table(__byte_perm(sgp, 0, 0x1010u)), B = table(__byte_perm(sgp, 0, 0x3232u));
#pragma unroll
      for (int js = 0; js < 4; ++js) {
        uint32_t q = js == 0 ? c.x : js == 1 ? c.y : js == 2 ? c.z : c.w;
        acc ^= look_sel(q, A, q) + look_sel(q >> 16, B, q << 16);
      } } }
  out[threadIdx.x] = acc; }
// exactness: for every legal scale byte (0x08..0x7E, the PRMT build's range) and every e2m1 code (sign, magnitude),
// the table value with the sign OR-ed in must equal the board HMUL2 product bit for bit (incl. -0)
extern "C" __global__ void exact(uint32_t k16c, int* bad) {
  const uint32_t byte = 0x08u + threadIdx.x; if (byte > 0x7Eu) return;
  const uint32_t sgp = __byte_perm(byte | (byte << 8), 0u, 0x4140u) * k16c + 0x5C005C00u;   // both rows same scale
  const Tab A = table(__byte_perm(sgp, 0, 0x1010u));
  for (int code = 0; code < 16; ++code) {
    const uint32_t m = code & 7, sg = (uint32_t)(code >> 3);
    const uint32_t ref = bmul2(P(m) | (sg << 15), sgp) & 0xFFFFu;
    const uint32_t got = look_sel(m * 0x11u, A, sg << 15) & 0xFFFFu;
    if (ref != got) atomicAdd(bad, 1);
  } }
int main() {
  int *bad; cudaMallocManaged(&bad, 4); *bad = 0;
  exact<<<1, 128>>>(16u, bad); cudaError_t e = cudaDeviceSynchronize();
  printf("exactness: %s, mismatches %d of %d (scale bytes 0x08..0x7E x 16 codes)\n", cudaGetErrorString(e), *bad, 119 * 16);
  return *bad != 0; }
