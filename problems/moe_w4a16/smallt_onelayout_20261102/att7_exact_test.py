#!/usr/bin/env python3
"""Value identity of the p3_sow2 ATT7 patches A1-A7 (paired BF16 round trips). Local sm_120 GPU, never a timing.

  E1  exhaustive: bf16r2(a, b) == (bf16r(a), bf16r(b)) bitwise for all 2^32 FP32 patterns a, with b = bitreverse(a),
      in both argument positions (every pattern is seen in both halves of the packed cvt).
  E2  exhaustive: bf16r(bf16r(x)) == bf16r(x) bitwise for all 2^32 patterns (the post-RoPE rounding may be skipped
      when RoPE did not run).
  B2..B7  block identity: the OLD and NEW text of every rewritten block, cut verbatim from make_p3_sow2.P, compiled
      as device functions and run on 2^24 random inputs each (random bit patterns, wide-range values, zeros, signed
      zeros, subnormals, inf / NaN), rope on and off, live on and off; every output (x, y, ss) compared bitwise.
bf16r / bf16r2 are cut verbatim from the generated cand_keell_p3_sow2.py.

  OKC_SKIP_STALE_LOCK_CLEANUP=1 MAX_JOBS=1 OKC_MEM=4G dev/gpurun python3 -I att7_exact_test.py
"""
import os
import pathlib
import re
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_p3_sow2 as G  # noqa: E402

NVCC = "/tmp/okc_cuda_slot/bin/nvcc"
src = (G.DEC / "cand_keell_p3_sow2.py").read_text()


def cut(sig):
    i = src.index(sig)
    j = src.index("{", i)
    depth = 0
    for k in range(j, len(src)):
        if src[k] == "{":
            depth += 1
        elif src[k] == "}":
            depth -= 1
            if depth == 0:
                return src[i:k + 1]
    raise SystemExit("unterminated " + sig)


helpers = cut("__device__ __forceinline__ float bf16r(float x)") + "\n" + \
          cut("__device__ __forceinline__ void bf16r2(float& a, float& b)") + "\n"


def blk(name, idx=0):
    old, new, _ = G.P[name][idx]
    return old, new


def fn(tag, body, sig, pre, post):
    return f"__device__ __noinline__ void {tag}({sig}) {{\n{pre}\n{body}\n{post}\n}}\n"


S_DEF = "struct SArr { const float* cs; const float* sn; };\nstruct PArr { int rope; };\n"
cases = []
# B2 (A2): x[16], r, rope, S, j, q4
o, n = blk("A2")
sig = "float* xio, float r, SArr S, PArr p, int j, int q4"
pre = "  float x[16];\n#pragma unroll\n  for (int e = 0; e < 16; ++e) x[e] = xio[e];"
post = "#pragma unroll\n  for (int e = 0; e < 16; ++e) xio[e] = x[e];"
cases.append(("B2", fn("b2_old", o, sig, pre, post), fn("b2_new", n, sig, pre, post), 16))
# B3 (A3): x[8], r, rope, S, j, partL
o, n = blk("A3")
sig = "float* xio, float r, SArr S, PArr p, int j, int partL"
pre = "  float x[8];\n#pragma unroll\n  for (int e = 0; e < 8; ++e) x[e] = xio[e];"
post = "#pragma unroll\n  for (int e = 0; e < 8; ++e) xio[e] = x[e];"
cases.append(("B3", fn("b3_old", o, sig, pre, post), fn("b3_new", n, sig, pre, post), 8))
# B4 (A4): x[8], r, rope, live, S, jj, partL
o, n = blk("A4")
sig = "float* xio, float r, SArr S, PArr p, int jj, int partL, bool live"
cases.append(("B4", fn("b4_old", o, sig, pre, post), fn("b4_new", n, sig, pre, post), 8))
# B5 (A5): a (float4), inv -> y[4]
o, n = blk("A5")
sig = "float* xio, float inv"
pre5 = "  const float4 a = make_float4(xio[0], xio[1], xio[2], xio[3]);"
post5 = "#pragma unroll\n  for (int e = 0; e < 4; ++e) xio[e] = y[e];"
cases.append(("B5", fn("b5_old", o, sig, pre5, post5), fn("b5_new", n, sig, pre5, post5), 4))
# B6 (A6): xa[u], xb[u] -> y[8]
o, n = blk("A6")
pre6 = "  float4 xa[1], xb[1];\n  const int u = 0;\n  xa[0] = make_float4(xio[0], xio[1], xio[2], xio[3]);\n" \
       "  xb[0] = make_float4(xio[4], xio[5], xio[6], xio[7]);"
post6 = "#pragma unroll\n  for (int e = 0; e < 8; ++e) xio[e] = y[e];"
cases.append(("B6", fn("b6_old", o, sig, pre6, post6), fn("b6_new", n, sig, pre6, post6), 8))
# B7a / B7b (A7): y[8], inv, ss -> y[8], ss (xio[8])
for idx, tag in ((0, "B7a"), (1, "B7b")):
    o, n = blk("A7", idx)
    pre7 = "  float y[8];\n#pragma unroll\n  for (int e = 0; e < 8; ++e) y[e] = xio[e];\n  float ss = 0.f;"
    post7 = "#pragma unroll\n  for (int e = 0; e < 8; ++e) xio[e] = y[e];\n  xio[8] = ss;"
    t = tag.lower()
    cases.append((tag, fn(t + "_old", o, sig, pre7, post7), fn(t + "_new", n, sig, pre7, post7), 9))

cu = ["#include <cstdio>\n#include <cstdint>\n#include <cuda_bf16.h>\n", helpers, S_DEF]
for _, fo, fnw, _ in cases:
    cu += [fo, fnw]
cu.append(r'''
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
''')
code = "".join(cu)
with tempfile.TemporaryDirectory() as td:
    cuf = pathlib.Path(td) / "att7_exact.cu"
    cuf.write_text(code)
    (HERE / "local" / "att7_exact_test.cu").write_text(code)
    exe = pathlib.Path(td) / "att7_exact"
    r = subprocess.run([NVCC, "-O3", "-arch=sm_120", "-o", str(exe), str(cuf)], capture_output=True, text=True)
    if r.returncode:
        print(r.stdout, r.stderr)
        raise SystemExit("nvcc failed")
    r = subprocess.run([str(exe)], capture_output=True, text=True)
    print(r.stdout, end="")
    (HERE / "local" / "att7_exact_test.out").write_text(r.stdout)
    raise SystemExit(r.returncode)
