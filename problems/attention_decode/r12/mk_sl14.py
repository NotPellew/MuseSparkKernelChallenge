"""r13 SL source transform UNR (on top of r12/mk_sl13.py's SW source): the final cross-CTA merge of a row (NS <= 16 cluster
partials) fully unrolled -- 16 unconditional (index-clamped) lse loads and 16 x 2 float4 partial loads all in flight, weight 0
past NS -- instead of `#pragma unroll 1` groups of 4 (chosen for compact code in r3; R12-1 measured instruction fetch at
~0.2-0.3 us per route, so compactness buys nothing, while the grouped loop is a chain of ~8 dependent LDS / MUFU rounds run by
8 threads per row: the ~1.2 us "store" phase of sliding d1). Same accumulation order (ranks 0..NS-1, then zero-weight terms):
bit-identical outputs (up to the sign of an exact zero). Template flag UNR (default false: every existing instantiation keeps
its SASS); host: bit 3 of `push`; decode kernels only (8 warps).
usage (library): from mk_sl14 import sl14 ; cu14 = sl14(sl13(sl12(cu)))"""


def _rep(s, old, new, count=1):
    n = s.count(old)
    assert n == count, (n, old[:140])
    return s.replace(old, new)


OLD_MERGE = """    // groups of 4 ranks, unrolled with predicates: 4 independent smem loads in flight (compact code)
    float M = NEG_INF;
#pragma unroll 1
    for (int k0 = 0; k0 < NS; k0 += 4) {
#pragma unroll
      for (int u = 0; u < 4; u++) M = fmaxf(M, k0 + u < NS ? lr[k0 + u] : NEG_INF);
    }
    const float mu = M == NEG_INF ? 0.f : M;
    float den = 0.f;
#pragma unroll 1
    for (int k0 = 0; k0 < NS; k0 += 4) {
#pragma unroll
      for (int u = 0; u < 4; u++) {
        const int k = k0 + u;
        if (k < NS) {
          const float w = ex2(lr[k] - mu);
          den += w;
          const float4 xa = *reinterpret_cast<const float4*>(sr + k * 64 + 4 * c8);
          const float4 xb = *reinterpret_cast<const float4*>(sr + k * 64 + 32 + 4 * c8);
          o[0] += w * xa.x;
          o[1] += w * xa.y;
          o[2] += w * xa.z;
          o[3] += w * xa.w;
          o[4] += w * xb.x;
          o[5] += w * xb.y;
          o[6] += w * xb.z;
          o[7] += w * xb.w;
        }
      }
    }
"""

NEW_MERGE = """    float M = NEG_INF, mu = 0.f, den = 0.f;
    if constexpr (UNR) {  // r13 UNR: every rank's loads in flight at once (unconditional, clamped; weight 0 past NS <= 16)
      float lk[16];
#pragma unroll
      for (int k = 0; k < 16; k++) lk[k] = lr[k < NS ? k : 0];
#pragma unroll
      for (int k = 0; k < 16; k++) M = fmaxf(M, k < NS ? lk[k] : NEG_INF);
      mu = M == NEG_INF ? 0.f : M;
#pragma unroll
      for (int k = 0; k < 16; k++) {
        const int kk = k < NS ? k : 0;
        const float w = k < NS ? ex2(lk[k] - mu) : 0.f;
        den += w;
        const float4 xa = *reinterpret_cast<const float4*>(sr + kk * 64 + 4 * c8);
        const float4 xb = *reinterpret_cast<const float4*>(sr + kk * 64 + 32 + 4 * c8);
        o[0] += w * xa.x;
        o[1] += w * xa.y;
        o[2] += w * xa.z;
        o[3] += w * xa.w;
        o[4] += w * xb.x;
        o[5] += w * xb.y;
        o[6] += w * xb.z;
        o[7] += w * xb.w;
      }
    } else {
    // groups of 4 ranks, unrolled with predicates: 4 independent smem loads in flight (compact code)
#pragma unroll 1
    for (int k0 = 0; k0 < NS; k0 += 4) {
#pragma unroll
      for (int u = 0; u < 4; u++) M = fmaxf(M, k0 + u < NS ? lr[k0 + u] : NEG_INF);
    }
    mu = M == NEG_INF ? 0.f : M;
#pragma unroll 1
    for (int k0 = 0; k0 < NS; k0 += 4) {
#pragma unroll
      for (int u = 0; u < 4; u++) {
        const int k = k0 + u;
        if (k < NS) {
          const float w = ex2(lr[k] - mu);
          den += w;
          const float4 xa = *reinterpret_cast<const float4*>(sr + k * 64 + 4 * c8);
          const float4 xb = *reinterpret_cast<const float4*>(sr + k * 64 + 32 + 4 * c8);
          o[0] += w * xa.x;
          o[1] += w * xa.y;
          o[2] += w * xa.z;
          o[3] += w * xa.w;
          o[4] += w * xb.x;
          o[5] += w * xb.y;
          o[6] += w * xb.z;
          o[7] += w * xb.w;
        }
      }
    }
    }
"""


def sl14(cu):
    s = cu
    s = _rep(s, "template <bool VER, int NW, int MINB, bool PIPE = false, bool SW = false>\n__global__",
             "template <bool VER, int NW, int MINB, bool PIPE = false, bool SW = false, bool UNR = false>\n__global__")
    s = _rep(s, "  static_assert(!SW || (!VER && NW == 8), \"r13 SW: decode, 8 warps\");\n",
             "  static_assert(!SW || (!VER && NW == 8), \"r13 SW: decode, 8 warps\");\n"
             "  static_assert(!UNR || (!VER && NW == 8), \"r13 UNR: decode, 8 warps\");\n")
    s = _rep(s, OLD_MERGE, NEW_MERGE)
    s = _rep(s, "template <bool VER, int NW, int MB, bool PIPE = false, bool SW = false>\nstatic cudaError_t sl_attr(int smem, int ns) {",
             "template <bool VER, int NW, int MB, bool PIPE = false, bool SW = false, bool UNR = false>\nstatic cudaError_t sl_attr(int smem, int ns) {")
    s = _rep(s, "  auto k = sl::sl_kernel<VER, NW, MB, PIPE, SW>;\n", "  auto k = sl::sl_kernel<VER, NW, MB, PIPE, SW, UNR>;\n")
    s = _rep(s, "template <bool VER, int NW, int MB, bool PIPE = false, bool SW = false>\nstatic void sl_go(",
             "template <bool VER, int NW, int MB, bool PIPE = false, bool SW = false, bool UNR = false>\nstatic void sl_go(")
    s = _rep(s, "  C10_CUDA_CHECK((sl_attr<VER, NW, MB, PIPE, SW>(smem, ns)));\n",
             "  C10_CUDA_CHECK((sl_attr<VER, NW, MB, PIPE, SW, UNR>(smem, ns)));\n")
    s = _rep(s, "  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, sl::sl_kernel<VER, NW, MB, PIPE, SW>, p));\n",
             "  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, sl::sl_kernel<VER, NW, MB, PIPE, SW, UNR>, p));\n")
    s = _rep(s, "  const bool sw = ((push >> 2) & 1) != 0;    // r13 SW (swap-AB decode tile, 8 warps)\n",
             "  const bool sw = ((push >> 2) & 1) != 0;    // r13 SW (swap-AB decode tile, 8 warps)\n"
             "  const bool unr = ((push >> 3) & 1) != 0;   // r13 UNR (unrolled final merge, decode)\n")
    s = _rep(s, "  if (L == 1 && sw && pipe)  // r13: SW + PIPE\n",
             "  if (L == 1 && unr && sw && pipe)  // r13: UNR variants\n"
             "    sl_go<false, 8, 0, true, true, true>(p, (int)ns, gy, (int)smem, stream);\n"
             "  else if (L == 1 && unr && sw)\n"
             "    sl_go<false, 8, 0, false, true, true>(p, (int)ns, gy, (int)smem, stream);\n"
             "  else if (L == 1 && unr && pipe)\n"
             "    sl_go<false, 8, 0, true, false, true>(p, (int)ns, gy, (int)smem, stream);\n"
             "  else if (L == 1 && unr)\n"
             "    sl_go<false, 8, 0, false, false, true>(p, (int)ns, gy, (int)smem, stream);\n"
             "  else if (L == 1 && sw && pipe)  // r13: SW + PIPE\n")
    return s
