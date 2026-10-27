"""r13 SL source transform (on top of r12/mk_sl12.py's PIPE source): swap-AB decode tile SW (template flag, default false:
every existing instantiation keeps its SASS; host: bit 2 of `push`).
Decode rows are the 8 q heads of one kv head, so the base tile's m16n8k16 (16 rows = the 8 heads twice) wastes half of every
MMA and of the softmax. SW computes S^T = K Q^T instead: M = 16 keys, N = the 8 heads, K = 16 dims (same permuted-dim
trick as the base: K and Q bytes 4t..4t+3 of a 16-dim chunk are virtual k 2t, 2t+1, 2t+8, 2t+9):
  QK   A = K from the same 4 ldmatrix.x4 per 32-key tile (matrices: keys lo / hi x 2 chunks), B = the head row's q (the
       base's aq[m][0], aq[m][2]) -> 8 HMMA (base 16); scores per thread: keys g, g+8 (x 2 m-tiles) x heads 2t, 2t+1
  max  over keys = over g: xor 4 / 8 / 16 (3 levels; base 2), 8 ex2 (base 16)
  P^T  the C fragment (key g, heads 2t / 2t+1) packed f16x2 is one 8x8 b16 matrix row; movmatrix.trans gives (head g,
       keys 2t / 2t+1) = the m16n8k16 B fragment of the PV step
  PV   O^T += V^T P^T: A = V^T rows = dims (row g -> dim 4g + dm, row g+8 -> dim 32 + 4g + dm for dim m-tile dm), from 8
       lds32 + 8 prmt per 16-key step (byte pairs of keys 2t / 2t+1 and 2t+8 / 2t+9) -> 8 HMMA (base 16); 16 accumulators
  out  the warp's partial goes to the base's decode scratch layout [warp * 8 + head][m, l, 64 dims], so the in-CTA merge,
       the cluster merge / push, PIPE and the epilogue are unchanged.
usage (library): from mk_sl13 import sl13 ; cu13 = sl13(sl12(cu))"""


def _rep(s, old, new, count=1):
    n = s.count(old)
    assert n == count, (n, old[:140])
    return s.replace(old, new)


SW_DEV = r'''
// ---- r13 SW: swap-AB decode tile (see the generator's docstring)
DEVI uint32_t movm_t(uint32_t x) {
  uint32_t r;
  asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n" : "=r"(r) : "r"(x));
  return r;
}
struct SwSt {
  float m[2], l[2];  // heads 2t, 2t+1 (replicated over g)
  float oc[4][4];    // [dim m-tile dm]: (dim 4g+dm, head 2t), (4g+dm, 2t+1), (32+4g+dm, 2t), (32+4g+dm, 2t+1)
};
DEVI void tile_sw(SwSt& W, const uint32_t (&aq)[4][4], uint32_t kb, uint32_t vb, int kh, float sc, int lane, int lo, int hi) {
  const int g = lane >> 2, t = lane & 3;
  float s[2][4];
#pragma unroll
  for (int mt = 0; mt < 2; mt++) {
    s[mt][0] = s[mt][1] = s[mt][2] = s[mt][3] = 0.f;
#pragma unroll
    for (int kp = 0; kp < 2; kp++) {
      uint32_t r[4];  // matrices: (keys 16mt + 0..7, chunk 2kp), (keys + 8..15, 2kp), (0..7, 2kp + 1), (8..15, 2kp + 1)
      ldsm_x4(kb + swz(16 * mt + (lane & 7) + 8 * ((lane >> 3) & 1), kh * 4 + 2 * kp + (lane >> 4)), r[0], r[1], r[2], r[3]);
#pragma unroll
      for (int h = 0; h < 2; h++) {
        uint32_t a0, a1, a2, a3;
        cvt_e4m3x4(r[2 * h], a0, a2);      // key g: virtual k 2t, 2t+1 | 2t+8, 2t+9
        cvt_e4m3x4(r[2 * h + 1], a1, a3);  // key g + 8
        mma_f16(s[mt][0], s[mt][1], s[mt][2], s[mt][3], a0, a1, a2, a3, aq[2 * kp + h][0], aq[2 * kp + h][2]);
      }
    }
  }
  float mx0 = NEG_INF, mx1 = NEG_INF;
#pragma unroll
  for (int mt = 0; mt < 2; mt++)
#pragma unroll
    for (int hh = 0; hh < 2; hh++) {
      const int tk = 16 * mt + 8 * hh + g;
      const bool ok = tk >= lo && tk <= hi;
      s[mt][2 * hh] = ok ? s[mt][2 * hh] : NEG_INF;
      s[mt][2 * hh + 1] = ok ? s[mt][2 * hh + 1] : NEG_INF;
      mx0 = fmaxf(mx0, s[mt][2 * hh]);
      mx1 = fmaxf(mx1, s[mt][2 * hh + 1]);
    }
#pragma unroll
  for (int o = 4; o <= 16; o <<= 1) {
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, o));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, o));
  }
  const float mn0 = fmaxf(W.m[0], mx0 * sc), mn1 = fmaxf(W.m[1], mx1 * sc);
  const float mu0 = mn0 == NEG_INF ? 0.f : mn0, mu1 = mn1 == NEG_INF ? 0.f : mn1;
  const float al0 = ex2(W.m[0] - mu0), al1 = ex2(W.m[1] - mu1);
  W.m[0] = mn0;
  W.m[1] = mn1;
  if (__any_sync(0xffffffffu, (al0 != 1.f) || (al1 != 1.f))) {  // lazy rescale (exact)
    W.l[0] *= al0;
    W.l[1] *= al1;
#pragma unroll
    for (int dm = 0; dm < 4; dm++) {
      W.oc[dm][0] *= al0;
      W.oc[dm][1] *= al1;
      W.oc[dm][2] *= al0;
      W.oc[dm][3] *= al1;
    }
  }
  const float nb0 = POFF - mu0, nb1 = POFF - mu1;
  uint32_t b0[2], b1[2];
#pragma unroll
  for (int mt = 0; mt < 2; mt++) {
    const float p0 = ex2(fmaf(s[mt][0], sc, nb0)), p1 = ex2(fmaf(s[mt][1], sc, nb1));
    const float p2 = ex2(fmaf(s[mt][2], sc, nb0)), p3 = ex2(fmaf(s[mt][3], sc, nb1));
    W.l[0] += p0 + p2;
    W.l[1] += p1 + p3;
    b0[mt] = movm_t(pack_h2(p0, p1));  // -> (head g, keys 16mt + 2t, +1)
    b1[mt] = movm_t(pack_h2(p2, p3));  // -> (head g, keys 16mt + 8 + 2t, +1)
  }
  const int c0 = kh * 4 + (g >> 2), wo = 4 * (g & 3);  // dims 4g..4g+3: chunk, byte offset (dims 32 + 4g: chunk + 2)
#pragma unroll
  for (int mt = 0; mt < 2; mt++) {
    const int k0 = 16 * mt + 2 * t;
    const uint32_t W0 = lds32(vb + swz(k0, c0) + wo), W1 = lds32(vb + swz(k0 + 1, c0) + wo);
    const uint32_t W2 = lds32(vb + swz(k0, c0 + 2) + wo), W3 = lds32(vb + swz(k0 + 1, c0 + 2) + wo);
    const uint32_t W4 = lds32(vb + swz(k0 + 8, c0) + wo), W5 = lds32(vb + swz(k0 + 9, c0) + wo);
    const uint32_t W6 = lds32(vb + swz(k0 + 8, c0 + 2) + wo), W7 = lds32(vb + swz(k0 + 9, c0 + 2) + wo);
    uint32_t a0[4], a1[4], a2[4], a3[4];
    cvt_e4m3x4(prmt(W0, W1, 0x5140), a0[0], a0[1]);
    cvt_e4m3x4(prmt(W0, W1, 0x7362), a0[2], a0[3]);
    cvt_e4m3x4(prmt(W2, W3, 0x5140), a1[0], a1[1]);
    cvt_e4m3x4(prmt(W2, W3, 0x7362), a1[2], a1[3]);
    cvt_e4m3x4(prmt(W4, W5, 0x5140), a2[0], a2[1]);
    cvt_e4m3x4(prmt(W4, W5, 0x7362), a2[2], a2[3]);
    cvt_e4m3x4(prmt(W6, W7, 0x5140), a3[0], a3[1]);
    cvt_e4m3x4(prmt(W6, W7, 0x7362), a3[2], a3[3]);
#pragma unroll
    for (int dm = 0; dm < 4; dm++)
      mma_f16(W.oc[dm][0], W.oc[dm][1], W.oc[dm][2], W.oc[dm][3], a0[dm], a1[dm], a2[dm], a3[dm], b0[mt], b1[mt]);
  }
}

// smem: [0, qs_off): K/V tiles'''


def sl13(cu):
    s = cu
    s = _rep(s, "\n// smem: [0, qs_off): K/V tiles", SW_DEV)
    s = _rep(s, "template <bool VER, int NW, int MINB, bool PIPE = false>\n__global__",
             "template <bool VER, int NW, int MINB, bool PIPE = false, bool SW = false>\n__global__")
    s = _rep(s, "  static_assert(!PIPE || (!VER && NW == 8), \"r12 PIPE: decode, 8 warps\");\n",
             "  static_assert(!PIPE || (!VER && NW == 8), \"r12 PIPE: decode, 8 warps\");\n"
             "  static_assert(!SW || (!VER && NW == 8), \"r13 SW: decode, 8 warps\");\n")
    s = _rep(s, "  for (int j = 0; j < 8; j++) S.acc[j][0] = S.acc[j][1] = S.acc[j][2] = S.acc[j][3] = 0.f;\n#pragma unroll 1\n",
             "  for (int j = 0; j < 8; j++) S.acc[j][0] = S.acc[j][1] = S.acc[j][2] = S.acc[j][3] = 0.f;\n"
             "  SwSt W;  // r13 SW state (dead unless SW)\n"
             "  W.m[0] = W.m[1] = NEG_INF;\n  W.l[0] = W.l[1] = 0.f;\n"
             "#pragma unroll\n  for (int dm = 0; dm < 4; dm++) W.oc[dm][0] = W.oc[dm][1] = W.oc[dm][2] = W.oc[dm][3] = 0.f;\n"
             "#pragma unroll 1\n")
    s = _rep(s, "      tile<true>(S, aq, kb, kb + 4096, kh, sc, lane, loA - i0, hiA - i0, loB - i0, hiB - i0);\n    }\n  }\n",
             "      if constexpr (SW)\n        tile_sw(W, aq, kb, kb + 4096, kh, sc, lane, loA - i0, hiA - i0);\n      else\n"
             "        tile<true>(S, aq, kb, kb + 4096, kh, sc, lane, loA - i0, hiA - i0, loB - i0, hiB - i0);\n    }\n  }\n")
    s = _rep(s, "  S.l0 += __shfl_xor_sync(0xffffffffu, S.l0, 1);\n  S.l0 += __shfl_xor_sync(0xffffffffu, S.l0, 2);\n"
                "  S.l1 += __shfl_xor_sync(0xffffffffu, S.l1, 1);\n  S.l1 += __shfl_xor_sync(0xffffffffu, S.l1, 2);\n",
             "  if constexpr (SW) {  // l over the keys = over g\n#pragma unroll\n    for (int o = 4; o <= 16; o <<= 1) {\n"
             "      W.l[0] += __shfl_xor_sync(0xffffffffu, W.l[0], o);\n      W.l[1] += __shfl_xor_sync(0xffffffffu, W.l[1], o);\n"
             "    }\n  } else {\n"
             "  S.l0 += __shfl_xor_sync(0xffffffffu, S.l0, 1);\n  S.l0 += __shfl_xor_sync(0xffffffffu, S.l0, 2);\n"
             "  S.l1 += __shfl_xor_sync(0xffffffffu, S.l1, 1);\n  S.l1 += __shfl_xor_sync(0xffffffffu, S.l1, 2);\n  }\n")
    s = _rep(s, "    float* my = scr + (warp * 8 + g) * 66;\n    if (t == 0) {\n      my[0] = S.m0;\n      my[1] = S.l0;\n    }\n"
                "#pragma unroll\n    for (int qq = 0; qq < 2; qq++)\n#pragma unroll\n      for (int r = 0; r < 4; r++)\n#pragma unroll\n"
                "        for (int e = 0; e < 2; e++) my[2 + 32 * qq + 8 * t + 4 * e + r] = S.acc[4 * qq + r][e];\n",
             "    if constexpr (SW) {  // lane (g, t): heads 2t, 2t+1 x dims 4g + dm, 32 + 4g + dm -> the same scratch rows\n"
             "#pragma unroll\n      for (int e = 0; e < 2; e++) {\n"
             "        float* me = scr + (warp * 8 + 2 * t + e) * 66;\n"
             "        if (g == 0) {\n          me[0] = W.m[e];\n          me[1] = W.l[e];\n        }\n"
             "#pragma unroll\n        for (int dm = 0; dm < 4; dm++) {\n"
             "          me[2 + 4 * g + dm] = W.oc[dm][e];\n          me[2 + 32 + 4 * g + dm] = W.oc[dm][2 + e];\n        }\n"
             "      }\n    } else {\n"
             "    float* my = scr + (warp * 8 + g) * 66;\n    if (t == 0) {\n      my[0] = S.m0;\n      my[1] = S.l0;\n    }\n"
             "#pragma unroll\n    for (int qq = 0; qq < 2; qq++)\n#pragma unroll\n      for (int r = 0; r < 4; r++)\n#pragma unroll\n"
             "        for (int e = 0; e < 2; e++) my[2 + 32 * qq + 8 * t + 4 * e + r] = S.acc[4 * qq + r][e];\n    }\n")
    # host
    s = _rep(s, "template <bool VER, int NW, int MB, bool PIPE = false>\nstatic cudaError_t sl_attr(int smem, int ns) {",
             "template <bool VER, int NW, int MB, bool PIPE = false, bool SW = false>\nstatic cudaError_t sl_attr(int smem, int ns) {")
    s = _rep(s, "  auto k = sl::sl_kernel<VER, NW, MB, PIPE>;\n", "  auto k = sl::sl_kernel<VER, NW, MB, PIPE, SW>;\n")
    s = _rep(s, "template <bool VER, int NW, int MB, bool PIPE = false>\nstatic void sl_go(",
             "template <bool VER, int NW, int MB, bool PIPE = false, bool SW = false>\nstatic void sl_go(")
    s = _rep(s, "  C10_CUDA_CHECK((sl_attr<VER, NW, MB, PIPE>(smem, ns)));\n", "  C10_CUDA_CHECK((sl_attr<VER, NW, MB, PIPE, SW>(smem, ns)));\n")
    s = _rep(s, "  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, sl::sl_kernel<VER, NW, MB, PIPE>, p));\n",
             "  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, sl::sl_kernel<VER, NW, MB, PIPE, SW>, p));\n")
    s = _rep(s, "  const bool pipe = ((push >> 1) & 1) != 0;  // r12 PIPE (decode, 8 warps)\n",
             "  const bool pipe = ((push >> 1) & 1) != 0;  // r12 PIPE (decode, 8 warps)\n"
             "  const bool sw = ((push >> 2) & 1) != 0;    // r13 SW (swap-AB decode tile, 8 warps)\n")
    s = _rep(s, "  if (L == 1 && pipe)  // r12: decode PIPE (per-tile barriers)\n",
             "  if (L == 1 && sw && pipe)  // r13: SW + PIPE\n"
             "    sl_go<false, 8, 0, true, true>(p, (int)ns, gy, (int)smem, stream);\n"
             "  else if (L == 1 && sw)  // r13: SW\n"
             "    sl_go<false, 8, 0, false, true>(p, (int)ns, gy, (int)smem, stream);\n"
             "  else if (L == 1 && pipe)  // r12: decode PIPE (per-tile barriers)\n")
    return s


if __name__ == "__main__":
    import sys
    from mk_sl12 import sl12
    src = open(sys.argv[1]).read()
    i = src.index('_SL_CU = r"""') + len('_SL_CU = r"""')
    j = src.index('"""', i)
    cu = src[i:j]
    if "r12 PIPE" not in cu:
        cu = sl12(cu)
    open(sys.argv[2], "w").write(sl13(cu))
    print("ok")
