"""SOW v2 = SOW v1 (sow_src.py, the kernel judged in d311b8ff) plus two separable exact-once patches:

  S1 (TG): two-group unit order at small M. Every CTA runs A(G0), A(G1), B(G0), B(G1) with G0 = the first ceil(nj / 2)
           jobs (each group's units split over the CTAs exactly as v1 splits all units), so G0's phase B is ready when
           a CTA's own phase A ends. On at M <= OKS_TG_MAX_M (4) when nj >= 2; otherwise the order is exactly v1's
           (A(G1) and B(G1) empty). Design: c1b's unitready TG (MEASURED bs1 0.966-0.977, box 0551; lost at bs8 / bs16).
  S2 (F2FP): the helper-warp epilogues round gate / up / SiLU product / GEMM2 / BF16(1 + w) in pairs with
           __floats2bfloat162_rn (one cvt.rn.bf16x2.f32) instead of per value (cvt.rn.bf16.f32 = F2F.BF16.F32).
           Same RN-even values.

apply(src, which) returns the patched source; every anchor must match exactly once.
"""

PATCHES = {}

PATCHES["S1"] = [
    ("#ifndef OKS_NRB\n#define OKS_NRB 4  // cross-warp partial buffers between the compute warps and the helper\n#endif\n",
     "#ifndef OKS_NRB\n#define OKS_NRB 4  // cross-warp partial buffers between the compute warps and the helper\n#endif\n"
     "#ifndef OKS_TG_MAX_M\n#define OKS_TG_MAX_M 4  // two-group unit order (TG) at M <= this\n#endif\n"),
    ("  int rng[4];             // this CTA's units: phase A [rng0, rng1), phase B [rng2, rng3)\n",
     "  int sbeg[4], slen[4];   // this CTA's unit segments, in order A(G0), A(G1), B(G0), B(G1) (G1 empty without TG)\n"),
    ("// unit q of this CTA (phase A units first, then phase B) into ring slot q % NS (helper lane 0)\n"
     "__device__ __forceinline__ void issue_unit(const Params& p, Ctl& C, unsigned char* ring, int q, int nAc) {\n"
     "  const bool pb = q >= nAc;\n"
     "  const int v = pb ? C.rng[2] + (q - nAc) : C.rng[0] + q;\n",
     "// q-th unit of this CTA: phase pb and global unit index v (segments A(G0), A(G1), B(G0), B(G1) in order)\n"
     "__device__ __forceinline__ void unit_at(const Ctl& C, int q, bool& pb, int& v) {\n"
     "  int s = 0;\n"
     "#pragma unroll\n"
     "  for (int k = 0; k < 3; ++k)\n"
     "    if (s == k && q >= C.slen[k]) { q -= C.slen[k]; s = k + 1; }\n"
     "  pb = s >= 2;\n"
     "  v = C.sbeg[s] + q;\n"
     "}\n"
     "// unit q of this CTA into ring slot q % NS (helper lane 0)\n"
     "__device__ __forceinline__ void issue_unit(const Params& p, Ctl& C, unsigned char* ring, int q) {\n"
     "  bool pb;\n"
     "  int v;\n"
     "  unit_at(C, q, pb, v);\n"),
    ("    const float rG = __fdividef(1.f, (float)G);\n"
     "    const int nA = nj * RB_A, nB = nj * RB_B;\n"
     "    const int a0 = muldiv_g(nA, blockIdx.x, G, rG), a1 = muldiv_g(nA, blockIdx.x + 1, G, rG);\n"
     "    const int b0 = muldiv_g(nB, blockIdx.x, G, rG), b1 = muldiv_g(nB, blockIdx.x + 1, G, rG);\n"
     "    const int nAc = a1 - a0, N = nAc + (b1 - b0);\n"
     "    if (lane == 0) { C.rng[0] = a0; C.rng[1] = a1; C.rng[2] = b0; C.rng[3] = b1; C.nj = nj; }\n"
     "    __syncwarp();\n"
     "    if (lane == 0) {  // the first units go out before the entry tables and the CTA join\n"
     "      asm volatile(\"fence.proxy.async.shared::cta;\\n\" ::: \"memory\");\n"
     "      for (int q = 0; q < NS && q < N; ++q) issue_unit(p, C, ring, q, nAc);\n"
     "    }\n",
     "    const float rG = __fdividef(1.f, (float)G);\n"
     "    // TG at small M: G0 = the first ceil(nj / 2) jobs, G1 the rest; each group's units are split over the CTAs\n"
     "    // exactly as v1 splits all units. Without TG, nj0 = nj: A(G1) and B(G1) are empty and the order is v1's.\n"
     "    const int nj0 = (M <= OKS_TG_MAX_M && nj >= 2) ? (nj + 1) >> 1 : nj;\n"
     "    if (lane < 4) {\n"
     "      const int sp = lane >> 1, sg = lane & 1;\n"
     "      const int Rs = sp ? RB_B : RB_A;\n"
     "      const int jlo = sg ? nj0 : 0, jhi = sg ? nj : nj0;\n"
     "      const int ns = (jhi - jlo) * Rs;\n"
     "      const int s0 = muldiv_g(ns, blockIdx.x, G, rG), s1 = muldiv_g(ns, blockIdx.x + 1, G, rG);\n"
     "      C.sbeg[lane] = jlo * Rs + s0;\n"
     "      C.slen[lane] = s1 - s0;\n"
     "    }\n"
     "    if (lane == 0) C.nj = nj;\n"
     "    __syncwarp();\n"
     "    const int N = C.slen[0] + C.slen[1] + C.slen[2] + C.slen[3];\n"
     "    if (lane == 0) {  // the first units go out before the entry tables and the CTA join\n"
     "      asm volatile(\"fence.proxy.async.shared::cta;\\n\" ::: \"memory\");\n"
     "      for (int q = 0; q < NS && q < N; ++q) issue_unit(p, C, ring, q);\n"
     "    }\n"),
    ("        issue_unit(p, C, ring, q + NS, nAc);\n"
     "      }\n"
     "      const bool pb = q >= nAc;\n"
     "      const int v = pb ? b0 + (q - nAc) : a0 + q;\n",
     "        issue_unit(p, C, ring, q + NS);\n"
     "      }\n"
     "      bool pb;\n"
     "      int v;\n"
     "      unit_at(C, q, pb, v);\n"),
    ("      bool last = (q == N - 1) || (q == nAc - 1);\n"
     "      if (!last) {\n"
     "        const int q2 = q + 1;\n"
     "        const bool pb2 = q2 >= nAc;\n"
     "        const int v2 = pb2 ? b0 + (q2 - nAc) : a0 + q2;\n"
     "        last = (pb2 ? (v2 >> 8) : (v2 >> 9)) != j;\n"
     "      }\n"
     "      if (last) {\n"
     "        __threadfence();\n"
     "        __syncwarp();\n"
     "        if (lane == 0) {\n"
     "          const int ulo = pb ? max(b0, j * RB_B) : max(a0, j * RB_A);\n"
     "          const int uhi = pb ? min(b1, (j + 1) * RB_B) : min(a1, (j + 1) * RB_A);\n"
     "          red_release_add((pb ? doneB : doneA) + j, uhi - ulo);\n"
     "        }\n"
     "      }\n",
     "      bool last = q == N - 1;\n"
     "      if (!last) {\n"
     "        bool pb2;\n"
     "        int v2;\n"
     "        unit_at(C, q + 1, pb2, v2);\n"
     "        last = pb2 != pb || (pb2 ? (v2 >> 8) : (v2 >> 9)) != j;\n"
     "      }\n"
     "      if (last) {\n"
     "        __threadfence();\n"
     "        __syncwarp();\n"
     "        if (lane == 0) {  // this CTA's units of (phase, job j): one contiguous run inside one segment\n"
     "          const int Rs = pb ? RB_B : RB_A;\n"
     "          int cntu = 0;\n"
     "#pragma unroll\n"
     "          for (int k = 0; k < 4; ++k) {\n"
     "            if ((k >= 2) == pb) {\n"
     "              const int lo = max(C.sbeg[k], j * Rs), hi = min(C.sbeg[k] + C.slen[k], (j + 1) * Rs);\n"
     "              if (hi > lo) cntu += hi - lo;\n"
     "            }\n"
     "          }\n"
     "          red_release_add((pb ? doneB : doneA) + j, cntu);\n"
     "        }\n"
     "      }\n"),
    ("  const int a0 = C.rng[0], b0 = C.rng[2];\n"
     "  const int nAc = C.rng[1] - a0, N = nAc + (C.rng[3] - b0);\n",
     "  const int N = C.slen[0] + C.slen[1] + C.slen[2] + C.slen[3];\n"),
    ("    const bool pb = q >= nAc;\n"
     "    const int v = pb ? b0 + (q - nAc) : a0 + q;\n"
     "    const int j = pb ? (v >> 8) : (v >> 9);\n"
     "    const int key = (pb ? 65536 : 0) + j;\n",
     "    bool pb;\n"
     "    int v;\n"
     "    unit_at(C, q, pb, v);\n"
     "    const int j = pb ? (v >> 8) : (v >> 9);\n"
     "    const int key = (pb ? 65536 : 0) + j;\n"),
]

PATCHES["S2"] = [
    ("        const float gsc = __ldg(p.gsA + e) * TWO62;\n"
     "#pragma unroll\n"
     "        for (int h = 0; h < 2; ++h) {\n"
     "          const int tk = 2 * t + h;\n"
     "          if (tk < cnt) {\n"
     "            const float gt = bf16r((h ? sm.y : sm.x) * gsc), up = bf16r((h ? sm.w : sm.z) * gsc);\n"
     "            const float val = __fdividef(gt, 1.f + __expf(-gt)) * up;\n"
     "            p.inter[(size_t)(js + tk) * ID + col] = __float2bfloat16(val);\n"
     "          }\n"
     "        }\n",
     "        const float gsc = __ldg(p.gsA + e) * TWO62;\n"
     "        // tokens 2t, 2t + 1 rounded in pairs (cvt.rn.bf16x2.f32, F2FP): the same RN-even values as one at a time\n"
     "        const float2 gt2 = __bfloat1622float2(__floats2bfloat162_rn(sm.x * gsc, sm.y * gsc));\n"
     "        const float2 up2 = __bfloat1622float2(__floats2bfloat162_rn(sm.z * gsc, sm.w * gsc));\n"
     "        const __nv_bfloat162 v2 = __floats2bfloat162_rn(__fdividef(gt2.x, 1.f + __expf(-gt2.x)) * up2.x,\n"
     "                                                        __fdividef(gt2.y, 1.f + __expf(-gt2.y)) * up2.y);\n"
     "        if (2 * t < cnt) p.inter[(size_t)(js + 2 * t) * ID + col] = __low2bfloat16(v2);\n"
     "        if (2 * t + 1 < cnt) p.inter[(size_t)(js + 2 * t + 1) * ID + col] = __high2bfloat16(v2);\n"),
    ("        const float w0 = bf16r(1.f + __bfloat162float(__ldg(p.normw + n0)));\n"
     "        const float w1 = bf16r(1.f + __bfloat162float(__ldg(p.normw + n0 + 8)));\n"
     "        float sq[2] = {0.f, 0.f};\n"
     "#pragma unroll\n"
     "        for (int h = 0; h < 2; ++h) {\n"
     "          const int tk = 2 * t + h;\n"
     "          if (tk < cnt) {\n"
     "            const float y0 = bf16r((h ? sm.y : sm.x) * gsc) * w0;\n"
     "            const float y1 = bf16r((h ? sm.w : sm.z) * gsc) * w1;\n",
     "        const float2 wv = __bfloat1622float2(__floats2bfloat162_rn(1.f + __bfloat162float(__ldg(p.normw + n0)),\n"
     "                                                                   1.f + __bfloat162float(__ldg(p.normw + n0 + 8))));\n"
     "        const float2 ya = __bfloat1622float2(__floats2bfloat162_rn(sm.x * gsc, sm.y * gsc));  // row n0, tokens 2t, 2t + 1\n"
     "        const float2 yb = __bfloat1622float2(__floats2bfloat162_rn(sm.z * gsc, sm.w * gsc));  // row n0 + 8\n"
     "        float sq[2] = {0.f, 0.f};\n"
     "#pragma unroll\n"
     "        for (int h = 0; h < 2; ++h) {\n"
     "          const int tk = 2 * t + h;\n"
     "          if (tk < cnt) {\n"
     "            const float y0 = (h ? ya.y : ya.x) * wv.x;\n"
     "            const float y1 = (h ? yb.y : yb.x) * wv.y;\n"),
]


def apply(src, which=("S1", "S2")):
    for name in which:
        for old, new in PATCHES[name]:
            n = src.count(old)
            if n != 1:
                raise SystemExit(f"SOW patch {name}: anchor matched {n} times: {old[:80]!r}")
            src = src.replace(old, new)
    return src
