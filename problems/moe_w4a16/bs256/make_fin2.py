#!/usr/bin/env python3
"""MoE bs256 lab: hard5 (rebase/cand_vj_hard5.py, md5 b5569bc7) -> cand_fin2.py: the WGS final pass (OKC_WGSFINSS) runs a
CTA's two tokens (tk, tk + G) together: both tokens' pass-1 loads before either reduction, one pair of CTA barriers for
both, both tokens' pass-2 loads together. Per token the arithmetic and its order are hard5's (bit-identical output).
Only M > G (bs256 / bs257 / nearby) has two tokens per CTA. OKC_FIN2=0 restores hard5's loop. python3 make_fin2.py"""
import hashlib
import os

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "rebase", "cand_vj_hard5.py")
BASE_MD5 = "b5569bc70a0da5ef1d3fef82457d7996"

OLD_HEAD = """    float* red = reinterpret_cast<float*>(xbuf);
    const int lane = tid & 31, warp = WARP_IDX(tid);
    for (int tk = blockIdx.x; tk < p.M; tk += gridDim.x) {"""

NEW_FIN2 = """    float* red = reinterpret_cast<float*>(xbuf);
    const int lane = tid & 31, warp = WARP_IDX(tid);
#if OKC_FIN2
    // bs256 FIN2: this CTA's two tokens (tk0, tk0 + G) at once; per token the same sums in the same order as below
    for (int tk0 = blockIdx.x; tk0 < p.M; tk0 += 2 * (int)gridDim.x) {
      const int tk1 = tk0 + (int)gridDim.x;
      const bool h1 = tk1 < p.M;
      int qv[2][8];
#pragma unroll
      for (int sl = 0; sl < 8; ++sl) {
        qv[0][sl] = S.pos[tk0 * 8 + sl];
        qv[1][sl] = h1 ? (int)S.pos[tk1 * 8 + sl] : -1;
      }
      float ps[2][8];
#pragma unroll
      for (int t = 0; t < 2; ++t)
#pragma unroll
        for (int sl = 0; sl < 8; ++sl) {
          ps[t][sl] = 0.f;
          if (qv[t][sl] >= 0) {
            const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)qv[t][sl] * HD) + tid * 2;
            const float4 a = __ldcg(src), b = __ldcg(src + 1);
            ps[t][sl] = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w + b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
          }
        }
#pragma unroll
      for (int t = 0; t < 2; ++t)
#pragma unroll
        for (int sl = 0; sl < 8; ++sl)
          if (qv[t][sl] >= 0) {  // uniform over the CTA (one token)
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) ps[t][sl] += __shfl_xor_sync(0xffffffffu, ps[t][sl], o);
          }
      if (lane == 0) {
#pragma unroll
        for (int t = 0; t < 2; ++t)
#pragma unroll
          for (int sl = 0; sl < 8; ++sl) red[(t * NW + warp) * 8 + sl] = ps[t][sl];
      }
      CTA_SYNC();
      if (tid < 16) {
        const int t = tid >> 3, sl = tid & 7;
        float tsum = 0.f;
        for (int w = 0; w < NW; ++w) tsum += red[(t * NW + w) * 8 + sl];
        red[2 * NW * 8 + t * 8 + sl] = tsum;
      }
      CTA_SYNC();
      float acc[2][8];
#pragma unroll
      for (int t = 0; t < 2; ++t)
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[t][i] = 0.f;
#pragma unroll
      for (int t = 0; t < 2; ++t)
#pragma unroll
        for (int sl = 0; sl < 8; ++sl)
          if (qv[t][sl] >= 0) {
            const int tk = t ? tk1 : tk0;
            const float r = p.topk_w[tk * 8 + sl] * rsqrtf(red[2 * NW * 8 + t * 8 + sl] * (1.f / HD) + 1e-8f);
            const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)qv[t][sl] * HD) + tid * 2;
            const float4 a = __ldcg(src), b = __ldcg(src + 1);
            acc[t][0] += r * a.x; acc[t][1] += r * a.y; acc[t][2] += r * a.z; acc[t][3] += r * a.w;
            acc[t][4] += r * b.x; acc[t][5] += r * b.y; acc[t][6] += r * b.z; acc[t][7] += r * b.w;
          }
#pragma unroll
      for (int t = 0; t < 2; ++t) {
        if (t == 1 && !h1) break;
        uint4 o;
        uint32_t* ow = reinterpret_cast<uint32_t*>(&o);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          __nv_bfloat162 v = __floats2bfloat162_rn(acc[t][2 * i], acc[t][2 * i + 1]);
          ow[i] = *reinterpret_cast<uint32_t*>(&v);
        }
        *reinterpret_cast<uint4*>(p.out + (size_t)(t ? tk1 : tk0) * HD + tid * 8) = o;
      }
      CTA_SYNC();  // red is reused by the next token pair
    }
#else
    for (int tk = blockIdx.x; tk < p.M; tk += gridDim.x) {"""

OLD_TAIL = """      *reinterpret_cast<uint4*>(p.out + (size_t)tk * HD + tid * 8) = o;
      CTA_SYNC();  // red is reused by the next token
    }
  }
#elif OKC_FINCOL"""
NEW_TAIL = """      *reinterpret_cast<uint4*>(p.out + (size_t)tk * HD + tid * 8) = o;
      CTA_SYNC();  // red is reused by the next token
    }
#endif
  }
#elif OKC_FINCOL"""


# FINC (mode c): one token at a time as hard5, but the pass-1 values of the token's first two local routes stay in
# registers for pass 2 (most tokens have <= 2 local routes: one dependent L2 round trip fewer); routes 3+ re-load.
FINC_P1_OLD = """      float ps[8];
#pragma unroll
      for (int sl = 0; sl < 8; ++sl) {
        ps[sl] = 0.f;
        if (qv[sl] >= 0) {
          const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)qv[sl] * HD) + tid * 2;
          const float4 a = __ldcg(src), b = __ldcg(src + 1);
          ps[sl] = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w + b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
        }
      }"""
FINC_P1_NEW = """      float ps[8];
#if OKC_FINC
      float4 c0a, c0b, c1a, c1b;  // bs256 FINC: pass-1 values of the token's first two local routes, reused in pass 2
      c0a = c0b = c1a = c1b = make_float4(0.f, 0.f, 0.f, 0.f);
      int kq = 0;
#endif
#pragma unroll
      for (int sl = 0; sl < 8; ++sl) {
        ps[sl] = 0.f;
        if (qv[sl] >= 0) {
          const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)qv[sl] * HD) + tid * 2;
          const float4 a = __ldcg(src), b = __ldcg(src + 1);
          ps[sl] = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w + b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
#if OKC_FINC
          if (kq == 0) { c0a = a; c0b = b; } else if (kq == 1) { c1a = a; c1b = b; }
          ++kq;
#endif
        }
      }"""
FINC_P2_OLD = """        if (qv[sl] >= 0) {
          const float r = p.topk_w[tk * 8 + sl] * rsqrtf(red[NW * 8 + sl] * (1.f / HD) + 1e-8f);
          const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)qv[sl] * HD) + tid * 2;
          const float4 a = __ldcg(src), b = __ldcg(src + 1);"""
FINC_P2_NEW = """        if (qv[sl] >= 0) {
          const float r = p.topk_w[tk * 8 + sl] * rsqrtf(red[NW * 8 + sl] * (1.f / HD) + 1e-8f);
#if OKC_FINC
          float4 a, b;
          if (kr == 0) { a = c0a; b = c0b; } else if (kr == 1) { a = c1a; b = c1b; }
          else {
            const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)qv[sl] * HD) + tid * 2;
            a = __ldcg(src); b = __ldcg(src + 1);
          }
          ++kr;
#else
          const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)qv[sl] * HD) + tid * 2;
          const float4 a = __ldcg(src), b = __ldcg(src + 1);
#endif"""
FINC_ACC_OLD = """      float acc[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[i] = 0.f;
#pragma unroll
      for (int sl = 0; sl < 8; ++sl)
        if (qv[sl] >= 0) {
          const float r = p.topk_w[tk * 8 + sl]"""
FINC_ACC_NEW = """      float acc[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[i] = 0.f;
#if OKC_FINC
      int kr = 0;
#endif
#pragma unroll
      for (int sl = 0; sl < 8; ++sl)
        if (qv[sl] >= 0) {
          const float r = p.topk_w[tk * 8 + sl]"""


def make_finc(t):
    t = rep(t, "# Rebase hard5. Upstream MoE host plus decode np1b's MoE CUDA, fences kept.",
            "# bs256 lab FINC (problems/moe_w4a16/bs256/make_fin2.py c): hard5 + the WGS final pass keeps the pass-1 values of a\n"
            "# token's first two local routes in registers for pass 2. Base rebase/cand_vj_hard5.py md5 b5569bc7. Do not submit.\n"
            "# Rebase hard5. Upstream MoE host plus decode np1b's MoE CUDA, fences kept.")
    t = rep(t, 'name=f"okc_moe_w4a16_v216h5_{tag}_sm{arch}"', 'name=f"okc_moe_w4a16_finc_{tag}_sm{arch}"')
    t = rep(t, """#ifndef OKC_WGSDBG
#define OKC_WGSDBG 0""", """#ifndef OKC_FINC
#define OKC_FINC 1  // WGS final pass: pass-1 values of a token's first two local routes reused in pass 2 (bs256 lab)
#endif
#ifndef OKC_WGSDBG
#define OKC_WGSDBG 0""")
    t = rep(t, FINC_P1_OLD, FINC_P1_NEW)
    t = rep(t, FINC_ACC_OLD, FINC_ACC_NEW)
    t = rep(t, FINC_P2_OLD, FINC_P2_NEW)
    return t


def rep(t, old, new):
    assert t.count(old) == 1, (t.count(old), old[:100])
    return t.replace(old, new)


def main():
    import sys
    t = open(SRC, encoding="utf-8").read()
    assert hashlib.md5(t.encode()).hexdigest() == BASE_MD5
    if len(sys.argv) > 1 and sys.argv[1] == "c":
        t = make_finc(t)
        out = os.path.join(HERE, "cand_finc.py")
        open(out, "w", encoding="utf-8").write(t)
        print("cand_finc.py", hashlib.md5(t.encode()).hexdigest())
        return
    t = rep(t, "# Rebase hard5. Upstream MoE host plus decode np1b's MoE CUDA, fences kept.",
            "# bs256 lab FIN2 (problems/moe_w4a16/bs256/make_fin2.py): hard5 + the WGS final pass runs a CTA's two tokens together.\n"
            "# Base rebase/cand_vj_hard5.py md5 b5569bc7. Do not submit from here.\n"
            "# Rebase hard5. Upstream MoE host plus decode np1b's MoE CUDA, fences kept.")
    t = rep(t, 'name=f"okc_moe_w4a16_v216h5_{tag}_sm{arch}"', 'name=f"okc_moe_w4a16_fin2_{tag}_sm{arch}"')
    t = rep(t, """#ifndef OKC_WGSDBG
#define OKC_WGSDBG 0""", """#ifndef OKC_FIN2
#define OKC_FIN2 1  // WGS final pass: a CTA's two tokens (tk, tk + G) together (bs256 lab)
#endif
#ifndef OKC_WGSDBG
#define OKC_WGSDBG 0""")
    t = rep(t, OLD_HEAD, NEW_FIN2)
    t = rep(t, OLD_TAIL, NEW_TAIL)
    out = os.path.join(HERE, "cand_fin2.py")
    open(out, "w", encoding="utf-8").write(t)
    print("cand_fin2.py", hashlib.md5(t.encode()).hexdigest())


if __name__ == "__main__":
    main()
