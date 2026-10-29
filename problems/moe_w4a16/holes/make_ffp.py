#!/usr/bin/env python3
"""MoE holes option 1: WGS FINAL FAST PATH on c1b -> cand_ffp.py (lab candidate, do not submit from here).
Base: unitready/cand_push_c1b.py md5 832a2eae (the MoE board file).
Change (WGS build only, OKC_FFP=1; TINY / TINY2 / MID / fallback builds compile none of it):
- the WGSFINSS 2-pass final moves into a __noinline__ function (its registers stay out of the main loop's allocation:
  FINC, the register variant of the same idea, lost 0.5-1.8 % through the main loop);
- pass 1 parks each local route's y slice (this thread's 8 columns, 2 float4) in the idle ring smem, indexed by route slot
  (8 slots x NT threads x 32 B = 128 KB after the 1 KB `red` area; the WGS ring is ~204 KB and free after the grid barrier);
  pass 2 reads it back from smem instead of re-reading the rows from L2. finx 0589 (MEASURED): pass 2 = 1.4-1.6 us of a
  4.1-4.5 us round, the TWPF arm showed topk_w is not what it waits for. Every route of a token is cached (FINC kept only two,
  and the slowest CTA is the one whose token has 3+ local routes).
- same values, same arithmetic order: bit-identical output.
  python3 problems/moe_w4a16/holes/make_ffp.py [inline]   (inline -> cand_ffpi.py: the same cache edited into c1b's final in place)"""
import hashlib
import os

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "unitready", "cand_push_c1b.py")
BASE_MD5 = "832a2eae"

FUNC = r'''#if OKC_WGS && OKC_WGSFINSS && OKC_FFP
// holes lab FFP: the WGS 2-pass final (one token per CTA per round, thread = 8 columns) with pass 1's y values parked in
// the idle ring smem for pass 2 (no second L2 read of the rows). Same sums in the same order as the inline version.
constexpr int FFP_YC = 1024;  // byte offset of the y cache in the ring (red: NW * 8 + 8 floats before it)
static_assert(NW * 8 * 4 + 8 * 4 <= FFP_YC, "FFP: red fits before the y cache");
static_assert(FFP_YC + 8 * NT * 32 <= WGS_NS * UNIT_BYTES + WGS_NX * WGS_XS, "FFP: y cache fits the WGS ring");
__device__ __noinline__ void wgs_final_ffp(const float* __restrict__ ybuf, const float* __restrict__ topk_w,
                                           __nv_bfloat16* __restrict__ out, int M, const short* pos, unsigned char* ring) {
  static_assert(HD == NT * 8, "8 columns per thread");
  const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);
  float* red = reinterpret_cast<float*>(ring);
  float4* yc = reinterpret_cast<float4*>(ring + FFP_YC) + tid * 2;  // slot sl: yc[sl * NT * 2], yc[sl * NT * 2 + 1]
  for (int tk = blockIdx.x; tk < M; tk += gridDim.x) {
    int qv[8];
#pragma unroll
    for (int sl = 0; sl < 8; ++sl) qv[sl] = pos[tk * 8 + sl];
    float ps[8];
#pragma unroll
    for (int sl = 0; sl < 8; ++sl) {
      ps[sl] = 0.f;
      if (qv[sl] >= 0) {
        const float4* src = reinterpret_cast<const float4*>(ybuf + (size_t)qv[sl] * HD) + tid * 2;
        const float4 a = __ldcg(src), b = __ldcg(src + 1);
        ps[sl] = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w + b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
        yc[sl * NT * 2] = a;
        yc[sl * NT * 2 + 1] = b;
      }
    }
#pragma unroll
    for (int sl = 0; sl < 8; ++sl)
      if (qv[sl] >= 0) {  // uniform over the CTA (one token)
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) ps[sl] += __shfl_xor_sync(0xffffffffu, ps[sl], o);
      }
    if (lane == 0) {
#pragma unroll
      for (int sl = 0; sl < 8; ++sl) red[warp * 8 + sl] = ps[sl];
    }
    CTA_SYNC();
    if (tid < 8) {
      float tsum = 0.f;
      for (int w = 0; w < NW; ++w) tsum += red[w * 8 + tid];
      red[NW * 8 + tid] = tsum;
    }
    CTA_SYNC();
    float acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = 0.f;
#pragma unroll
    for (int sl = 0; sl < 8; ++sl)
      if (qv[sl] >= 0) {
        const float r = topk_w[tk * 8 + sl] * rsqrtf(red[NW * 8 + sl] * (1.f / HD) + 1e-8f);
        const float4 a = yc[sl * NT * 2], b = yc[sl * NT * 2 + 1];
        acc[0] += r * a.x; acc[1] += r * a.y; acc[2] += r * a.z; acc[3] += r * a.w;
        acc[4] += r * b.x; acc[5] += r * b.y; acc[6] += r * b.z; acc[7] += r * b.w;
      }
    uint4 o;
    uint32_t* ow = reinterpret_cast<uint32_t*>(&o);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      __nv_bfloat162 v = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
      ow[i] = *reinterpret_cast<uint32_t*>(&v);
    }
    *reinterpret_cast<uint4*>(out + (size_t)tk * HD + tid * 8) = o;
    CTA_SYNC();  // red and the y cache are reused by the next token
  }
}
#endif
template <bool BIG>
__global__ void __launch_bounds__(NTL, 1) moe_fused(Params p) {'''

OLD_FINAL_HEAD = """#if OKC_WGS && OKC_WGSFINSS
  // item = one token's whole row (thread = 8 columns): pass 1 sums each local route's y^2 over the row (warp
  // shuffles, then the 16 warps' partials through smem: the ring is free now), pass 2 re-reads the rows (L2 hits)
  {"""
NEW_FINAL_HEAD = """#if OKC_WGS && OKC_WGSFINSS && OKC_FFP
  wgs_final_ffp(p.ybuf, p.topk_w, p.out, p.M, S.pos, reinterpret_cast<unsigned char*>(xbuf));
#elif OKC_WGS && OKC_WGSFINSS
  // item = one token's whole row (thread = 8 columns): pass 1 sums each local route's y^2 over the row (warp
  // shuffles, then the 16 warps' partials through smem: the ring is free now), pass 2 re-reads the rows (L2 hits)
  {"""


def rep(t, old, new):
    assert t.count(old) == 1, (t.count(old), old[:100])
    return t.replace(old, new)


INL_P1_OLD = """          ps[sl] = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w + b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
        }
      }
#pragma unroll
      for (int sl = 0; sl < 8; ++sl)
        if (qv[sl] >= 0) {  // uniform over the CTA (one token)"""
INL_P1_NEW = """          ps[sl] = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w + b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
#if OKC_FFP
          ycache[sl * NT * 2] = a;  // holes lab FFP: pass 2 reads these back from the idle ring
          ycache[sl * NT * 2 + 1] = b;
#endif
        }
      }
#pragma unroll
      for (int sl = 0; sl < 8; ++sl)
        if (qv[sl] >= 0) {  // uniform over the CTA (one token)"""
INL_P2_OLD = """          const float r = p.topk_w[tk * 8 + sl] * rsqrtf(red[NW * 8 + sl] * (1.f / HD) + 1e-8f);
          const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)qv[sl] * HD) + tid * 2;
          const float4 a = __ldcg(src), b = __ldcg(src + 1);"""
INL_P2_NEW = """          const float r = p.topk_w[tk * 8 + sl] * rsqrtf(red[NW * 8 + sl] * (1.f / HD) + 1e-8f);
#if OKC_FFP
          const float4 a = ycache[sl * NT * 2], b = ycache[sl * NT * 2 + 1];
#else
          const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)qv[sl] * HD) + tid * 2;
          const float4 a = __ldcg(src), b = __ldcg(src + 1);
#endif"""
INL_HEAD_OLD = """    float* red = reinterpret_cast<float*>(xbuf);
    const int lane = tid & 31, warp = WARP_IDX(tid);
    for (int tk = blockIdx.x; tk < p.M; tk += gridDim.x) {"""
INL_HEAD_NEW = """    float* red = reinterpret_cast<float*>(xbuf);
    const int lane = tid & 31, warp = WARP_IDX(tid);
#if OKC_FFP
    // holes lab FFP: this thread's y slice of each local route slot, [slot][NT][2] float4 after a 1 KB red area
    static_assert(NW * 8 * 4 + 8 * 4 <= 1024 && 1024 + 8 * NT * 32 <= WGS_NS * UNIT_BYTES + WGS_NX * WGS_XS, "FFP y cache");
    float4* ycache = reinterpret_cast<float4*>(reinterpret_cast<unsigned char*>(xbuf) + 1024) + tid * 2;
#endif
    for (int tk = blockIdx.x; tk < p.M; tk += gridDim.x) {"""


def main_inline():
    t = open(SRC, encoding="utf-8").read()
    assert hashlib.md5(t.encode()).hexdigest().startswith(BASE_MD5)
    t = rep(t, "# okc: problem=muse_moe_w4a16\n",
            "# okc: problem=muse_moe_w4a16\n"
            "# MoE holes lab FFPI (problems/moe_w4a16/holes/make_ffp.py inline): c1b 832a2eae + the WGS final's pass-1 y values\n"
            "# parked in the idle ring smem for pass 2, edited in place (OKC_FFP; WGS build only). Lab candidate.\n")
    t = rep(t, 'name=f"okc_moe_w4a16_c1b_{tag}_sm{arch}"', 'name=f"okc_moe_w4a16_ffpi_{tag}_sm{arch}"')
    t = rep(t, "#ifndef OKC_WGSFINSS\n", "#ifndef OKC_FFP\n#define OKC_FFP 1  // holes lab: WGS final pass-2 reads pass 1's y from the idle ring smem\n#endif\n#ifndef OKC_WGSFINSS\n")
    t = rep(t, INL_HEAD_OLD, INL_HEAD_NEW)
    t = rep(t, INL_P1_OLD, INL_P1_NEW)
    t = rep(t, INL_P2_OLD, INL_P2_NEW)
    out = os.path.join(HERE, "cand_ffpi.py")
    open(out, "w", encoding="utf-8").write(t)
    print("cand_ffpi.py", hashlib.md5(t.encode()).hexdigest())


def main():
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "inline":
        return main_inline()
    t = open(SRC, encoding="utf-8").read()
    assert hashlib.md5(t.encode()).hexdigest().startswith(BASE_MD5)
    t = rep(t, "# okc: problem=muse_moe_w4a16\n",
            "# okc: problem=muse_moe_w4a16\n"
            "# MoE holes lab FFP (problems/moe_w4a16/holes/make_ffp.py): c1b 832a2eae + the WGS final's pass-1 y values parked in\n"
            "# the idle ring smem for pass 2, in a __noinline__ final (OKC_FFP; WGS build only). Lab candidate.\n")
    t = rep(t, 'name=f"okc_moe_w4a16_c1b_{tag}_sm{arch}"', 'name=f"okc_moe_w4a16_ffp_{tag}_sm{arch}"')
    t = rep(t, "#ifndef OKC_WGSFINSS\n", "#ifndef OKC_FFP\n#define OKC_FFP 1  // holes lab: WGS final pass-2 reads pass 1's y from smem (see wgs_final_ffp)\n#endif\n#ifndef OKC_WGSFINSS\n")
    t = rep(t, "template <bool BIG>\n__global__ void __launch_bounds__(NTL, 1) moe_fused(Params p) {", FUNC)
    t = rep(t, OLD_FINAL_HEAD, NEW_FINAL_HEAD)
    out = os.path.join(HERE, "cand_ffp.py")
    open(out, "w", encoding="utf-8").write(t)
    print("cand_ffp.py", hashlib.md5(t.encode()).hexdigest())


if __name__ == "__main__":
    main()
