#!/usr/bin/env python3
"""bs256 tensor-issue PROBE copy (measurement only; never a candidate): hard5 (rebase/cand_vj_hard5.py md5 b5569bc7)
+ dormant dev macros in the WGS consumer and producers. Default defines compile hard5's device code.

  OKC_WGSX=1 (hard5's own): no wgmma. The dequant output is then dead: the stage runs the stream + loads + syncs only.
  OKC_PRB=1: no wgmma, dequant kept alive (two XOR-folds per k16 step into a sink, stored only when p.dbg is set).
  OKC_PRB=2: no dequant. The raw code / scale words go to the wgmma (the code and scale LDS stay; no DQ7, scale, HMUL2).
  OKC_PRB=3: phases skipped (both producers return after their join, the consumers skip wgs_phase): fixed costs.
  python3 make_probe.py -> probe_h5.py"""
import hashlib
import os

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "..", "rebase", "cand_vj_hard5.py")
BASE_MD5 = "b5569bc70a0da5ef1d3fef82457d7996"


def rep(t, old, new, n=1):
    c = t.count(old)
    assert c == n, (c, n, old[:120])
    return t.replace(old, new)


def main():
    t = open(SRC, encoding="utf-8").read()
    assert hashlib.md5(t.encode()).hexdigest() == BASE_MD5
    t = rep(t, "# Rebase hard5. Upstream MoE host plus decode np1b's MoE CUDA, fences kept.",
            "# PROBE COPY (problems/moe_w4a16/bs256/probe/make_probe.py): hard5 + dormant OKC_PRB dev macros. Measurement only.\n"
            "# Rebase hard5. Upstream MoE host plus decode np1b's MoE CUDA, fences kept.")
    t = rep(t, 'name=f"okc_moe_w4a16_v216h5_{tag}_sm{arch}"', 'name=f"okc_moe_w4a16_prb_{tag}_sm{arch}"')
    t = rep(t, """#define OKC_WGSX 0  // dev: 1 = WGS without the wgmma, 2 = WGS phases skipped
#endif""", """#define OKC_WGSX 0  // dev: 1 = WGS without the wgmma, 2 = WGS phases skipped
#endif
#ifndef OKC_PRB
#define OKC_PRB 0  // probe: 1 = no wgmma + dequant kept alive, 2 = no dequant (raw words to the wgmma), 3 = phases skipped
#endif""")
    # consumer: dequant / no-dequant
    t = rep(t, """          uint32_t r0, r1, r2, r3;
          dq4(q, r0, r1, r2, r3);
#if OKC_WGSSC2
          // scales stored [j][h]""", """#if OKC_PRB == 2
          {  // probe: no dequant (the code word and the scale word straight into the A fragment)
            const uint32_t swp = js < 2 ? scg.x : scg.y;
            af[ci & 1][jj][0] = q; af[ci & 1][jj][1] = swp; af[ci & 1][jj][2] = q; af[ci & 1][jj][3] = swp;
          }
#else
          uint32_t r0, r1, r2, r3;
          dq4(q, r0, r1, r2, r3);
#if OKC_WGSSC2
          // scales stored [j][h]""")
    t = rep(t, """          af[ci & 1][jj][0] = bmul2(r0, sg); af[ci & 1][jj][1] = bmul2(r1, s8);
          af[ci & 1][jj][2] = bmul2(r2, sg); af[ci & 1][jj][3] = bmul2(r3, s8);
#endif
        }
        wg_fence();""", """          af[ci & 1][jj][0] = bmul2(r0, sg); af[ci & 1][jj][1] = bmul2(r1, s8);
          af[ci & 1][jj][2] = bmul2(r2, sg); af[ci & 1][jj][3] = bmul2(r3, s8);
#endif
#endif
        }
        wg_fence();""")
    # consumer: no wgmma, dequant alive
    t = rep(t, """#pragma unroll
        for (int jj = 0; jj < GS; ++jj) {
          if (FIRST && ci == 0 && jj == 0)
            WGSMMA<NTT>::mma0(d, af[0][0][0], af[0][0][1], af[0][0][2], af[0][0][3], xd);""", """#if OKC_PRB == 1
#pragma unroll
        for (int jj = 0; jj < GS; ++jj) {  // probe: the dequantized fragment folded into the sink instead of a wgmma
          ksink ^= af[ci & 1][jj][0] ^ af[ci & 1][jj][1];
          ksink ^= af[ci & 1][jj][2] ^ af[ci & 1][jj][3];
        }
#else
#pragma unroll
        for (int jj = 0; jj < GS; ++jj) {
          if (FIRST && ci == 0 && jj == 0)
            WGSMMA<NTT>::mma0(d, af[0][0][0], af[0][0][1], af[0][0][2], af[0][0][3], xd);""")
    t = rep(t, """          else
            WGSMMA<NTT>::mma(d, af[ci & 1][jj][0], af[ci & 1][jj][1], af[ci & 1][jj][2], af[ci & 1][jj][3],
                             xd + (uint64_t)((lg * 4 + h * GS + jj) * 16));
        }
        wg_commit();""", """          else
            WGSMMA<NTT>::mma(d, af[ci & 1][jj][0], af[ci & 1][jj][1], af[ci & 1][jj][2], af[ci & 1][jj][3],
                             xd + (uint64_t)((lg * 4 + h * GS + jj) * 16));
        }
#endif
        wg_commit();""")
    t = rep(t, """  constexpr int GS = OKC_WGSGS;
  uint32_t af[2][GS][4];""", """  constexpr int GS = OKC_WGSGS;
  uint32_t af[2][GS][4];
#if OKC_PRB == 1
  uint32_t ksink = 0u;  // probe: keeps the dequant alive without the wgmma
#endif""")
    t = rep(t, """  stage(std::true_type{});
#pragma unroll 1
  for (int st = s0 + 1; st < s1; ++st) stage(std::false_type{});
  wg_wait<0>();""", """  stage(std::true_type{});
#pragma unroll 1
  for (int st = s0 + 1; st < s1; ++st) stage(std::false_type{});
  wg_wait<0>();
#if OKC_PRB == 1
  if (ksink == 0x9E3779B9u && p.dbg) p.dbg[0] = 1ull;  // probe: never in a timed run (p.dbg is null)
#endif""")
    # phases skipped
    t = rep(t, """  {
    unsigned char* ring = reinterpret_cast<unsigned char*>(xbuf);
    int seq = 0;
    wgs_phase<false>(p, S, ring, S.wgr[0], S.wgr[1], seq);""", """#if OKC_PRB != 3
  {
    unsigned char* ring = reinterpret_cast<unsigned char*>(xbuf);
    int seq = 0;
    wgs_phase<false>(p, S, ring, S.wgr[0], S.wgr[1], seq);""")
    t = rep(t, """    wgs_phase<true>(p, S, ring, S.wgr[2], S.wgr[3], seq);
    DBG(3);
  }""", """    wgs_phase<true>(p, S, ring, S.wgr[2], S.wgr[3], seq);
    DBG(3);
  }
#endif""")
    t = rep(t, """__device__ void wgs_wproducer(const Params& p, Smem& S, unsigned char* ring) {
  WS_JOIN();  // routing tables and this CTA's stage ranges are ready
  if ((threadIdx.x & 31) != 0) return;""", """__device__ void wgs_wproducer(const Params& p, Smem& S, unsigned char* ring) {
  WS_JOIN();  // routing tables and this CTA's stage ranges are ready
  if ((threadIdx.x & 31) != 0 || OKC_PRB == 3) return;""")
    t = rep(t, """  WS_JOIN();  // routing tables and this CTA's stage ranges are ready
  if ((threadIdx.x & 31) != 0) return;
  unsigned char* xring""", """  WS_JOIN();  // routing tables and this CTA's stage ranges are ready
  if ((threadIdx.x & 31) != 0 || OKC_PRB == 3) return;
  unsigned char* xring""")
    out = os.path.join(HERE, "probe_h5.py")
    open(out, "w", encoding="utf-8").write(t)
    print("probe_h5.py", hashlib.md5(t.encode()).hexdigest())


if __name__ == "__main__":
    main()
