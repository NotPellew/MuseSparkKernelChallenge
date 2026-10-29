#!/usr/bin/env python3
"""MoE round 2b (Opus #1): the K1L falsifier's "helper-lite" probe file hl_c1b.py, generated from the stamp probe file
stp_c1b.py (md5 asserted; = c1b 832a2eae + dormant OKC_FPT / OKC_FPNOMATH / OKC_FPNOFIN / OKC_STP). Adds one more dormant
macro, OKC_HLITE (all asserted string edits; with OKC_HLITE=0 the device code is stp_c1b's).

OKC_HLITE=1 (measurement only, WRONG OUTPUT): the WS helper warp keeps every handshake (wsrf wait, wsre arrive), every
global store and atomic at the same addresses and counts (inter / ybuf stores, the ss atomicAdd, the doneA credits with
their __threadfence), and the loop. It drops only its ARITHMETIC: the 8 partial-sum reads of S.red + their adds, the
SiLU / scale / norm math and the B-phase sum-of-squares shuffles (values become the constant 0; the stores and the
ss atomicAdd carry zeros). Keeping the stores
keeps the fence before each doneA credit as expensive as in c1b, so a faster run isolates the helper's ISSUE load
(design_opus1.md section 5, hypothesis H-SMSP0: SMSP 0 = compute warps 0 + 4 + the helper + tid 0's refill).
OKC_HHEAVY=N (dormant, optional arm; output correct): + 8 x N independent xorshift-multiply steps per unit on the helper
warp (~2.5 instructions each: + ~20N issue slots on its sub-partition), sink behind the opaque p.zero. The r2b arm uses
N = 12 (+ ~240 slots per unit, about the helper's own load). Under H-SMSP0 the cadence rises.
Extension prefix okc_moe_w4a16_r2h_.

  python3 problems/moe_w4a16/round2/make_hl.py      (writes hl_c1b.py next to this file)
"""
import hashlib
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
SRC = os.path.join(HERE, "stp_c1b.py")
STP_MD5 = "bd1ed7c17a7eb0625e504eb8225b95e8"
HELPER = "__device__ void ws_helper(const Params& p, Smem& S, unsigned char* ring) {"
HELPER_END = "  __threadfence();\n  WS_JOIN();  // every epilogue store of this CTA is done before the grid barrier"


def rep(t, old, new, n=1):
    c = t.count(old)
    assert c == n, (c, n, old[:90])
    return t.replace(old, new)


def main():
    raw = open(SRC, "rb").read()
    assert hashlib.md5(raw).hexdigest() == STP_MD5, "stp_c1b.py changed"
    t = raw.decode()
    t = rep(t, "okc_moe_w4a16_r2s_", "okc_moe_w4a16_r2h_", n=2)
    t = rep(t, "#ifndef OKC_STP\n",
            "#ifndef OKC_HLITE\n#define OKC_HLITE 0  // round 2b: WS helper without its arithmetic (same handshakes / stores / "
            "atomics / fences); WRONG output, measurement only\n#endif\n"
            "#ifndef OKC_HHEAVY\n#define OKC_HHEAVY 0  // round 2b: + 8 x N independent xorshift-multiply steps per unit on the WS helper (dormant)\n#endif\n"
            "#ifndef OKC_STP\n")
    i = t.index(HELPER)
    j = t.index(HELPER_END, i)
    h = t[i:j]
    h = rep(h, """#pragma unroll
    for (int w = 0; w < NW; ++w) {
      const float4 t = *reinterpret_cast<const float4*>(&S.red[bb][w][lane][0]);
      sm.x += t.x; sm.y += t.y; sm.z += t.z; sm.w += t.w;
    }
""", """#if !OKC_HLITE
#pragma unroll
    for (int w = 0; w < NW; ++w) {
      const float4 t = *reinterpret_cast<const float4*>(&S.red[bb][w][lane][0]);
      sm.x += t.x; sm.y += t.y; sm.z += t.z; sm.w += t.w;
    }
#endif
""")
    h = rep(h, """          const float gt = (h ? sm.y : sm.x) * gsc, up = (h ? sm.w : sm.z) * gsc;
""", """#if OKC_HLITE
          const float gt = 0.f, up = 0.f;  // round 2b helper-lite: constant (no arithmetic), same store
          (void)gsc; (void)sm;
#else
          const float gt = (h ? sm.y : sm.x) * gsc, up = (h ? sm.w : sm.z) * gsc;
#endif
""")
    h = rep(h, """        const float v0f = (h ? sm.y : sm.x) * gsc * nw0, v1f = (h ? sm.w : sm.z) * gsc * nw1;
""", """#if OKC_HLITE
        const float v0f = 0.f, v1f = 0.f;  // round 2b helper-lite: constant (no arithmetic), same stores / atomic
        (void)gsc; (void)nw0; (void)nw1; (void)sm;
#else
        const float v0f = (h ? sm.y : sm.x) * gsc * nw0, v1f = (h ? sm.w : sm.z) * gsc * nw1;
#endif
""")
    h = rep(h, """        sq += __shfl_xor_sync(0xffffffffu, sq, 4);
        sq += __shfl_xor_sync(0xffffffffu, sq, 8);
        sq += __shfl_xor_sync(0xffffffffu, sq, 16);
""", """#if !OKC_HLITE  // helper-lite: sq is the constant 0 (the shuffles are not folded by nvcc), the atomicAdd stays
        sq += __shfl_xor_sync(0xffffffffu, sq, 4);
        sq += __shfl_xor_sync(0xffffffffu, sq, 8);
        sq += __shfl_xor_sync(0xffffffffu, sq, 16);
#endif
""")
    h = rep(h, """    __syncwarp();
    if (lane == 0) mbar_arrive1(S.wsre + bb);  // buffer free again
""", """    __syncwarp();
    if (lane == 0) mbar_arrive1(S.wsre + bb);  // buffer free again
#if OKC_HHEAVY
    {  // round 2b helper-heavy (dormant, optional arm): + 8 x OKC_HHEAVY independent xorshift-multiply steps (~2.5 instructions each) per unit on the helper warp's
       // sub-partition (issue slots, not a latency chain); the sink store sits behind the opaque p.zero (never taken)
      uint32_t hz[8];
#pragma unroll
      for (int k = 0; k < 8; ++k) hz[k] = (uint32_t)(q * 8 + k) ^ (uint32_t)lane;
#pragma unroll
      for (int it = 0; it < OKC_HHEAVY; ++it) {
#pragma unroll
        for (int k = 0; k < 8; ++k) hz[k] = (hz[k] ^ (hz[k] >> 15)) * 2246822519u;  // xorshift-multiply: not foldable (an LCG chain is affine and folds)
      }
      if (p.zero == 0x5eedu) p.ctr[6] = (int)(hz[0] ^ hz[1] ^ hz[2] ^ hz[3] ^ hz[4] ^ hz[5] ^ hz[6] ^ hz[7]);
    }
#endif
""")
    t = t[:i] + h + t[j:]
    first, rest = t.split("\n", 1)
    t = (first + "\n# ROUND 2b HELPER-LITE PROBE COPY (problems/moe_w4a16/round2/make_hl.py, base stp_c1b.py " + STP_MD5[:8]
         + "): + dormant OKC_HLITE. Measurement only, never a submission.\n" + rest)
    out = os.path.join(HERE, "hl_c1b.py")
    open(out, "w", encoding="utf-8").write(t)
    print("wrote", os.path.relpath(out, ROOT), hashlib.md5(t.encode()).hexdigest())


if __name__ == "__main__":
    main()
