#!/usr/bin/env python3
"""MoE round 2c (Opus #1): the H-HMIO falsifier's probe file mio_c1b.py, generated from hl_c1b.py (make_hl.py, md5
asserted; it keeps OKC_HLITE / OKC_HHEAVY / OKC_STP). Adds two dormant macros, both on the WS helper warp, both at the same
place (after its partial-sum reads, before it frees the buffer), all asserted string edits; with both 0 the device code
is hl_c1b's. Extension prefix okc_moe_w4a16_r2m_ (no cache collision with the r2h builds of round 2b).

  OKC_HMIO=N  + N independent LDS.128 (ld.volatile.shared: a plain ld.shared of the same slots is CSE'd by ptxas against
              the helper's own reads) of this unit's partial buffer S.red[bb] (MIO pipe only; read before the helper
              frees the buffer, so no race), XOR-folded once; the fold sits behind an empty asm so the loads complete
              inside the block. Output correct. H-HMIO (design_opus1.md 6.3): extra MIO work on SMSP 0 slows the cadence.
  OKC_HFMA=N  matched-latency NON-MIO control (KernelLab 29zt): a dependent FFMA chain of N steps (FMA pipe only;
              fp32 FMAs are not reassociated, so nvcc cannot fold the chain). Output correct.
  Both record the helper's summed clock64 cycles inside the injected block in p.dbg[c * 32 + 21] and the unit count in
  [c * 32 + 22] (lane 0, once at the end; only when p.dbg is set), so the run can check that the latencies match.

  python3 problems/moe_w4a16/round2/make_mio.py      (writes mio_c1b.py next to this file)
"""
import hashlib
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
SRC = os.path.join(HERE, "hl_c1b.py")
HL_MD5 = "48d2dbad619f57340397517f0a5aa042"
HELPER = "__device__ void ws_helper(const Params& p, Smem& S, unsigned char* ring) {"
HELPER_END = "  __threadfence();\n  WS_JOIN();  // every epilogue store of this CTA is done before the grid barrier"
INJECT = """#if OKC_HMIO
    {  // round 2c H-HMIO arm: + OKC_HMIO independent LDS.128 of this unit's partial buffer (MIO only), folded once
      const long long hm0 = clock64();
      uint32_t hx = 0u;
#pragma unroll
      for (int k = 0; k < OKC_HMIO; ++k) {
        uint32_t a0, a1, a2, a3;
        asm volatile("ld.volatile.shared.v4.u32 {%0, %1, %2, %3}, [%4];\\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                     : "r"(smem_u32(&S.red[bb][k & (NW - 1)][lane][0])));
        hx ^= a0 ^ a1 ^ a2 ^ a3;
      }
      asm volatile("" ::"r"(hx));  // the loads complete inside the timed block
      hinj += clock64() - hm0;
      if (p.zero == 0x5eedu) p.ctr[6] = (int)hx;
    }
#endif
#if OKC_HFMA
    {  // round 2c matched-latency control: a dependent FFMA chain (FMA pipe only, no MIO), folded the same way
      const long long hf0 = clock64();
      float hz = __int_as_float(0x3f800000 ^ (((int)hf0 ^ lane) & (int)p.zero));  // seeded by the clock: cannot be hoisted above it
      const float hc = 1e-7f * (float)(lane + 1);
#pragma unroll
      for (int k = 0; k < OKC_HFMA; ++k) hz = fmaf(hz, 0.9999999f, hc);
      asm volatile("" ::"f"(hz));
      hinj += clock64() - hf0;
      if (p.zero == 0x5eedu) p.ctr[6] = __float_as_int(hz);
    }
#endif
"""


def rep(t, old, new, n=1):
    c = t.count(old)
    assert c == n, (c, n, old[:90])
    return t.replace(old, new)


def main():
    raw = open(SRC, "rb").read()
    assert hashlib.md5(raw).hexdigest() == HL_MD5, "hl_c1b.py changed"
    t = raw.decode()
    t = rep(t, "okc_moe_w4a16_r2h_", "okc_moe_w4a16_r2m_", n=2)
    t = rep(t, "#ifndef OKC_HLITE\n",
            "#ifndef OKC_HMIO\n#define OKC_HMIO 0  // round 2c: + N independent LDS.128 per unit on the WS helper (H-HMIO arm)\n#endif\n"
            "#ifndef OKC_HFMA\n#define OKC_HFMA 0  // round 2c: dependent FFMA chain of N per unit on the WS helper (latency control)\n#endif\n"
            "#ifndef OKC_HLITE\n")
    i = t.index(HELPER)
    j = t.index(HELPER_END, i)
    h = t[i:j]
    h = rep(h, "  for (int q = 0; q < Nh; ++q) {\n",
            "#if OKC_HMIO || OKC_HFMA\n  long long hinj = 0;  // round 2c: cycles inside the injected block, summed over units\n#endif\n"
            "  for (int q = 0; q < Nh; ++q) {\n")
    h = rep(h, "    __syncwarp();\n    if (lane == 0) mbar_arrive1(S.wsre + bb);  // buffer free again\n",
            INJECT + "    __syncwarp();\n    if (lane == 0) mbar_arrive1(S.wsre + bb);  // buffer free again\n")
    h = rep(h, "#if OKC_STP\n  if (lane == 0) STP(18);\n#endif\n",
            "#if OKC_STP\n  if (lane == 0) STP(18);\n#endif\n"
            "#if OKC_HMIO || OKC_HFMA\n  if (lane == 0 && p.dbg) {\n    p.dbg[blockIdx.x * STP_W + 21] = (unsigned long long)hinj;\n"
            "    p.dbg[blockIdx.x * STP_W + 22] = (unsigned long long)Nh;\n  }\n#endif\n")
    t = t[:i] + h + t[j:]
    first, rest = t.split("\n", 1)
    t = (first + "\n# ROUND 2c H-HMIO PROBE COPY (problems/moe_w4a16/round2/make_mio.py, base hl_c1b.py " + HL_MD5[:8]
         + "): + dormant OKC_HMIO / OKC_HFMA. Measurement only, never a submission.\n" + rest)
    out = os.path.join(HERE, "mio_c1b.py")
    open(out, "w", encoding="utf-8").write(t)
    print("wrote", os.path.relpath(out, ROOT), hashlib.md5(t.encode()).hexdigest())


if __name__ == "__main__":
    main()
