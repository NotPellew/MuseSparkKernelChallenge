#!/usr/bin/env python3
"""MoE round 2 (Opus #1): structure-split STAMP probe file stp_c1b.py, generated from the feed probe's fp_c1b.py
(KernelLab's make_probe.py output, md5 asserted; = c1b 832a2eae + the dormant OKC_FPT / OKC_FPNOMATH / OKC_FPNOFIN
macros). Adds one more dormant macro, OKC_STP (all asserted string edits; with OKC_STP=0 the device code is fp_c1b's,
so V1n = c1b, V2f = the feed probe's V2f).

OKC_STP=1 (measurement only, skinny builds TINY / TINY2 / MID):
  * WRITE-ONLY stamps (KB infra: the STX1 read-before-write lesson). Every slot is written by one thread under an
    index condition, never read back on the device. No OKC_DEBUG: its TINY/UR stamps write into the old STX area
    (dbg[G*8 + c*4 ..]), which overlaps make_stx's dbg[G*8 + c*16 + k] slots of CTAs 0..32 (0564's bs1 rows).
  * Own layout dbg[c * 32 + k] (scratch[3], int64 globaltimer ns; the harness zeroes it before every replay):
      0 start  1 routed  2 A done  3 B done  4 barrier passed  5 exit        (the DBG sites, thread 0)
      8 first A unit landed   9 last A unit landed                         (consumer warp 0 lane 0, after mbar_wait)
     10 first B-job readiness spin: entry   11 its exit                    (warp 0 lane 0)
     12 first B unit landed  13 last B unit landed
     14 sum over this CTA's B-job entries of the readiness spin (ns)  15 number of B-job entries
     16 grid-barrier arrive (thread 0, before its atomicAdd)
     17 WS helper: its last phase-A epilogue done (doneA credited)   18 WS helper: all its epilogues done (lane 0)
     19 / 20 phase A / B: consumer warp 0's time blocked in the weight mbar_wait, summed over its units (ns)
  * Extension prefix okc_moe_w4a16_r2s_ (no cache collision with c1b / fp29).

  python3 problems/moe_w4a16/round2/make_stp.py      (repo root or anywhere; writes stp_c1b.py next to this file)
"""
import hashlib
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
SRC = os.path.join(ROOT, "dev", "probes", "feed_probe_2026-10-29", "fp_c1b.py")
FP_MD5 = "75e58aafedac68aff3890c005bc5d53e"
SPIN = ("        if (lane == 0) { while (ld_acquire(p.doneA + j) < RB_A) __nanosleep(64); }\n"
        "        __syncwarp();\n")


def rep(t, old, new, n=1):
    c = t.count(old)
    assert c == n, (c, n, old[:90])
    return t.replace(old, new)


def main():
    raw = open(SRC, "rb").read()
    assert hashlib.md5(raw).hexdigest() == FP_MD5, "fp_c1b.py changed"
    t = raw.decode()
    t = rep(t, "okc_moe_w4a16_fp29_", "okc_moe_w4a16_r2s_", n=2)
    t = rep(t, "#ifndef OKC_WGSX\n",
            "#ifndef OKC_STP\n#define OKC_STP 0  // round 2 stamp probe: write-only per-CTA stamps in p.dbg[c * 32 + k]\n#endif\n"
            "#if OKC_STP && OKC_DEBUG\n#error \"OKC_STP has its own dbg layout: build it without OKC_DEBUG\"\n#endif\n"
            "#ifndef OKC_WGSX\n")
    t = rep(t, "#define DBG(k) do { if (OKC_DEBUG && threadIdx.x == 0 && p.dbg) p.dbg[blockIdx.x * 8 + (k)] = gtimer(); } while (0)",
            "#define STP_W 32\n"
            "#define STP(k) do { if (OKC_STP && p.dbg) p.dbg[blockIdx.x * STP_W + (k)] = gtimer(); } while (0)\n"
            "#define DBG(k) do { if ((OKC_DEBUG || OKC_STP) && threadIdx.x == 0 && p.dbg) "
            "p.dbg[blockIdx.x * (OKC_STP ? STP_W : 8) + (k)] = gtimer(); } while (0)")
    # skinny WS ring (TINY / TINY2 / MID): region from the TG forward declaration to ws_helper
    i = t.index("#if OKC_UR\n__device__ __forceinline__ void ws_issue(const Params& p, Smem& S, int q, unsigned char* ring);\n")
    j = t.index("__device__ void ws_helper(const Params& p, Smem& S, unsigned char* ring)")
    r = t[i:j]
    r = rep(r, "  int curj = -1;\n",
            "  int curj = -1;\n#if OKC_STP\n  unsigned long long stp_ws = 0ull;  // this CTA's readiness spin, summed over its B-job entries\n"
            "  unsigned long long stp_mw = 0ull;  // warp 0's time blocked on weight arrival\n  int stp_nj = 0;\n#endif\n")
    r = rep(r, SPIN,
            "#if OKC_STP\n        const unsigned long long stp_t0 = gtimer();\n#endif\n" + SPIN +
            "#if OKC_STP\n        if (warp == 0 && lane == 0 && p.dbg) {\n"
            "          const unsigned long long stp_t1 = gtimer();\n"
            "          stp_ws += stp_t1 - stp_t0;\n"
            "          if (stp_nj++ == 0) { p.dbg[blockIdx.x * STP_W + 10] = stp_t0; p.dbg[blockIdx.x * STP_W + 11] = stp_t1; }\n"
            "        }\n#endif\n", n=2)
    r = rep(r, "    const int sl = q % OKC_NS;\n#if OKC_NOLOAD\n",
            "    const int sl = q % OKC_NS;\n#if OKC_STP\n    const unsigned long long stp_m0 = gtimer();\n#endif\n#if OKC_NOLOAD\n")
    r = rep(r, "    mbar_wait(bars + sl, (uint32_t)((q / OKC_NS) & 1));\n",
            "    mbar_wait(bars + sl, (uint32_t)((q / OKC_NS) & 1));\n"
            "#if OKC_STP\n    if (warp == 0 && lane == 0) {\n      const unsigned long long stp_m1 = gtimer();\n"
            "      stp_mw += stp_m1 - stp_m0;\n"
            "      if (i == 0) p.dbg[blockIdx.x * STP_W + (PB ? 12 : 8)] = stp_m1;\n"
            "      if (i == nU - 1) p.dbg[blockIdx.x * STP_W + (PB ? 13 : 9)] = stp_m1;\n    }\n#endif\n")
    r = rep(r, "  seq = seq0 + nU;\n}\n",
            "#if OKC_STP\n  if (warp == 0 && lane == 0 && p.dbg) {\n    p.dbg[blockIdx.x * STP_W + (PB ? 20 : 19)] = stp_mw;\n"
            "    if (PB) { p.dbg[blockIdx.x * STP_W + 14] = stp_ws; p.dbg[blockIdx.x * STP_W + 15] = (unsigned long long)stp_nj; }\n  }\n#endif\n"
            "  seq = seq0 + nU;\n}\n")
    t = t[:i] + r + t[j:]
    # WS helper: last phase-A epilogue (doneA credited just above) and the end of its epilogue loop
    i = t.index("__device__ void ws_helper(const Params& p, Smem& S, unsigned char* ring) {")
    j = t.index("  __threadfence();\n  WS_JOIN();  // every epilogue store of this CTA is done before the grid barrier", i)
    h = rep(t[i:j], "    } else {\n      const float gsc = p.gsB[ce] * TWO62;\n",
            "#if OKC_STP\n      if (q == nA - 1 && lane == 0) STP(17);\n#endif\n    } else {\n      const float gsc = p.gsB[ce] * TWO62;\n")
    t = t[:i] + h + "#if OKC_STP\n  if (lane == 0) STP(18);\n#endif\n" + t[j:]
    t = rep(t, "    const int old = atomicAdd(bc, 1);", "    STP(16);\n    const int old = atomicAdd(bc, 1);")
    first, rest = t.split("\n", 1)
    t = (first + "\n# ROUND 2 STAMP PROBE COPY (problems/moe_w4a16/round2/make_stp.py, base fp_c1b.py " + FP_MD5[:8]
         + "): + dormant OKC_STP write-only stamps. Measurement only, never a submission.\n" + rest)
    out = os.path.join(HERE, "stp_c1b.py")
    open(out, "w", encoding="utf-8").write(t)
    print("wrote", os.path.relpath(out, ROOT), hashlib.md5(t.encode()).hexdigest())


if __name__ == "__main__":
    main()
