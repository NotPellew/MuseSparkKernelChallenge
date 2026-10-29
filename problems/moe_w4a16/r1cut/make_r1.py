#!/usr/bin/env python3
"""R1-lite (KernelLab zzg, 2026-10-29): complementary A / B cut in the WS non-TG skinny builds (TINY2 = bs8, MID = bs16).
Measurement probe only, never a submission. Generated from round3/r3_c1b.py (make_r3.py, md5 asserted; default builds'
device code = c1b 832a2eae) with asserted string edits:

  r1_c1b.py  extension prefix okc_moe_w4a16_r1c_ (own modules: never clobbers the warmed r3_ builds) + one dormant macro:
    OKC_R1C=1  (default 0 -> default device code unchanged)  phase B's per-CTA range becomes
               [floor((nA+nB) c / G) - floor(nA c / G), floor((nA+nB)(c+1) / G) - floor(nA (c+1) / G))
               so a CTA that got an A round-up gets no B round-up: every CTA's A + B total is floor / ceil((nA+nB) / G)
               (bs8 J=5: 52 CTAs at 30 units -> 12; bs16 J=15: max 89 -> 88). Ranges stay contiguous and in job order;
               A is unchanged. The helper (S.wsr[2..3], written by tid 0 before WS_JOIN) and the compute warps
               (run_phase<true>) use the same range. #error in TG (OKC_UR) builds and if the skinny dyn pool is on.
               zx's full R1 (cost-weighted cut) is NOT built: zx's sim says its cost part adds nothing at bs16 beyond
               this integer cut and loses at bs8 in p2 (zzg).

  python3 problems/moe_w4a16/r1cut/make_r1.py
"""
import hashlib
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
SRC = os.path.join(ROOT, "problems", "moe_w4a16", "round3", "r3_c1b.py")
R3_MD5 = "f67c80f62bad94217d0394a260196544"
R3_COMMIT = "0fa3a35e"   # MoE round 3 staged #HOLD (r3_c1b.py f67c80f6)


def rep(t, old, new, n=1):
    c = t.count(old)
    assert c == n, (c, n, old[:100])
    return t.replace(old, new)


def main():
    raw = open(SRC, "rb").read()
    if hashlib.md5(raw).hexdigest() != R3_MD5:   # round 3b (22:28) edits r3_c1b.py in the tree: use the committed f67c80f6
        import subprocess
        raw = subprocess.run(["git", "-C", ROOT, "show", R3_COMMIT + ":problems/moe_w4a16/round3/r3_c1b.py"],
                             capture_output=True, check=True).stdout
    assert hashlib.md5(raw).hexdigest() == R3_MD5, "no r3_c1b.py f67c80f6 (tree or git " + R3_COMMIT + ")"
    t = raw.decode()
    t = rep(t, "okc_moe_w4a16_r3_", "okc_moe_w4a16_r1c_", n=2)
    t = rep(t, "# ROUND 3 PROBE COPY (", "# R1-LITE PROBE COPY (problems/moe_w4a16/r1cut/make_r1.py, base round3/r3_c1b.py "
            + R3_MD5[:8] + ": + dormant OKC_R1C) of ROUND 3 PROBE COPY (")
    t = rep(t, "#ifndef OKC_SKSM\n",
            "#ifndef OKC_R1C\n#define OKC_R1C 0  // R1-lite (zzg): complementary A / B cut, WS non-TG skinny builds\n#endif\n"
            "#if OKC_R1C && !(OKC_TINY && OKC_WS)\n#error \"OKC_R1C: WS tiny builds only\"\n#endif\n"
            "#ifndef OKC_SKSM\n")
    t = rep(t, "    S.wsr[2] = muldiv_g(nB, c, G, rG); S.wsr[3] = muldiv_g(nB, c + 1, G, rG);\n#endif\n",
            "#if OKC_R1C\n"
            "#if SKDYN\n#error \"OKC_R1C assumes no skinny dyn pool (run_phase's B range = S.wsr)\"\n#endif\n"
            "    // R1-lite: B boundary = floor((nA + nB) c / G) - floor(nA c / G) -> A + B per CTA = floor / ceil((nA + nB) / G)\n"
            "    // ((nA + nB) * G <= 88 * 768 * 132 < 2^24: muldiv_g stays exact)\n"
            "    S.wsr[2] = muldiv_g(nA + nB, c, G, rG) - S.wsr[0]; S.wsr[3] = muldiv_g(nA + nB, c + 1, G, rG) - S.wsr[1];\n"
            "#else\n"
            "    S.wsr[2] = muldiv_g(nB, c, G, rG); S.wsr[3] = muldiv_g(nB, c + 1, G, rG);\n"
            "#endif\n#endif\n")
    t = rep(t, "#if OKC_UR\n  (void)cpf; (void)cBn; (void)v0; (void)v1;\n",
            "#if OKC_UR\n#if OKC_R1C\n#error \"OKC_R1C: not for TG (OKC_UR) builds\"\n#endif\n  (void)cpf; (void)cBn; (void)v0; (void)v1;\n")
    t = rep(t, "  (void)cpf; (void)cBn;\n  skinny_ring_ws<PB>(p, S, v0, v1, reinterpret_cast<unsigned char*>(xbuf), S.bars, S.seq);\n",
            "  (void)cpf; (void)cBn;\n"
            "#if OKC_R1C\n  if (PB) { v0 = S.wsr[2]; v1 = S.wsr[3]; }  // R1-lite: the helper's complementary B range\n#endif\n"
            "  skinny_ring_ws<PB>(p, S, v0, v1, reinterpret_cast<unsigned char*>(xbuf), S.bars, S.seq);\n")
    p = os.path.join(HERE, "r1_c1b.py")
    open(p, "w", encoding="utf-8").write(t)
    print("wrote", os.path.relpath(p, ROOT), hashlib.md5(t.encode()).hexdigest())


if __name__ == "__main__":
    main()
