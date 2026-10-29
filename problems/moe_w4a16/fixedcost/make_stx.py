#!/usr/bin/env python3
"""MoE fixed-cost lab: STAMP PROBE COPY of push c1 (unitready/cand_push_c1.py md5 91fa031c) -> stx_c1.py.
OKC_DEBUG + OKC_STX debug-only stamps (release builds compile none of it; default defines = c1's device code):
dbg[G*8 + c*16 + k], k: 0 first weight unit/stage landed (phase A), 1 first x landed (WGS), 2 first wgmma group
committed (WGS), 3 last phase-A unit landed (skinny) / last phase-A MMA retired (WGS), 4 first phase-B unit / x landed,
5 last phase-B unit landed (skinny) / last phase-B MMA retired (WGS), 6 WGS weight producer's first TMA issue,
8 grid-barrier arrive. Existing DBG slots dbg[c*8 + k]: 0 start, 1 routed, 7 WGS gathered, 6 WGS joined, 2 A done,
3 B done, 4 barrier passed, 5 exit.   python3 make_stx.py"""
import hashlib
import os

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "unitready", "cand_push_c1.py")
C1_MD5 = "91fa031c6b8a33c0101f3ba4cefce8c1"


def rep(t, old, new):
    assert t.count(old) == 1, (t.count(old), old[:100])
    return t.replace(old, new)


def main():
    import sys
    src = sys.argv[1] if len(sys.argv) > 1 else SRC   # c1 (default) or a c1-derived candidate (e.g. cand_eg.py)
    outname = sys.argv[2] if len(sys.argv) > 2 else "stx_c1.py"
    t = open(src, encoding="utf-8").read()
    md5 = hashlib.md5(t.encode()).hexdigest()
    assert md5.startswith("91fa031c") or src != SRC, md5
    for nm in ("okc_moe_w4a16_c1_", "okc_moe_w4a16_c1b_", "okc_moe_w4a16_eg_"):
        t = t.replace('name=f"' + nm + '{tag}_sm{arch}"', 'name=f"okc_moe_w4a16_c1_{tag}_sm{arch}"')
    t = rep(t, "# MoE push c1 (problems/moe_w4a16/unitready/make_c1.py)",
            "# FIXED-COST STAMP PROBE COPY (problems/moe_w4a16/fixedcost/make_stx.py): c1 + OKC_DEBUG/OKC_STX stamps. Measurement only.\n"
            "# MoE push c1 (problems/moe_w4a16/unitready/make_c1.py)")
    t = rep(t, 'name=f"okc_moe_w4a16_c1_{tag}_sm{arch}"', 'name=f"okc_moe_w4a16_' + ("stx" if outname == "stx_c1.py" else outname[:-3].replace("_", "")) + '_{tag}_sm{arch}"')
    t = rep(t, "#define DBG(k) do {", """#ifndef OKC_STX
#define OKC_STX 0  // fixed-cost probe: extra stamps (OKC_DEBUG builds only)
#endif
#define STX(k) do { if (OKC_DEBUG && OKC_STX && p.dbg) p.dbg[gridDim.x * 8 + blockIdx.x * 16 + (k)] = gtimer(); } while (0)
#define STX1(k) do { if (OKC_DEBUG && OKC_STX && p.dbg) { unsigned long long* _s = p.dbg + gridDim.x * 8 + blockIdx.x * 16 + (k); if (*_s == 0ull) *_s = gtimer(); } } while (0)
#define DBG(k) do {""")
    # skinny ring (TINY / TINY2 / MID): unit landed
    t = rep(t, "    mbar_wait(bars + sl, (uint32_t)((q / OKC_NS) & 1));",
            "    mbar_wait(bars + sl, (uint32_t)((q / OKC_NS) & 1));\n"
            "    if (OKC_DEBUG && OKC_STX && warp == 0 && lane == 0) { if (!PB) { if (i == 0) STX(0); STX(3); } else { if (i == 0) STX(4); STX(5); } }")
    # WGS consumer
    t = rep(t, "    wgs_wait(S.bars + BW_F + ws, (uint32_t)(seq / WGS_NS) & 1u, 3000000 + seq);",
            "    wgs_wait(S.bars + BW_F + ws, (uint32_t)(seq / WGS_NS) & 1u, 3000000 + seq);\n"
            "    if (OKC_DEBUG && OKC_STX && tid == 0 && !PB) STX1(0);")
    t = rep(t, "    wgs_wait(S.bars + BX_F + xs, (uint32_t)(seq / WGS_NX) & 1u, 4000000 + seq);",
            "    wgs_wait(S.bars + BX_F + xs, (uint32_t)(seq / WGS_NX) & 1u, 4000000 + seq);\n"
            "    if (OKC_DEBUG && OKC_STX && tid == 0) { if (!PB) STX1(1); else STX1(4); }")
    t = rep(t, "        wg_commit();", "        wg_commit();\n        if (OKC_DEBUG && OKC_STX && tid == 0 && !PB && ci == 0) STX1(2);")
    t = rep(t, """  for (int st = s0 + 1; st < s1; ++st) stage(std::false_type{});
  wg_wait<0>();""", """  for (int st = s0 + 1; st < s1; ++st) stage(std::false_type{});
  wg_wait<0>();
  if (OKC_DEBUG && OKC_STX && tid == 0) STX(PB ? 5 : 3);""")
    t = rep(t, "      uint64_t* bar = S.bars + BW_F + ws;", "      uint64_t* bar = S.bars + BW_F + ws;\n      if (OKC_DEBUG && OKC_STX && n == 0) STX(6);")
    t = rep(t, "    const int old = atomicAdd(bc, 1);", "    STX(8);\n    const int old = atomicAdd(bc, 1);")
    out = os.path.join(HERE, outname)
    open(out, "w", encoding="utf-8").write(t)
    print(outname, hashlib.md5(t.encode()).hexdigest())


if __name__ == "__main__":
    main()
