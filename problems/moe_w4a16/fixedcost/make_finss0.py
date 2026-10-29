#!/usr/bin/env python3
"""MoE fixed-cost lab FINSS0 on push c1b (unitready/cand_push_c1b.py md5 832a2eae) -> cand_finss0.py.
Define-only: the WGS MAIN build gets -DOKC_WGSFINSS=0. The phase-B epilogue forms each route's sum of squares (warp
shuffles + atomicAdd into ss, the skinny builds' path), and the final pass is the column-parallel single pass (OKC_FINCOL:
item = (token, 1024 columns), one ss + ybuf read per route) instead of WGSFINSS's per-token two-pass final (sum of squares
from y, then y again, one token per CTA). MEASURED 0547: one token's two-pass final takes ~4.6 us at bs32 (exit max -
barrier pass), 7.3 us for two tokens at bs256. TINY / TINY2 / MID / fallback: unchanged.   python3 make_finss0.py"""
import hashlib
import os

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "unitready", "cand_push_c1b.py")


def rep(t, old, new):
    assert t.count(old) == 1, (t.count(old), old[:100])
    return t.replace(old, new)


def main():
    t = open(SRC, encoding="utf-8").read()
    assert hashlib.md5(t.encode()).hexdigest().startswith("832a2eae")
    t = rep(t, "# MoE push c1 (problems/moe_w4a16/unitready/make_c1.py)",
            "# MoE fixed-cost FINSS0 (problems/moe_w4a16/fixedcost/make_finss0.py): c1b + -DOKC_WGSFINSS=0 in the WGS build\n"
            "# (epilogue sum of squares, single-pass column-parallel final). Lab candidate.\n"
            "# MoE push c1 (problems/moe_w4a16/unitready/make_c1.py)")
    t = rep(t, 'name=f"okc_moe_w4a16_c1b_{tag}_sm{arch}"', 'name=f"okc_moe_w4a16_fss0_{tag}_sm{arch}"')
    t = rep(t, 'MAIN_DEFINES = ("-DOKC_NW=16", "-DOKC_FAST1=0", "-DOKC_EPI4=0", "-DOKC_WGS=1")          # compile-time variant used by kernel_fn',
            'MAIN_DEFINES = ("-DOKC_NW=16", "-DOKC_FAST1=0", "-DOKC_EPI4=0", "-DOKC_WGS=1", "-DOKC_WGSFINSS=0")  # fixed-cost FINSS0: epilogue ss + column final')
    out = os.path.join(HERE, "cand_finss0.py")
    open(out, "w", encoding="utf-8").write(t)
    print("cand_finss0.py", hashlib.md5(t.encode()).hexdigest())


if __name__ == "__main__":
    main()
