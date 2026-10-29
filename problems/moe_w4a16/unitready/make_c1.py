#!/usr/bin/env python3
"""MoE push combined candidate c1: hard5 (rebase/cand_vj_hard5.py, md5 b5569bc7)
  + TG (unitready two-group phase order) gated to the TINY build (M <= 4, so the scored bs1): every TG hunk is
    #if OKC_UR / TG / #else / hard5 / #endif and only TINY_DEFINES sets -DOKC_UR=1 (box 0519: bs1 0.9672 REAL WIN;
    bs8 / bs16 REAL LOSS, so TINY2 / MID keep hard5's order and code);
  + MP1's bs16 -> WGS piece only: MID_MAX_M 16 -> 15 (Kimi, problems/moe_w4a16/push/make_mp1.py; box 0514 bs16 0.9878
    REAL WIN). MP1's bs17-32 NS4 / FT32 / GS1 / MMAX hunks are NOT taken (0514 bs32 REAL LOSS).
  No L2R. python3 make_c1.py -> cand_push_c1.py"""
import hashlib
import importlib.util
import os

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("make_ur", os.path.join(HERE, "make_ur.py"))
mu = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mu)


def main():
    t = open(mu.SRC, encoding="utf-8").read()
    assert hashlib.md5(t.encode()).hexdigest() == mu.BASE_MD5
    t = mu.make_tg(t, gate=True)
    t = mu.rep(t, "# unitready TG (lab, problems/moe_w4a16/unitready/make_ur.py tg): hard5 + two-group phase order in the WS builds.",
               "# MoE push c1 (problems/moe_w4a16/unitready/make_c1.py): hard5 + TG gated to the TINY build (OKC_UR) + MID_MAX_M 15\n"
               "# (bs16 on the WGS build, MP1's piece). Lab candidate.")
    t = mu.rep(t, 'name=f"okc_moe_w4a16_urtg_{tag}_sm{arch}"', 'name=f"okc_moe_w4a16_c1_{tag}_sm{arch}"')
    t = mu.rep(t, "#define UR_J0(J) (((J) + 1) >> 1)",
               "#define UR_J0(J) (((J) + 1) >> 1)\n#ifndef OKC_UR\n#define OKC_UR 0  // push c1: TG on (the TINY build sets it); off = hard5's WS code\n#endif")
    i = t.index("\nTINY_DEFINES = (")
    j = t.index("\n", i + 1)
    t = t[:j + 1] + 'TINY_DEFINES = TINY_DEFINES + ("-DOKC_UR=1",)  # push c1: TG (two-group phase order) in the M <= 4 build only (0519)\n' + t[j + 1:]
    t = mu.rep(t, "MID_MAX_M = 16  # M 17..63 runs on the WGS MAIN build (v179: faster than the v122c MID kernel at bs32)",
               "MID_MAX_M = 15  # push c1 (MP1's piece, 0514 bs16 0.9878): M 16..63 runs on the WGS MAIN build")
    out = os.path.join(HERE, "cand_push_c1.py")
    open(out, "w", encoding="utf-8").write(t)
    print("cand_push_c1.py", hashlib.md5(t.encode()).hexdigest())


if __name__ == "__main__":
    main()
