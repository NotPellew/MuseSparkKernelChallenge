#!/usr/bin/env python3
"""Cut the shipped RR code out of cand_reread_sonnet.py into rr_extract.inc (host-compilable with rr_test.cpp stubs)."""
import re, sys, os
here = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(here, sys.argv[1] if len(sys.argv) > 1 else "cand_reread_sonnet.py"), encoding="utf-8").read()
def cut(a, b, incl_b=False):
    i = src.index(a); j = src.index(b, i)
    return src[i:j + (len(b) if incl_b else 0)]
cost = cut("constexpr unsigned long long wgs_pack8", "#ifndef OKC_WGSPROF")
rr = cut("// ---- RR: split-expert chunk interleave", "__device__ void wgs_wproducer")
tail = cut("// cost-weighted stage ranges: per-stage cost", "#endif\n\ntemplate <bool PB, bool BIG>")
split = cut("__device__ __forceinline__ int wgs_split(int pb", "__device__ void wgs_ranges(const Params& p, Smem& S);")
open(os.path.join(here, "rr_extract.inc"), "w").write("\n".join([cost, split, rr, tail]))
print("rr_extract.inc written", len(cost), len(split), len(rr), len(tail))
