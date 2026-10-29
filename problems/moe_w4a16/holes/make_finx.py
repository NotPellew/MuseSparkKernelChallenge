#!/usr/bin/env python3
"""MoE holes, option 2: STAMP PROBE COPY of c1b for the WGS final pass -> finx_c1b.py. Measurement only.
Input: fixedcost/stx_c1b.py (md5 13d9a5d2 = c1b 832a2eae + the OKC_DEBUG / OKC_STX wait-point stamps). Adds, in the WGS
WGSFINSS 2-pass final (OKC_DEBUG + OKC_STX builds only), per CTA (tid 0) STX slots:
  13 final start (after the flag zeroing)   9 pass-1 y loads landed (first token)   10 reduce done (2nd CTA_SYNC)
  11 pass-2 landed (acc formed, before the store)   12 first token round end   14 last token round end
and the arm OKC_TWPF (default 0): right after route(), threads 0 / 1 issue prefetch.global.L2 for the topk_w line of this
CTA's final tokens (tk = blockIdx.x, + gridDim.x), which the WGS final otherwise reads cold from DRAM in pass 2.
Release builds compile none of it (OKC_TWPF=0, OKC_DEBUG=0).   python3 problems/moe_w4a16/holes/make_finx.py"""
import hashlib
import os

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "fixedcost", "stx_c1b.py")


def rep(t, old, new):
    assert t.count(old) == 1, (t.count(old), old[:100])
    return t.replace(old, new)


def main():
    t = open(SRC, encoding="utf-8").read()
    assert hashlib.md5(t.encode()).hexdigest().startswith("13d9a5d2")
    t = rep(t, "# FIXED-COST STAMP PROBE COPY (problems/moe_w4a16/fixedcost/make_stx.py)",
            "# WGS FINAL STAMP PROBE COPY (problems/moe_w4a16/holes/make_finx.py): stx_c1b + final-pass stamps + OKC_TWPF arm.\n"
            "# FIXED-COST STAMP PROBE COPY (problems/moe_w4a16/fixedcost/make_stx.py)")
    t = rep(t, 'name=f"okc_moe_w4a16_stxc1b_{tag}_sm{arch}"', 'name=f"okc_moe_w4a16_finxc1b_{tag}_sm{arch}"')
    t = rep(t, "#ifndef OKC_STX\n", "#ifndef OKC_TWPF\n#define OKC_TWPF 0  // holes probe: L2 prefetch of the WGS final's topk_w lines after route\n#endif\n#ifndef OKC_STX\n")
    t = rep(t, """  route(p, S);
#if OKC_WGS && OKC_WGSPR""", """  route(p, S);
#if OKC_WGS && OKC_TWPF
  if (tid < 2) {  // this CTA's final tokens (one 32 B topk_w row each): into L2 long before pass 2 reads them
    const int tkp = blockIdx.x + tid * (int)gridDim.x;
    if (tkp < p.M) asm volatile("prefetch.global.L2 [%0];" ::"l"(p.topk_w + (size_t)tkp * 8) : "memory");
  }
#endif
#if OKC_WGS && OKC_WGSPR""")
    t = rep(t, """    const int lane = tid & 31, warp = WARP_IDX(tid);
    for (int tk = blockIdx.x; tk < p.M; tk += gridDim.x) {""", """    const int lane = tid & 31, warp = WARP_IDX(tid);
    if (OKC_DEBUG && OKC_STX && tid == 0) STX(13);
    for (int tk = blockIdx.x; tk < p.M; tk += gridDim.x) {""")
    t = rep(t, """          ps[sl] = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w + b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
        }
      }
""", """          ps[sl] = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w + b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
        }
      }
      if (OKC_DEBUG && OKC_STX && tid == 0) {  // the stamp waits for this thread's pass-1 values
        asm volatile("" ::"f"(ps[0]), "f"(ps[1]), "f"(ps[2]), "f"(ps[3]), "f"(ps[4]), "f"(ps[5]), "f"(ps[6]), "f"(ps[7]));
        STX1(9);
      }
""")
    t = rep(t, """        red[NW * 8 + tid] = tsum;
      }
      CTA_SYNC();
""", """        red[NW * 8 + tid] = tsum;
      }
      CTA_SYNC();
      if (OKC_DEBUG && OKC_STX && tid == 0) STX1(10);
""")
    t = rep(t, """      uint4 o;
      uint32_t* ow = reinterpret_cast<uint32_t*>(&o);""", """      if (OKC_DEBUG && OKC_STX && tid == 0) {
        asm volatile("" ::"f"(acc[0]), "f"(acc[1]), "f"(acc[2]), "f"(acc[3]), "f"(acc[4]), "f"(acc[5]), "f"(acc[6]), "f"(acc[7]));
        STX1(11);
      }
      uint4 o;
      uint32_t* ow = reinterpret_cast<uint32_t*>(&o);""")
    t = rep(t, "      CTA_SYNC();  // red is reused by the next token\n",
            "      CTA_SYNC();  // red is reused by the next token\n      if (OKC_DEBUG && OKC_STX && tid == 0) { STX1(12); STX(14); }\n")
    out = os.path.join(HERE, "finx_c1b.py")
    open(out, "w", encoding="utf-8").write(t)
    print("finx_c1b.py", hashlib.md5(t.encode()).hexdigest())


if __name__ == "__main__":
    main()
