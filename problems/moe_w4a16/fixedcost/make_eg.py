#!/usr/bin/env python3
"""MoE fixed-cost lab EG (early weight stream) on push c1b (unitready/cand_push_c1b.py md5 832a2eae; c1 with MID_MAX_M 16) -> cand_eg.py.

WGS (bs >= 17): hard5's weight producer starts at the CTA-wide join, i.e. after route + jrow scan + the whole x
gather (MEASURED 0547 stamps: weights issued at 4.3 / 4.6 / 6.0 / 8.8 us after the first CTA start at bs16/32/128/256,
DRAM idle before). EG starts it as soon as this CTA's consumers have ISSUED their x-gather loads (first GATHB batch) and
the x producer has computed the stage ranges: named barrier 8 (NT consumers arrive after the first batch's loads, the x
producer arrives after wgs_ranges + fence.cta, the weight producer syncs). The x reads go first, so the weight burst
does not delay them (the ES variant, M-B256-ES, started at the ranges, ahead of the gather loads: NOISE). Barrier 2
(the join) then counts NT + 32. TINY / TINY2 / MID: untouched (their FAST1 already issues at entry).
python3 make_eg.py"""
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
            "# MoE fixed-cost EG (problems/moe_w4a16/fixedcost/make_eg.py): c1b + the WGS weight producer starts once the x-gather\n"
            "# loads are issued (named barrier 8), not at the join after the whole gather. Lab candidate.\n"
            "# MoE push c1 (problems/moe_w4a16/unitready/make_c1.py)")
    t = rep(t, 'name=f"okc_moe_w4a16_c1b_{tag}_sm{arch}"', 'name=f"okc_moe_w4a16_eg_{tag}_sm{arch}"')
    t = rep(t, """#define WS_JOIN() asm volatile("barrier.sync 2, %0;\\n" ::"n"(NTL) : "memory")""",
            """#define WS_JOIN() asm volatile("barrier.sync 2, %0;\\n" ::"n"(NTL) : "memory")
// fixed-cost EG (WGS): the weight producer leaves barrier 2 (it starts at barrier 8); consumers + x producer join here
#define WGS_JOIN_EG() asm volatile("barrier.sync 2, %0;\\n" ::"n"(NT + 32) : "memory")""")
    # weight producer: start at barrier 8
    t = rep(t, """__device__ void wgs_wproducer(const Params& p, Smem& S, unsigned char* ring) {
  WS_JOIN();  // routing tables and this CTA's stage ranges are ready""",
            """__device__ void wgs_wproducer(const Params& p, Smem& S, unsigned char* ring) {
  static_assert(OKC_WGSPR, "fixed-cost EG: the x producer computes the stage ranges");
  static_assert(OKC_GATHB > 0, "fixed-cost EG: the batched gather arrives at barrier 8");
  // fixed-cost EG: routing tables ready (the consumers arrive after route + their first gather loads) and this CTA's
  // stage ranges ready (the x producer arrives after wgs_ranges); the x gather itself is still in flight
  asm volatile("barrier.sync 8, %0;\\n" ::"n"(NTL) : "memory");""")
    # x producer: arrive at barrier 8 after the ranges, then the (smaller) join
    t = rep(t, """  if ((threadIdx.x & 31) == 0) wgs_ranges(p, S);
  __syncwarp();
#endif
  WS_JOIN();  // routing tables and this CTA's stage ranges are ready""",
            """  if ((threadIdx.x & 31) == 0) wgs_ranges(p, S);
  __syncwarp();
  __threadfence_block();
  asm volatile("barrier.arrive 8, %0;\\n" ::"n"(NTL) : "memory");  // fixed-cost EG: the ranges -> the weight producer
#endif
  WGS_JOIN_EG();  // routing tables and this CTA's stage ranges are ready, and this CTA's x gather is done""")
    # consumers: arrive at barrier 8 once the first gather batch's loads are issued
    t = rep(t, """#pragma unroll
    for (int k = 0; k < GB; ++k)
      if (d[k]) *d[k] = v[k];
  }
#else""", """#pragma unroll
    for (int k = 0; k < GB; ++k)
      if (d[k]) *d[k] = v[k];
  }
  // fixed-cost EG: every x read of this CTA's gather share is issued (and its stores): the weight producer may start
  asm volatile("barrier.arrive 8, %0;\\n" ::"n"(NTL) : "memory");
#else""")
    t = rep(t, """#if !OKC_WGSPR
  if (tid == 0) wgs_ranges(p, S);
#endif
  WS_JOIN();""", """#if !OKC_WGSPR
  if (tid == 0) wgs_ranges(p, S);
#endif
  WGS_JOIN_EG();  // fixed-cost EG: the weight producer is not in this join""")
    out = os.path.join(HERE, "cand_eg.py")
    open(out, "w", encoding="utf-8").write(t)
    print("cand_eg.py", hashlib.md5(t.encode()).hexdigest())


if __name__ == "__main__":
    main()
