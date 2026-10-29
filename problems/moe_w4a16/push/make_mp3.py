#!/usr/bin/env python3
"""Generate cand_mp3.py: hard5 with a static four-stage round-robin tail."""
import hashlib
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
SRC = HERE.parent / "rebase" / "cand_vj_hard5.py"
OUT = HERE / "cand_mp3.py"


def main():
    src = SRC.read_text()

    def sub(old, new):
        nonlocal src
        count = src.count(old)
        if count != 1:
            raise RuntimeError(f"anchor found {count}x (want 1): {old[:120]!r}")
        src = src.replace(old, new)

    sub("# okc: problem=muse_moe_w4a16\n",
        "# okc: problem=muse_moe_w4a16\n"
        "# MoE push MP3: static fine-grained tail, four-stage groups, no scheduling atomics.\n")
    sub("#ifndef OKC_WGSREORD\n#define OKC_WGSREORD 1  // WGS: phase A starts with the trailing partial unit (see wgs_split)\n#endif",
        "#ifndef OKC_STAIL\n#define OKC_STAIL 1\n#endif\n"
        "#ifndef OKC_STAILPCT\n#define OKC_STAILPCT 20\n#endif\n"
        "#ifndef OKC_STAILG\n#define OKC_STAILG 4\n#endif\n"
        "static_assert(OKC_STAILG > 0 && OKC_STAILG <= 16, \"static tail group size\");\n"
        "#ifndef OKC_WGSREORD\n#define OKC_WGSREORD 1  // WGS: phase A starts with the trailing partial unit (see wgs_split)\n#endif")
    sub("#if OKC_WGS\n  int wgr[4];         // WGS: this CTA's phase A and phase B unit ranges\n#endif",
        "#if OKC_WGS\n  int wgr[4];         // WGS: this CTA's phase A and phase B unit ranges\n  int stail[2];\n#endif")
    sub("""__device__ __noinline__ void wgs_ranges(const Params& p, Smem& S) {
  const int nj = S.njF + S.njS;
  wgs_prefix(S, nj);
  wgs_range(S, nj, 0, blockIdx.x, gridDim.x, S.wgr[0], S.wgr[1]);
  wgs_range(S, nj, 1, blockIdx.x, gridDim.x, S.wgr[2], S.wgr[3]);""",
        """__device__ __noinline__ void wgs_ranges(const Params& p, Smem& S) {
  const int nj = S.njF + S.njS;
  wgs_prefix(S, nj);
  for (int pb = 0; pb < 2; ++pb) {
    int g0, g1;
    wgs_range(S, nj, pb, blockIdx.x, gridDim.x, g0, g1);
    const int total = nj << (9 - pb);
    int cut = total;
#if OKC_STAIL
    if (nj > 0 && OKC_STAILPCT > 0 && OKC_STAILPCT < 100) {
      const uint32_t tot = pb ? S.wtotB : S.wtot;
      cut = wgs_stage_at(S, nj, pb, tot * (100 - OKC_STAILPCT) / 100);
      cut = min(total, (cut + 15) & ~15);
    }
#endif
    S.stail[pb] = cut;
    S.wgr[2 * pb] = min(g0, cut);
    S.wgr[2 * pb + 1] = min(g1, cut);
  }""")
    sub("""      if (++ws == WGS_NS) { ws = 0; wph ^= 1; }
    }
  }
}
// x producer: one bulk copy per stage (lane 0): the job's x slice for the stage is contiguous in xA (phase A, written""",
        """      if (++ws == WGS_NS) { ws = 0; wph ^= 1; }
    }
#if OKC_STAIL
    const int total = (S.njF + S.njS) << (9 - pb);
    for (int gs = S.stail[pb] + blockIdx.x * OKC_STAILG; gs < total; gs += gridDim.x * OKC_STAILG) {
      const int ge = min(total, gs + OKC_STAILG);
      for (; gs < ge; ++gs, ++n) {
        const int u = gs >> 4, st = gs & 15;
        const int j = u >> ubl, ub = u & ((1 << ubl) - 1);
        if (n >= WGS_NS) wgs_wait(S.bars + BW_E + ws, wph ^ 1, 1000 + gs);
        uint64_t* bar = S.bars + BW_F + ws;
        const unsigned char* src = base + ((size_t)(((S.jE[j] << ubl) + ub) * 16 + st)) * (size_t)UNIT_BYTES;
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES) : "memory");
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\\n"
                     ::"r"(smem_u32(ring + ws * UNIT_BYTES)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(bar)) L2H_ARG : "memory");
        if (++ws == WGS_NS) { ws = 0; wph ^= 1; }
      }
    }
#endif
  }
}
// x producer: one bulk copy per stage (lane 0): the job's x slice for the stage is contiguous in xA (phase A, written""")
    sub("""      if (++xs == WGS_NX) { xs = 0; xph ^= 1; }
    }
  }
}
// phase A's x gather (all consumer threads of every CTA, once, at the start): this CTA's share of the jobs' padded rows""",
        """      if (++xs == WGS_NX) { xs = 0; xph ^= 1; }
    }
#if OKC_STAIL
    const int total = (S.njF + S.njS) << (9 - pb);
    for (int gs = S.stail[pb] + blockIdx.x * OKC_STAILG; gs < total; gs += gridDim.x * OKC_STAILG) {
      const int ge = min(total, gs + OKC_STAILG);
      for (; gs < ge; ++gs, ++n) {
        const int u = gs >> 4, st = gs & 15;
        const int j = u >> ubl;
        if (n >= WGS_NX) wgs_wait(S.bars + BX_E + xs, xph ^ 1, 2000000 + gs);
        if (j != curj) {
          curj = j;
          npad = ((S.jC[j] + 7) >> 3) << 3;
          jb = xsrc + (size_t)S.jrow[j] * HD;
          if (!pb && !(OKC_WGSX & 8)) { while (ld_acquire(p.xready + j) < npad) __nanosleep(32); }
        }
        if (pb && !(OKC_WGSX & 8)) { while (ld_acquire(p.doneAs + j * 16 + st) < 8) __nanosleep(32); }
        uint64_t* bar = S.bars + BX_F + xs;
        const uint32_t bytes = (uint32_t)npad * 512u;
        NP_GLOBAL_PROXY_FENCE();
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\\n"
                     ::"r"(smem_u32(xring + xs * WGS_XS)), "l"(jb + (size_t)st * npad * 256), "r"(bytes), "r"(smem_u32(bar)) : "memory");
        if (++xs == WGS_NX) { xs = 0; xph ^= 1; }
      }
    }
#endif
  }
}
// phase A's x gather (all consumer threads of every CTA, once, at the start): this CTA's share of the jobs' padded rows""")
    sub("""template <bool PB>
__device__ __forceinline__ void wgs_phase(const Params& p, Smem& S, unsigned char* ring, int g0, int g1, int& seq) {""",
        """__device__ __forceinline__ int wgs_tail_cta(const Smem& S, int pb, int u) {
  return (int)(((u * 16 - S.stail[pb]) / OKC_STAILG) % gridDim.x);
}
template <bool PB>
__device__ __forceinline__ void wgs_phase(const Params& p, Smem& S, unsigned char* ring, int g0, int g1, int& seq) {""")
    sub("""  WgsPend pd{0, 0, 0, 0};
#pragma unroll 1
  for (int gs = wgs_split(PB, g0, g1), ge = g1;;) {
    if (gs >= ge) {  // [sp, g1) done: then [g0, sp); the bounds come back from smem (no extra live state)
      const int a0 = S.wgr[2 * PB], a1 = S.wgr[2 * PB + 1], sp = wgs_split(PB, a0, a1);
      if (ge == a1 && sp > a0) { gs = a0; ge = sp; } else break;
    }
    const int u = gs >> 4, s0 = gs & 15, s1 = min(16, s0 + (ge - gs));
    // a unit split between CTAs: its fixup slot is the CTA holding its first stage
    const int slot = (s1 - s0 == 16) ? -1 : (s0 == 0 ? (int)blockIdx.x : wgs_cta_of(S, PB, u << 4, gridDim.x));""",
        """  WgsPend pd{0, 0, 0, 0};
  bool tail = false;
#pragma unroll 1
  for (int gs = wgs_split(PB, g0, g1), ge = g1;;) {
    if (gs >= ge) {  // [sp, g1) done: then [g0, sp); the bounds come back from smem (no extra live state)
      const int a0 = S.wgr[2 * PB], a1 = S.wgr[2 * PB + 1], sp = wgs_split(PB, a0, a1);
      if (!tail && ge == a1 && sp > a0) { gs = a0; ge = sp; }
      else {
#if OKC_STAIL
        if (!tail) {
          gs = S.stail[PB] + blockIdx.x * OKC_STAILG;
          ge = (S.njF + S.njS) << (9 - PB);
          tail = true;
        }
        if (gs >= ge) break;
#else
        break;
#endif
      }
    }
    const int u = gs >> 4, s0 = gs & 15;
    const int s1 = tail ? min(16, s0 + min(OKC_STAILG, ge - gs)) : min(16, s0 + (ge - gs));
    // a unit split between CTAs: its fixup slot is the CTA holding its first stage
    const int slot = (s1 - s0 == 16) ? -1 : tail ? wgs_tail_cta(S, PB, u) : (s0 == 0 ? (int)blockIdx.x : wgs_cta_of(S, PB, u << 4, gridDim.x));""")
    sub("""    gs += s1 - s0;
  }
  wgs_flush<PB>(p, S, pd);""",
        """    if (tail) gs += OKC_STAILG;
    else gs += s1 - s0;
  }
  wgs_flush<PB>(p, S, pd);""")
    sub('name=f"okc_moe_w4a16_v216h5_{tag}_sm{arch}"', 'name=f"okc_moe_w4a16_mp3_{tag}_sm{arch}"')
    OUT.write_text(src)
    print(f"wrote {OUT} md5={hashlib.md5(src.encode()).hexdigest()} base={SRC}")


if __name__ == "__main__":
    main()
