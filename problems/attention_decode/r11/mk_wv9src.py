"""Round 11: WV9 source with consumer-side instruction cuts as new VAR bits (the board configs, VAR <= 32, keep their
code path: every change below sits behind `if constexpr` on a new bit or is a no-op for them).
  64  DR  exact deferred rescale: a vote.any over the warp skips the max shuffles, the 2 alpha ex2 and the O / l rescale
          when no thread's tile max exceeds its row's running max (bit-identical to the board when ex2(0) == 1).
  128 LZ  lazy max (FA4-style): the reference max m stays while every score of the tile is <= m + TAU (log2 units);
          when exceeded: exact max + DELTA (1.0) headroom and the usual rescale. P <= 2^(8 + TAU) = 430 < 448.
  1024 LZW (with 128) wider: offset 7, TAU 1.75: P <= 2^(7 + 1.75) = 430, a slow tile only above max + 2.75.
  256 TS  row sum on the tensor core: PV as m64n72k32 against V^T + a constant ones row (n = 64) and 7 zero rows per
          head block; l = O[:, 64] (sum of the E4M3 P actually multiplied, rescaled with O). No FADD row sum.
  8192 TM tree max per row (bit-identical). (Tried, dropped: two P buffers + unroll x2 so softmax(k) overlaps PV(k-1):
          ptxas serializes every wgmma, "insufficient register resources for the wgmma pipeline".)
  4096 LD loader: 32-bit row byte offsets, one per row for K and V (host guard: both caches < 2^31 bytes).
  2048 TR transposer: per-unit index math hoisted out of the (now unrolled) unit loop; bit-identical addresses.
  512 DS  descriptor / stage arithmetic: unsigned stage index, descriptors from (addr >> 4) + constant (identical bits
          for 16-byte aligned shared addresses < 2^18), kv head broadcast from lane 0 (warp-uniform for ptxas).
usage: python r11/mk_wv9src.py <board wv9 .cu> <out .cu> [cfg-list]
"""
import sys

src_p, out_p = sys.argv[1:3]
cfgs = sys.argv[3] if len(sys.argv) > 3 else None
s = open(src_p).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (n, old[:120])
    s = s.replace(old, new)


# ---- Lay: TS adds 1 KB (8 rows x 128 B) per V^T head block; BN128 head blocks 9216 apart
rep("""template <int BN, int ST, bool TU>
struct Lay {
  static constexpr int TB = BN * 128;                    // one [BN][128 B] tile
  static constexpr int SB = 3 * TB;                      // K, V raw, V^T""",
    """template <int BN, int ST, bool TU, bool TS = false>
struct Lay {
  static constexpr int TB = BN * 128;                    // one [BN][128 B] tile
  // r11 TS: each V^T head block gets 8 more rows (n = 64 ones, 65..71 zeros); BN128: 2 head blocks of 9 KB
  static constexpr int VTH = (TS && BN == 128) ? 9216 : 8192;  // V^T head block stride (BN128)
  static constexpr int VTB = TS ? (BN == 128 ? 2 * 9216 : TB + 1024) : TB;
  static constexpr int SB = 2 * TB + VTB;                // K, V raw, V^T""")

# ---- wgmma m64n72k32 (TS) + its emulation
rep("""#else
WDEV void ldsm_x4(""", """// r11 TS: O[64 x 72] += P[64 x 32] Vt[72 x 32]^T (rows 64..71 = ones / zeros: O[:, 64] = row sum of P)
WDEV void wg_pv9(float (&d)[36], const uint32_t* a, uint64_t db) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,"
      "%28,%29,%30,%31,%32,%33,%34,%35}, {%36,%37,%38,%39}, %40, 1, 1, 1;\\n"
      : W9R8(d, 0), W9R8(d, 8), W9R8(d, 16), W9R8(d, 24), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}
#else
WDEV void ldsm_x4(""")
rep("""WDEV void emu_pv8(float (&d)[32], const uint32_t* a, uint32_t vtb, int cb, int lane) {
  const int mi = lane >> 3, rr = lane & 7;
#pragma unroll
  for (int nt = 0; nt < 8; nt += 2) {
    uint32_t b0, b1, b2, b3;
    const int r = 8 * nt + rr + 8 * (mi >> 1);
    ldsm_x4(vtb + swz(r, (cb >> 4) + (mi & 1)), b0, b1, b2, b3);
    mma_e4m3(&d[4 * nt], a[0], a[1], a[2], a[3], b0, b1);
    mma_e4m3(&d[4 * nt + 4], a[0], a[1], a[2], a[3], b2, b3);
  }
}""", """template <int N>
WDEV void emu_pvn(float (&d)[N], const uint32_t* a, uint32_t vtb, int cb, int lane) {
  const int mi = lane >> 3, rr = lane & 7;
#pragma unroll
  for (int nt = 0; nt < 8; nt += 2) {
    uint32_t b0, b1, b2, b3;
    const int r = 8 * nt + rr + 8 * (mi >> 1);
    ldsm_x4(vtb + swz(r, (cb >> 4) + (mi & 1)), b0, b1, b2, b3);
    mma_e4m3(&d[4 * nt], a[0], a[1], a[2], a[3], b0, b1);
    mma_e4m3(&d[4 * nt + 4], a[0], a[1], a[2], a[3], b2, b3);
  }
  if constexpr (N == 36) {  // r11 TS: the 9th n-tile (rows 64..71)
    uint32_t b0, b1, b2, b3;
    ldsm_x4(vtb + swz(64 + rr, (cb >> 4) + (mi & 1)), b0, b1, b2, b3);
    mma_e4m3(&d[32], a[0], a[1], a[2], a[3], b0, b1);
  }
}
WDEV void emu_pv8(float (&d)[32], const uint32_t* a, uint32_t vtb, int cb, int lane) { emu_pvn<32>(d, a, vtb, cb, lane); }""")

# ---- tree max helper (constant indices: the arrays stay in registers)
rep("""template <int N>
WDEV void fence_pa(""", """template <int W>
WDEV void tree_max_step(float* a) {
#pragma unroll
  for (int i = 0; i < W; i++) a[i] = fmaxf(a[i], a[i + W]);
}
template <int N>
WDEV void tree_max(float (&a)[N]) {  // a[0] = max of a[0..N), N a power of two
  if constexpr (N >= 32) tree_max_step<16>(a);
  if constexpr (N >= 16) tree_max_step<8>(a);
  if constexpr (N >= 8) tree_max_step<4>(a);
  if constexpr (N >= 4) tree_max_step<2>(a);
  if constexpr (N >= 2) tree_max_step<1>(a);
}
template <int N>
WDEV void fence_pa(""")

# ---- DS: descriptor from a 16-byte unit address (identical bits to desc_sw128 for 16-aligned saddr < 2^18)
rep("""WDEV void wg_fence() {""", """WDEV uint64_t desc_a16(uint32_t a16) {  // r11 DS: = desc_sw128(a16 << 4) for a16 < 2^14
  return (uint64_t)(a16 + (1u << 16)) | ((uint64_t)((1024 >> 4) | (1u << 30)) << 32);
}
WDEV void wg_fence() {""")

# ---- kernel flags + layout
rep("""  constexpr bool D_LO = VAR & 1, D_LVT = VAR & 2, NOFC = VAR & 4, PROF = VAR & 8, FUSE = VAR & 16, TU = VAR & 32;""",
    """  constexpr bool D_LO = VAR & 1, D_LVT = VAR & 2, NOFC = VAR & 4, PROF = VAR & 8, FUSE = VAR & 16, TU = VAR & 32;
  constexpr bool DR = VAR & 64, LZ = VAR & 128, TS = VAR & 256, DS = VAR & 512, LZW = VAR & 1024;  // r11 consumer variants
  constexpr bool TR = VAR & 2048, LD = VAR & 4096;  // r11 transposer / loader variants
  static_assert(!LZW || LZ, "LZW widens LZ");
  static_assert(!(DR && LZ), "DR is LZ with TAU = DELTA = 0");""")
rep("""  using LY = Lay<BN, ST, TU>;""", """  using LY = Lay<BN, ST, TU, TS>;""")

# ---- TS: constant ones / zero rows of every V^T head block, written once before the role split
rep("""    asm volatile("fence.mbarrier_init.release.cluster;\\n" ::: "memory");
  }""", """    asm volatile("fence.mbarrier_init.release.cluster;\\n" ::: "memory");
  }
  if constexpr (TS) {  // r11 TS: V^T rows 64..71 of every stage / head block (nothing else writes them): row 64 = E4M3
    // 1.0 (0x38) for every key, rows 65..71 = 0; uniform rows, so the 128B swizzle does not matter
    constexpr int NB = BN == 128 ? 2 : 1;
    for (int i = tid; i < ST * NB * 64; i += 384) {
      const int blk = i >> 6, r = (i >> 3) & 7, c = i & 7, s_ = blk / NB, h_ = blk - s_ * NB;
      const uint32_t a = sb + s_ * SB + 2 * TB + h_ * LY::VTH + 8192 + r * 128 + c * 16, v = r == 0 ? 0x38383838u : 0u;
      asm volatile("st.shared.v4.b32 [%0], {%1, %1, %1, %1};\\n" ::"r"(a), "r"(v) : "memory");
    }
    fence_async_smem();  // generic-proxy writes -> async proxy (wgmma B operand), before the __syncthreads below
  }""")

# ---- transposer: head block stride
rep("""            const uint32_t vth = vtt + (BN == 128 ? kh * 8192 : 0);""",
    """            const uint32_t vth = vtt + (BN == 128 ? kh * LY::VTH : 0);""")

# ---- TR (2048): transposer with the per-unit index math hoisted (bit-identical addresses: (A ^ c) + V = (A + V) ^ c
#      for V a multiple of 128 and c < 128, so each per-unit XOR becomes one LOP3 on a per-tile sum, immediates for ks)
rep("""      const uint32_t f8_sb = (uint32_t)(x2 | ((4 + x2) << 4) | (x3 << 8) | ((4 + x3) << 12));
      constexpr int NU = BN / 8;""", """      const uint32_t f8_sb = (uint32_t)(x2 | ((4 + x2) << 4) | (x3 << 8) | ((4 + x3) << 12));
      // r11 TR: this warp's units are (kh, ks) with hh = tw_: fold hh's 16 keys (2048 B) and its chunk bit (tw_ << 4)
      uint32_t la[TR ? 8 : 1], sa[TR ? 8 : 1];
      if constexpr (TR) {
#pragma unroll
        for (int j = 0; j < 8; j++) {
          la[j] = ld0[j] + 2048u * (uint32_t)tw_;
          sa[j] = st0[j] ^ ((uint32_t)tw_ << 4);
        }
      }
      constexpr int NU = BN / 8;""")
rep("""          const uint32_t vr = sb + s * SB + TB, vtt = vr + TB;
#pragma unroll 1
          for (int uu = 0; uu < NU / NTR; uu++) {""", """          const uint32_t vr = sb + s * SB + TB, vtt = vr + TB;
          if constexpr (TR) {
            static_assert(NTR == 2, "TR: units (kh, ks) with hh = transposer warp");
            uint32_t lv[8], sv[8];
#pragma unroll
            for (int j = 0; j < 8; j++) {
              lv[j] = vr + la[j];   // vr: a multiple of 1024
              sv[j] = vtt + sa[j];  // vtt: a multiple of 1024
            }
#pragma unroll
            for (int kh = 0; kh < 2; kh++)
#pragma unroll
              for (int ks = 0; ks < BN / 32; ks++) {
                uint32_t sw[4][2];
#pragma unroll
                for (int i = 0; i < 4; i++)
#pragma unroll
                  for (int w = 0; w < 2; w++) sw[i][w] = lds32((lv[2 * i + w] ^ ((uint32_t)kh << 6)) + 4096u * ks);
                const uint32_t cc = (uint32_t)(((BN == 128 ? 0 : 4 * kh) + 2 * ks) << 4);  // cu ^ tw_ (even), << 4
                const uint32_t ho = BN == 128 ? (uint32_t)(kh * LY::VTH) : 0u;
#pragma unroll
                for (int rh = 0; rh < 2; rh++) {
                  const uint32_t a01 = prmt(sw[0][rh], sw[1][rh], f8_sa), a23 = prmt(sw[2][rh], sw[3][rh], f8_sa);
                  const uint32_t b01 = prmt(sw[0][rh], sw[1][rh], f8_sb), b23 = prmt(sw[2][rh], sw[3][rh], f8_sb);
                  sts32((sv[4 * rh + 0] ^ cc) + ho, prmt(a01, a23, 0x5410));
                  sts32((sv[4 * rh + 1] ^ cc) + ho, prmt(a01, a23, 0x7632));
                  sts32((sv[4 * rh + 2] ^ cc) + ho, prmt(b01, b23, 0x5410));
                  sts32((sv[4 * rh + 3] ^ cc) + ho, prmt(b01, b23, 0x7632));
                }
              }
          } else
#pragma unroll 1
          for (int uu = 0; uu < NU / NTR; uu++) {""")

# ---- LD (4096): loader with 32-bit row offsets (host guard: both caches < 2^31 bytes): one offset per row for K and V
rep("""        const int rb = base + 4 * lw + q4;
#pragma unroll
        for (int jj = 0; jj < NE; jj++) {""", """        const int rb = base + 4 * lw + q4;
        if constexpr (LD) {  // r11 LD: 32-bit byte offsets (the host routes LD only when both caches are < 2^31 bytes)
          const uint8_t* kc16 = p.kc + 16 * c;
          const uint8_t* vc16 = p.vc + 16 * c;
#pragma unroll
          for (int jj = 0; jj < NE; jj++)
#pragma unroll
            for (int u = 0; u < 8; u++) {
              const int i = 8 * jj + u;
              if (i < NR) {
                const int pv = __shfl_sync(0xffffffffu, va[jj], 4 * u + q4);
                const bool ok = pv >= 0;
                const uint32_t off = ok ? (((uint32_t)pv << (lg + 7)) + ((uint32_t)((rb + 4 * NLD * i) & pmask) << 7)) : 0u;
                const uint32_t dst = d0 + 512 * NLD * i + (NLD == 1 ? ((i & 1) ? x1 : x0) : xl);
                cp16(dst, kc16 + off, ok);
                cp16(dst + TB, vc16 + off, ok);
              }
            }
        } else
#pragma unroll
        for (int jj = 0; jj < NE; jj++) {""")

# ---- consumers: kv head (DS: broadcast so ptxas sees it warp-uniform)
rep("""  const int kh = wg - 1, w4 = warp & 3, g = lane >> 2, t = lane & 3;""",
    """  const int kh = DS ? __shfl_sync(0xffffffffu, wg - 1, 0) : wg - 1, w4 = warp & 3, g = lane >> 2, t = lane & 3;""")
rep("""  float m0 = WNEG_INF, m1 = WNEG_INF, l0 = 0.f, l1 = 0.f;
  float o[32];
#pragma unroll
  for (int i = 0; i < 32; i++) o[i] = 0.f;""", """  float m0 = WNEG_INF, m1 = WNEG_INF, l0 = 0.f, l1 = 0.f;
  constexpr int NO = TS ? 36 : 32;  // r11 TS: + O[:, 64..71] (column 64 = the row sum)
  // r11 DR / LZ: nb = POFF - (m finite ? m : 0) and the fast-path bound mt = m + TAU, kept across tiles
  // LZ: P <= 2^(8 + 0.75) = 430 (E4M3 max 448); LZW: offset 7, P <= 2^(7 + 1.75) = 430; a slow tile re-anchors 1.0 above
  // its exact max (so its top key is an exact power of two, 2^(POF - 1))
  constexpr float TAU = LZ ? (LZW ? 1.75f : 0.75f) : 0.f, DELTA = LZ ? 1.f : 0.f;  // integer DELTA: a slow tile's top key is exact (2^(POF - 1))
  constexpr float POF = LZW ? 7.f : POFF;  // P = 2^(x - m + POF)
  float nb0 = POF, nb1 = POF, mt0 = WNEG_INF, mt1 = WNEG_INF;
  float o[NO];
#pragma unroll
  for (int i = 0; i < NO; i++) o[i] = 0.f;""")

# ---- stage arithmetic (DS: unsigned) in wait_full / release / qk / pv
rep("""  auto wait_full = [&](int k) {
    k += kf0;
    const int st_ = k % ST;
    if (NTR > 0)
      mb_wait(fullb(st_), (k / ST) & 1);
    else
      mb_wait(landed(st_), (k / ST) & 1);
    if (!NOFC) fence_async_smem();
  };
  auto release = [&](int k) { mb_arrive(emptyb((kf0 + k) % ST)); };  // per thread, after its reads of stage k""",
    """  auto stg = [&](int k) -> int { return DS ? (int)((unsigned)(kf0 + k) % (unsigned)ST) : (kf0 + k) % ST; };
  auto wait_full = [&](int k) {
    k += kf0;
    if constexpr (DS) {
      const unsigned uk = (unsigned)k;
      const int st_ = (int)(uk % (unsigned)ST);
      if (NTR > 0)
        mb_wait(fullb(st_), (uk / (unsigned)ST) & 1u);
      else
        mb_wait(landed(st_), (uk / (unsigned)ST) & 1u);
    } else {
    const int st_ = k % ST;
    if (NTR > 0)
      mb_wait(fullb(st_), (k / ST) & 1);
    else
      mb_wait(landed(st_), (k / ST) & 1);
    }
    if (!NOFC) fence_async_smem();
  };
  auto release = [&](int k) { mb_arrive(emptyb(stg(k))); };  // per thread, after its reads of stage k""")
rep("""    const uint32_t kb = sb + ((kf0 + k) % ST) * SB;
#ifndef WV_EMU
#pragma unroll
    for (int i = 0; i < NS; i++) s[i] = 0.f;
    fence_regs(s);
    wg_fence();
    if constexpr (BN == 128) {""", """    const uint32_t kb = sb + stg(k) * SB;
#ifndef WV_EMU
#pragma unroll
    for (int i = 0; i < NS; i++) s[i] = 0.f;
    fence_regs(s);
    wg_fence();
    if constexpr (DS) {  // descriptors from 16-byte unit addresses: + 4 kh (64 B), + 2 (32 B)
      const uint32_t q16 = (qbs >> 4) + 4 * kh, k16 = (kb >> 4) + 4 * kh;
      if constexpr (BN == 128) {
        wg_qk128(s, desc_a16(q16), desc_a16(k16), 0);
        wg_qk128(s, desc_a16(q16 + 2), desc_a16(k16 + 2), 1);
      } else {
        wg_qk64(s, desc_a16(q16), desc_a16(k16), 0);
        wg_qk64(s, desc_a16(q16 + 2), desc_a16(k16 + 2), 1);
      }
    } else if constexpr (BN == 128) {""")
rep("""    const uint32_t vth = sb + ((kf0 + k) % ST) * SB + 2 * TB + (BN == 128 ? kh * 8192 : 0);
    const int cb0 = BN == 128 ? 0 : 64 * kh;
#ifndef WV_EMU
    fence_regs(o);
    wg_fence();
#pragma unroll
    for (int ks = 0; ks < NKS; ks++) wg_pv8(o, pa[ks], desc_sw128(vth + cb0 + 32 * ks));
    wg_commit();
#else
#pragma unroll
    for (int ks = 0; ks < NKS; ks++) emu_pv8(o, pa[ks], vth, cb0 + 32 * ks, lane);
#endif""", """    const uint32_t vth = sb + stg(k) * SB + 2 * TB + (BN == 128 ? kh * LY::VTH : 0);
    const int cb0 = BN == 128 ? 0 : 64 * kh;
#ifndef WV_EMU
    fence_regs(o);
    wg_fence();
    if constexpr (TS) {
#pragma unroll
      for (int ks = 0; ks < NKS; ks++)
        wg_pv9(o, pa[ks], DS ? desc_a16(((vth + cb0) >> 4) + 2 * ks) : desc_sw128(vth + cb0 + 32 * ks));
    } else if constexpr (DS) {
#pragma unroll
      for (int ks = 0; ks < NKS; ks++) wg_pv8(o, pa[ks], desc_a16(((vth + cb0) >> 4) + 2 * ks));
    } else {
#pragma unroll
      for (int ks = 0; ks < NKS; ks++) wg_pv8(o, pa[ks], desc_sw128(vth + cb0 + 32 * ks));
    }
    wg_commit();
#else
#pragma unroll
    for (int ks = 0; ks < NKS; ks++) emu_pvn<NO>(o, pa[ks], vth, cb0 + 32 * ks, lane);
#endif""")

# ---- DR / LZ softmax: replaces the max / alpha part; the exp loop and the row sum (unless TS) are the board's
rep("""  auto softmax = [&](int k, float& al0, float& al1) {
    const int i0 = lo + (t_lo + k) * BN;""", """  auto softmax = [&](int k, float& al0, float& al1) -> bool {
    const int i0 = lo + (t_lo + k) * BN;""")
rep("""    float mx0 = WNEG_INF, mx1 = WNEG_INF;
#pragma unroll
    for (int nt = 0; nt < BN / 8; nt++) {
      mx0 = fmaxf(mx0, fmaxf(s[4 * nt], s[4 * nt + 1]));
      mx1 = fmaxf(mx1, fmaxf(s[4 * nt + 2], s[4 * nt + 3]));
    }
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
    const float mn0 = fmaxf(m0, mx0 * sc), mn1 = fmaxf(m1, mx1 * sc);
    const float mu0 = mn0 == WNEG_INF ? 0.f : mn0, mu1 = mn1 == WNEG_INF ? 0.f : mn1;
    al0 = ex2(m0 - mu0);
    al1 = ex2(m1 - mu1);
    m0 = mn0;
    m1 = mn1;
    const float nb0 = POFF - mu0, nb1 = POFF - mu1;
    float ls0 = 0.f, ls1 = 0.f;""", """    bool up = true;
    if constexpr (DR || LZ) {
      // r11: per-thread tile max by a tree (no -inf seed), scaled; a shuffle-free fast path while every row's max
      // stays <= mt = m + TAU (warp vote); else the exact quad max (+ DELTA headroom) and the usual alpha
      float a0[BN / 8], a1[BN / 8];
#pragma unroll
      for (int nt = 0; nt < BN / 8; nt++) {
        a0[nt] = fmaxf(s[4 * nt], s[4 * nt + 1]);
        a1[nt] = fmaxf(s[4 * nt + 2], s[4 * nt + 3]);
      }
      tree_max<BN / 8>(a0);  // depth log2(BN / 8), constant indices
      tree_max<BN / 8>(a1);
      float x0 = a0[0] * sc, x1 = a1[0] * sc;
      up = __any_sync(0xffffffffu, x0 > mt0 || x1 > mt1);
      if (up) {
        x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, 1));
        x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, 2));
        x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, 1));
        x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, 2));
        const float mn0 = fmaxf(m0, x0 + DELTA), mn1 = fmaxf(m1, x1 + DELTA);
        const float mu0 = mn0 == WNEG_INF ? 0.f : mn0, mu1 = mn1 == WNEG_INF ? 0.f : mn1;
        al0 = ex2(m0 - mu0);
        al1 = ex2(m1 - mu1);
        m0 = mn0;
        m1 = mn1;
        nb0 = POF - mu0;
        nb1 = POF - mu1;
        mt0 = m0 + TAU;
        mt1 = m1 + TAU;
      } else {
        al0 = 1.f;
        al1 = 1.f;
      }
    } else {
    float mx0 = WNEG_INF, mx1 = WNEG_INF;
#pragma unroll
    for (int nt = 0; nt < BN / 8; nt++) {
      mx0 = fmaxf(mx0, fmaxf(s[4 * nt], s[4 * nt + 1]));
      mx1 = fmaxf(mx1, fmaxf(s[4 * nt + 2], s[4 * nt + 3]));
    }
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
    const float mn0 = fmaxf(m0, mx0 * sc), mn1 = fmaxf(m1, mx1 * sc);
    const float mu0 = mn0 == WNEG_INF ? 0.f : mn0, mu1 = mn1 == WNEG_INF ? 0.f : mn1;
    al0 = ex2(m0 - mu0);
    al1 = ex2(m1 - mu1);
    m0 = mn0;
    m1 = mn1;
    nb0 = POFF - mu0;
    nb1 = POFF - mu1;
    }
    float ls0 = 0.f, ls1 = 0.f;""")
rep("""      ls0 += s[4 * nt] + s[4 * nt + 1];
      ls1 += s[4 * nt + 2] + s[4 * nt + 3];
    }
    l0 = l0 * al0 + ls0;
    l1 = l1 * al1 + ls1;
  };""", """      if constexpr (!TS) {
        ls0 += s[4 * nt] + s[4 * nt + 1];
        ls1 += s[4 * nt + 2] + s[4 * nt + 3];
      }
    }
    if constexpr (!TS) {
      l0 = l0 * al0 + ls0;
      l1 = l1 * al1 + ls1;
    }
    return up;
  };""")
rep("""      o[4 * nt + 3] *= al1;
    }
  };""", """      o[4 * nt + 3] *= al1;
    }
    if constexpr (TS) {
      o[32] *= al0;
      o[34] *= al1;
    }
  };""")

# ---- per segment re-init
rep("""  l0 = 0.f;
  l1 = 0.f;
#pragma unroll
  for (int i = 0; i < 32; i++) o[i] = 0.f;""", """  l0 = 0.f;
  l1 = 0.f;
  nb0 = POF;
  nb1 = POF;
  mt0 = WNEG_INF;
  mt1 = WNEG_INF;
#pragma unroll
  for (int i = 0; i < NO; i++) o[i] = 0.f;""")

# ---- SYNC loop: rescale only when the warp's vote said so (DR / LZ); OVL: carry the flag to the rescale
rep("""      float al0, al1;
      softmax(k, al0, al1);
      rescale(al0, al1);
      pack();""", """      float al0, al1;
      const bool up = softmax(k, al0, al1);
      if (!(DR || LZ) || up) rescale(al0, al1);
      pack();""")
rep("""      float al0, al1;
      softmax(0, al0, al1);
      pack();""", """      float al0, al1;
      bool up = softmax(0, al0, al1);
      pack();""")
rep("""        softmax(k, al0, al1);
        WV9_PT(2)""", """        up = softmax(k, al0, al1);
        WV9_PT(2)""")
rep("""        rescale(al0, al1);
        pack();
        WV9_PT(2)""", """        if (!(DR || LZ) || up) rescale(al0, al1);
        pack();
        WV9_PT(2)""")

# ---- epilogue: TS row sums from O[:, 64] (lane t = 0 of each quad)
rep("""  l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
  l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 2);""", """  if constexpr (TS) {
    l0 = __shfl_sync(0xffffffffu, o[32], lane & ~3);
    l1 = __shfl_sync(0xffffffffu, o[34], lane & ~3);
  } else {
  l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
  l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
  }""")

rep("""    if (t == 0) p.wsl[r] = l0 > 0.f ? m0 + __log2f(l0) - POFF : WNEG_INF;""",
    """    if (t == 0) p.wsl[r] = l0 > 0.f ? m0 + __log2f(l0) - POF : WNEG_INF;""")
rep("""    if (t == 0) p.wsl[r] = l1 > 0.f ? m1 + __log2f(l1) - POFF : WNEG_INF;""",
    """    if (t == 0) p.wsl[r] = l1 > 0.f ? m1 + __log2f(l1) - POF : WNEG_INF;""")

# ---- host: smem bytes with TS
rep("""  constexpr int SM = wv9::Lay<BN, ST, ((VAR & 32) != 0)>::BYTES;""",
    """  constexpr int SM = wv9::Lay<BN, ST, ((VAR & 32) != 0), ((VAR & 256) != 0)>::BYTES;""")


# ---- host: 64-bit config ids (VAR bits up to 2^43)
rep("""template <int BN, int ST, int NLD, int MODE, int VAR>
static void wv9_go(""", """template <int BN, int ST, int NLD, int MODE, int VAR>
static void wv9_go(""")
rep("""  switch ((int)cfgid) {
#define WV9_CASE(bn, st, nld, mode, var)                     \\
  case (bn) | ((st) << 8) | ((nld) << 12) | ((mode) << 16) | ((var) << 20): \\""", """  switch (cfgid) {
#define WV9_CASE(bn, st, nld, mode, var)                     \\
  case (int64_t)(bn) | ((int64_t)(st) << 8) | ((int64_t)(nld) << 12) | ((int64_t)(mode) << 16) | ((int64_t)(var) << 20): \\""")
rep("""#define WV9_LIST(bn, st, nld, mode, var) v.push_back((bn) | ((st) << 8) | ((nld) << 12) | ((mode) << 16) | ((var) << 20));""",
    """#define WV9_LIST(bn, st, nld, mode, var) v.push_back((int64_t)(bn) | ((int64_t)(st) << 8) | ((int64_t)(nld) << 12) | ((int64_t)(mode) << 16) | ((int64_t)(var) << 20));""")


# ---- TM (8192): tree max per row (depth 5 instead of a 16-long chain; max is exact: bit-identical)
rep("""    } else {
    float mx0 = WNEG_INF, mx1 = WNEG_INF;
#pragma unroll
    for (int nt = 0; nt < BN / 8; nt++) {
      mx0 = fmaxf(mx0, fmaxf(s[4 * nt], s[4 * nt + 1]));
      mx1 = fmaxf(mx1, fmaxf(s[4 * nt + 2], s[4 * nt + 3]));
    }""", """    } else {
    float mx0 = WNEG_INF, mx1 = WNEG_INF;
    if constexpr (TM) {
      float a0[BN / 8], a1[BN / 8];
#pragma unroll
      for (int nt = 0; nt < BN / 8; nt++) {
        a0[nt] = fmaxf(s[4 * nt], s[4 * nt + 1]);
        a1[nt] = fmaxf(s[4 * nt + 2], s[4 * nt + 3]);
      }
      tree_max<BN / 8>(a0);
      tree_max<BN / 8>(a1);
      mx0 = a0[0];
      mx1 = a1[0];
    } else {
#pragma unroll
    for (int nt = 0; nt < BN / 8; nt++) {
      mx0 = fmaxf(mx0, fmaxf(s[4 * nt], s[4 * nt + 1]));
      mx1 = fmaxf(mx1, fmaxf(s[4 * nt + 2], s[4 * nt + 3]));
    }
    }""")

rep("""  constexpr bool TR = VAR & 2048, LD = VAR & 4096;  // r11 transposer / loader variants""",
    """  constexpr bool TR = VAR & 2048, LD = VAR & 4096;  // r11 transposer / loader variants
  constexpr bool TM = VAR & 8192;  // r11 tree max""")

if cfgs is not None:  # replace the compiled config lists: "sm90:bn,st,nld,mode,var;...|emu:..."
    sm90, emu = cfgs.split("|")
    def lst(x):
        return " \\\n".join(f"  X({c})" for c in x.split(";"))
    rep("""#define WV9_CFGS(X) \\
  X(64, 6, 2, 1, 0) \\
  X(128, 4, 2, 0, 0) \\
  X(128, 4, 2, 1, 32)
""", "#define WV9_CFGS(X) \\\n" + lst(sm90) + "\n")
    rep("""#define WV9_CFGS(X) \\
  X(64, 3, 2, 1, 0) \\
  X(128, 1, 2, 0, 0) \\
  X(64, 3, 2, 1, 32)
""", "#define WV9_CFGS(X) \\\n" + lst(emu) + "\n")
open(out_p, "w").write(s)
print(f"wrote {out_p}: {s.count(chr(10))} lines")
