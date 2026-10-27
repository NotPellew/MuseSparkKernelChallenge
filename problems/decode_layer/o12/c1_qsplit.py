"""The C1 query-precision fix (o12), shared by decode_layer (o12/make_o10g.py) and attention_decode generators.

C1's decode QK (mma.sync m16n8k32 e4m3) used a block-diagonal A operand: rows 0-7 = the 8 q heads of kv head 0
over bytes 0-63 (zeros over 64-127), rows 8-15 = the 8 q heads of kv head 1 over bytes 64-127 (zeros over 0-63).
Half of every A fragment was zero. The fix puts the E4M3 residual of each query in those zero slots:
  row r      (r < 8): hi = e4m3(32 q) of q head r (bytes 0-63) and of q head 8 + r (bytes 64-127)
  row 8 + r         : lo = e4m3(32 q - hi) of the same heads
and accumulates kv head 0 (k-steps 0-1) and kv head 1 (k-steps 2-3) into two accumulators; each thread then adds
its rows g (hi) and g + 8 (lo): s = c[0] + c[2], c[1] + c[3]. Same 4 mma per 8 tokens, same K fragments; the
query carries ~8 significant bits instead of E4M3's 4 (|q| <= 8 after the RMSNorm, so |32 q| <= 256 < 448; the
1/32 is folded into the exp2 scale). PV, softmax, merges and the epilogue are unchanged; the verify kernel
(L > 1, never routed to C1 by the layer) is unchanged.
"""


def rep(s, old, new, n=1):
    c = s.count(old)
    assert c == n, (c, old[:200])
    return s.replace(old, new)


def patch_c1_cu(cu):
    """cu: the C1 CUDA source string (o10f / attention r10 C1, md5-identical text). Returns the fixed source."""
    cu = rep(cu, "//   QK : mma.sync m16n8k32 e4m3 (q rounded to E4M3 as FA3 does), K fragments via ldmatrix.\n",
             "//   QK : mma.sync m16n8k32 e4m3, K fragments via ldmatrix. Decode: q as a hi/lo E4M3 pair (o12:\n"
             "//        hi = e4m3(32 q), lo = e4m3(32 q - hi), ~8 significant bits) in the 16 A rows (rows r: hi of\n"
             "//        q heads r / 8+r, rows 8+r: their lo), two accumulators (kv head 0 / 1), s = row g + row g+8.\n"
             "//        Verify: q rounded to E4M3 as FA3 does.\n")
    cu = rep(cu, "constexpr int TILE_B = 32 * 128;  // one 32-token K (or V) tile\n",
             "constexpr int TILE_B = 32 * 128;  // one 32-token K (or V) tile\n"
             "constexpr float Q_SPLIT_SCALE = 32.f;  // decode q hi/lo split: |q| <= 8 after RMSNorm -> |32 q| <= 256\n")
    # dec_tile: hi rows (g) + lo rows (g + 8), one accumulator per kv head
    cu = rep(cu, """  float s[4][4];
#pragma unroll
  for (int nt = 0; nt < 4; nt++) {
    s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
    const int tok = nt * 8 + (lane & 7);
    const int mi = lane >> 3;
    uint32_t r0, r1, r2, r3, r4, r5, r6, r7;
    ldsm_x4(kb + swz(tok, mi), r0, r1, r2, r3);
    ldsm_x4(kb + swz(tok, 4 + mi), r4, r5, r6, r7);
    mma_fp8(s[nt], aq[0][0], aq[0][1], aq[0][2], aq[0][3], r0, r1);
    mma_fp8(s[nt], aq[1][0], aq[1][1], aq[1][2], aq[1][3], r2, r3);
    mma_fp8(s[nt], aq[2][0], aq[2][1], aq[2][2], aq[2][3], r4, r5);
    mma_fp8(s[nt], aq[3][0], aq[3][1], aq[3][2], aq[3][3], r6, r7);
  }
""", """  float s[4][4];
#pragma unroll
  for (int nt = 0; nt < 4; nt++) {
    // c0: kv head 0 (k-steps 0-1), c1: kv head 1 (k-steps 2-3); rows g = hi, rows g + 8 = lo of the same q head
    float c0[4] = {0.f, 0.f, 0.f, 0.f}, c1[4] = {0.f, 0.f, 0.f, 0.f};
    const int tok = nt * 8 + (lane & 7);
    const int mi = lane >> 3;
    uint32_t r0, r1, r2, r3, r4, r5, r6, r7;
    ldsm_x4(kb + swz(tok, mi), r0, r1, r2, r3);
    ldsm_x4(kb + swz(tok, 4 + mi), r4, r5, r6, r7);
    mma_fp8(c0, aq[0][0], aq[0][1], aq[0][2], aq[0][3], r0, r1);
    mma_fp8(c0, aq[1][0], aq[1][1], aq[1][2], aq[1][3], r2, r3);
    mma_fp8(c1, aq[2][0], aq[2][1], aq[2][2], aq[2][3], r4, r5);
    mma_fp8(c1, aq[3][0], aq[3][1], aq[3][2], aq[3][3], r6, r7);
    s[nt][0] = c0[0] + c0[2];  // q head g, tokens 2t / 2t + 1
    s[nt][1] = c0[1] + c0[3];
    s[nt][2] = c1[0] + c1[2];  // q head 8 + g
    s[nt][3] = c1[1] + c1[3];
  }
""")
    # dec_kernel: the hi/lo query rows
    cu = rep(cu, """  // queries -> block-diagonal E4M3 [16][128]
  if (tid < 128) {
    float x[8];
    bf16x8(qraw, x);
    norm_rope8(x, tid & 7, (float)seq, p, p.rope != 0);
    const int h = tid >> 3;
    const int col = (h >> 3) * 64 + 8 * (tid & 7);
    *reinterpret_cast<uint2*>(qs + h * 128 + col) =
        make_uint2(f4_to_e4m3x4(x[0], x[1], x[2], x[3]), f4_to_e4m3x4(x[4], x[5], x[6], x[7]));
    *reinterpret_cast<uint2*>(qs + h * 128 + (col ^ 64)) = make_uint2(0u, 0u);
  }
""", """  // queries -> hi/lo E4M3 rows [16][128]: row (h & 7) = hi, row (h & 7) + 8 = lo of q head h, at its kv head's
  // 64 bytes (h >> 3); every byte of qs is written once
  if (tid < 128) {
    float x[8];
    bf16x8(qraw, x);
    norm_rope8(x, tid & 7, (float)seq, p, p.rope != 0);
    const int h = tid >> 3;
    const int col = (h >> 3) * 64 + 8 * (tid & 7);
    float lo[8];
#pragma unroll
    for (int i = 0; i < 8; i++) {
      x[i] *= Q_SPLIT_SCALE;
      const __nv_fp8_e4m3 hi8(x[i]);  // RN, satfinite: the byte f4_to_e4m3x4 stores
      lo[i] = x[i] - static_cast<float>(hi8);  // exact (Sterbenz)
    }
    *reinterpret_cast<uint2*>(qs + (h & 7) * 128 + col) =
        make_uint2(f4_to_e4m3x4(x[0], x[1], x[2], x[3]), f4_to_e4m3x4(x[4], x[5], x[6], x[7]));
    *reinterpret_cast<uint2*>(qs + ((h & 7) + 8) * 128 + col) =
        make_uint2(f4_to_e4m3x4(lo[0], lo[1], lo[2], lo[3]), f4_to_e4m3x4(lo[4], lo[5], lo[6], lo[7]));
  }
""")
    cu = rep(cu, """  const float sc = p.sm_log2 * ksc;

  DecState S;""", """  const float sc = p.sm_log2 * ksc * (1.f / Q_SPLIT_SCALE);

  DecState S;""")
    return cu


def patch_c1_fold(cu):
    """Variant F (on the fixed decode C1): the online-softmax max on the raw scores and the exp2 scale folded into
    one FMA, p = ex2(fmaf(s, sc, -m)) (as the attention track's later C1 does): -16 FMUL per 32-token tile, offsetting
    the q split's +16 FADD. max(s * sc) = max(s) * sc exactly (sc > 0, rounding is monotone)."""
    cu = rep(cu, """      const bool ok = nt * 8 + 2 * t + e < nval;
      s[nt][e] = ok ? s[nt][e] * sc : NEG_INF;
      s[nt][2 + e] = ok ? s[nt][2 + e] * sc : NEG_INF;
      mx0 = fmaxf(mx0, s[nt][e]);
      mx1 = fmaxf(mx1, s[nt][2 + e]);
    }
  }
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
  const float mn0 = fmaxf(S.m0, mx0), mn1 = fmaxf(S.m1, mx1);
  const float mu0 = mn0 == NEG_INF ? 0.f : mn0, mu1 = mn1 == NEG_INF ? 0.f : mn1;
  const float al0 = ex2(S.m0 - mu0), al1 = ex2(S.m1 - mu1);
  S.m0 = mn0;
  S.m1 = mn1;
  S.l0 *= al0;
  S.l1 *= al1;
#pragma unroll
  for (int j = 0; j < 8; j++) {
    S.acc0[j][0] *= al0;
    S.acc0[j][1] *= al0;
    S.acc1[j][0] *= al1;
    S.acc1[j][1] *= al1;
  }
  uint32_t pa[2][4];
#pragma unroll
  for (int nt = 0; nt < 4; nt++) {
    const float p0 = ex2(s[nt][0] - mu0), p1 = ex2(s[nt][1] - mu0);
    const float p2 = ex2(s[nt][2] - mu1), p3 = ex2(s[nt][3] - mu1);
""", """      const bool ok = nt * 8 + 2 * t + e < nval;
      s[nt][e] = ok ? s[nt][e] : NEG_INF;  // raw scores; the scale is folded into the exp2 FMA below
      s[nt][2 + e] = ok ? s[nt][2 + e] : NEG_INF;
      mx0 = fmaxf(mx0, s[nt][e]);
      mx1 = fmaxf(mx1, s[nt][2 + e]);
    }
  }
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
  const float mn0 = fmaxf(S.m0, mx0 * sc), mn1 = fmaxf(S.m1, mx1 * sc);  // sc > 0: max(s) * sc = max(s * sc)
  const float mu0 = mn0 == NEG_INF ? 0.f : mn0, mu1 = mn1 == NEG_INF ? 0.f : mn1;
  const float al0 = ex2(S.m0 - mu0), al1 = ex2(S.m1 - mu1);
  S.m0 = mn0;
  S.m1 = mn1;
  S.l0 *= al0;
  S.l1 *= al1;
#pragma unroll
  for (int j = 0; j < 8; j++) {
    S.acc0[j][0] *= al0;
    S.acc0[j][1] *= al0;
    S.acc1[j][0] *= al1;
    S.acc1[j][1] *= al1;
  }
  uint32_t pa[2][4];
#pragma unroll
  for (int nt = 0; nt < 4; nt++) {
    const float p0 = ex2(fmaf(s[nt][0], sc, -mu0)), p1 = ex2(fmaf(s[nt][1], sc, -mu0));
    const float p2 = ex2(fmaf(s[nt][2], sc, -mu1)), p3 = ex2(fmaf(s[nt][3], sc, -mu1));
""")
    return cu


def patch_c1_early(cu):
    """Variant P (on the fixed decode C1): issue the cp.async K/V prologue before the query RMSNorm / hi-lo split and
    the new-token rows, so that work overlaps the first tiles' loads. The prologue writes only the warp tile buffers
    [0, NW * WARP_B); the q / new-token code writes qs / nk / nv (above them) and the new token's own cache row, which
    no split reads (splits read positions < seq)."""
    old_pro = """  const uint32_t wb = smem_u32(sm + warp * WARP_B);
#pragma unroll
  for (int k = 0; k < ST - 1; k++) {
    if (k < ntiles) dec_issue(wb + k * 2 * TILE_B, wb + k * 2 * TILE_B + TILE_B, p.kc, p.vc, rr[k],
                              w_hi - (w_lo + 32 * k), lane);
    cp_commit();
  }
  int r_ahead = rr[ST - 1];
"""
    cu = rep(cu, old_pro, "  int r_ahead = rr[ST - 1];\n")
    cu = rep(cu, """  const float ksc = __ldg(p.ksc), vsc = __ldg(p.vsc);
  // queries -> hi/lo E4M3 rows""", """  const float ksc = __ldg(p.ksc), vsc = __ldg(p.vsc);
  // cp.async prologue first (o12 variant P): the first ST - 1 tiles load while the queries are prepared
""" + old_pro.replace("  int r_ahead = rr[ST - 1];\n", "") + """  // queries -> hi/lo E4M3 rows""")
    return cu


def patch_c1_cu_attn(cu):
    """The same decode query fix for the attention track's later C1 (problems/attention_decode/cand_r10_frozen_e.py:
    templated dec_tile<P8, MASK>, scale applied after the max). Decode launches dec_kernel<4, ST, false> (f16 P); the
    QK block is the same block-diagonal e4m3 mma, so the hi/lo rows and the two accumulators apply unchanged."""
    cu = rep(cu, "//   QK : mma.sync m16n8k32 e4m3 (q rounded to E4M3 as FA3 does), K fragments via ldmatrix.\n",
             "//   QK : mma.sync m16n8k32 e4m3, K fragments via ldmatrix. Decode: q as a hi/lo E4M3 pair (o12:\n"
             "//        hi = e4m3(32 q), lo = e4m3(32 q - hi), ~8 significant bits) in the 16 A rows (rows r: hi of\n"
             "//        q heads r / 8+r, rows 8+r: their lo), two accumulators (kv head 0 / 1), s = row g + row g+8.\n"
             "//        Verify: q rounded to E4M3 as FA3 does.\n")
    cu = rep(cu, "constexpr int TILE_B = 32 * 128;  // one 32-token K (or V) tile\n",
             "constexpr int TILE_B = 32 * 128;  // one 32-token K (or V) tile\n"
             "constexpr float Q_SPLIT_SCALE = 32.f;  // decode q hi/lo split: |q| <= 8 after RMSNorm -> |32 q| <= 256\n")
    cu = rep(cu, """    s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
    const int tok = P8 ? tokq(nt, lane & 7) : nt * 8 + (lane & 7);
    const int mi = lane >> 3;
    uint32_t r0, r1, r2, r3, r4, r5, r6, r7;
    ldsm_x4(kb + swzt<P8>(tok, mi), r0, r1, r2, r3);
    ldsm_x4(kb + swzt<P8>(tok, 4 + mi), r4, r5, r6, r7);
    mma_fp8(s[nt], aq[0][0], aq[0][1], aq[0][2], aq[0][3], r0, r1);
    mma_fp8(s[nt], aq[1][0], aq[1][1], aq[1][2], aq[1][3], r2, r3);
    mma_fp8(s[nt], aq[2][0], aq[2][1], aq[2][2], aq[2][3], r4, r5);
    mma_fp8(s[nt], aq[3][0], aq[3][1], aq[3][2], aq[3][3], r6, r7);
""", """    // c0: kv head 0 (k-steps 0-1), c1: kv head 1 (k-steps 2-3); rows g = hi, rows g + 8 = lo of the same q head
    float c0[4] = {0.f, 0.f, 0.f, 0.f}, c1[4] = {0.f, 0.f, 0.f, 0.f};
    const int tok = P8 ? tokq(nt, lane & 7) : nt * 8 + (lane & 7);
    const int mi = lane >> 3;
    uint32_t r0, r1, r2, r3, r4, r5, r6, r7;
    ldsm_x4(kb + swzt<P8>(tok, mi), r0, r1, r2, r3);
    ldsm_x4(kb + swzt<P8>(tok, 4 + mi), r4, r5, r6, r7);
    mma_fp8(c0, aq[0][0], aq[0][1], aq[0][2], aq[0][3], r0, r1);
    mma_fp8(c0, aq[1][0], aq[1][1], aq[1][2], aq[1][3], r2, r3);
    mma_fp8(c1, aq[2][0], aq[2][1], aq[2][2], aq[2][3], r4, r5);
    mma_fp8(c1, aq[3][0], aq[3][1], aq[3][2], aq[3][3], r6, r7);
    s[nt][0] = c0[0] + c0[2];  // q head g, tokens 2t / 2t + 1 (P8: the permuted tokens)
    s[nt][1] = c0[1] + c0[3];
    s[nt][2] = c1[0] + c1[2];  // q head 8 + g
    s[nt][3] = c1[1] + c1[3];
""")
    cu = rep(cu, """  // queries -> block-diagonal E4M3 [16][128]
  if (tid < 128) {
    float x[8];
    bf16x8(qraw, x);
    norm_rope8(x, tid & 7, (float)seq, p, p.rope != 0);
    const int h = tid >> 3;
    const int col = (h >> 3) * 64 + 8 * (tid & 7);
    *reinterpret_cast<uint2*>(qs + h * 128 + col) =
        make_uint2(f4_to_e4m3x4(x[0], x[1], x[2], x[3]), f4_to_e4m3x4(x[4], x[5], x[6], x[7]));
    *reinterpret_cast<uint2*>(qs + h * 128 + (col ^ 64)) = make_uint2(0u, 0u);
  }
""", """  // queries -> hi/lo E4M3 rows [16][128]: row (h & 7) = hi, row (h & 7) + 8 = lo of q head h, at its kv head's
  // 64 bytes (h >> 3); every byte of qs is written once
  if (tid < 128) {
    float x[8];
    bf16x8(qraw, x);
    norm_rope8(x, tid & 7, (float)seq, p, p.rope != 0);
    const int h = tid >> 3;
    const int col = (h >> 3) * 64 + 8 * (tid & 7);
    float lo[8];
#pragma unroll
    for (int i = 0; i < 8; i++) {
      x[i] *= Q_SPLIT_SCALE;
      const __nv_fp8_e4m3 hi8(x[i]);  // RN, satfinite: the byte f4_to_e4m3x4 stores
      lo[i] = x[i] - static_cast<float>(hi8);  // exact (Sterbenz)
    }
    *reinterpret_cast<uint2*>(qs + (h & 7) * 128 + col) =
        make_uint2(f4_to_e4m3x4(x[0], x[1], x[2], x[3]), f4_to_e4m3x4(x[4], x[5], x[6], x[7]));
    *reinterpret_cast<uint2*>(qs + ((h & 7) + 8) * 128 + col) =
        make_uint2(f4_to_e4m3x4(lo[0], lo[1], lo[2], lo[3]), f4_to_e4m3x4(lo[4], lo[5], lo[6], lo[7]));
  }
""")
    cu = rep(cu, """  const float sc = p.sm_log2 * ksc;

  DecState S;""", """  const float sc = p.sm_log2 * ksc * (1.f / Q_SPLIT_SCALE);

  DecState S;""")
    return cu


def patch_c1_early_attn(cu):
    """Variant P for the attention track's C1 (after patch_c1_cu_attn): the cp.async prologue before the query prep."""
    old_pro = """  const uint32_t wb = smem_u32(sm + warp * WARP_B);
#pragma unroll
  for (int k = 0; k < ST - 1; k++) {
    if (k < ntiles) dec_issue<P8>(wb + k * 2 * TILE_B, wb + k * 2 * TILE_B + TILE_B, p.kc, p.vc, rr[k],
                              w_hi - (w_lo + 32 * k), lane);
    cp_commit();
  }
  int r_ahead = rr[ST - 1];
"""
    cu = rep(cu, old_pro, "  int r_ahead = rr[ST - 1];\n")
    cu = rep(cu, """  const float ksc = __ldg(p.ksc), vsc = __ldg(p.vsc);
  // queries -> hi/lo E4M3 rows""", """  const float ksc = __ldg(p.ksc), vsc = __ldg(p.vsc);
  // cp.async prologue first (o12 variant P): the first ST - 1 tiles load while the queries are prepared
""" + old_pro.replace("  int r_ahead = rr[ST - 1];\n", "") + """  // queries -> hi/lo E4M3 rows""")
    return cu
