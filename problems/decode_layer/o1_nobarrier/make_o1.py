"""Generate cand_o1.py = the decode base np2rr_v2b/cand_v2bw4.py (7e60888d, read only, md5-checked) with `_boundary1`
deleted at T <= 8 (kernel_map O1, GROKBOT 29p "O1 with no barrier"). No new barrier, no last-CTA, no grid-wide wait.

Math (exact in real arithmetic; reference: s1 = a1*s + b1*a/rho8(a), h = s1/rho5(s1) * (1 + w_preffn)):
  h = k1 * us + k2 * ua,  us = (1 + w) * a1 * s,  ua = (1 + w) * b1 * a,  k1 = 1/rho5(s1),  k2 = k1/rho8(a)
  rho8(a)^2 = Sa/8192 + 1e-8,  ||s1||^2 = Sss + 2 Ssa/rho8(a) + Saa/rho8(a)^2
  (Sa = sum a^2, Sss = sum (a1 s)^2, Ssa = sum (a1 s)(b1 a), Saa = sum (b1 a)^2: four sums per token)
  pooler and router are linear in h, so p = k1 * (us P^T) + k2 * (ua P^T), logits likewise (scalars before the sigmoid).

Edits (tagged "NotPellew o1"):
  E1 o projection (sk2, non-fused, M <= 8, BF16 out): besides a (BF16, as before; _boundary2 reads it), its epilogue writes
     the two activation rows bf16(us) -> x2[t], bf16(ua) -> x2[8 + t] (rows M..7 zero) and each CTA's four partial sums
     per token -> o1sl[t][cta] (float4; 256 CTAs; the 8 lanes of a token reduce by shuffles, fixed order).
  E2 fused pooler + router (sk2f, the 16-token instance with the routing warps): x = x2 (8 + M rows: s-part rows 0..7,
     a-part rows 8..8+M-1; M stays the token count). The routing warps (idle until the router verdict) sum the 256
     partials per token right after the PDL wait (fixed order, identical in every CTA), form k1 / k2 into shared memory
     and hand them to the consumers on named barrier 4. Token g's accumulators for rows g (s-part) and g + 8 (a-part) sit
     in the same thread (m16n8k16 C rows g / g + 8): the router combines them in registers before its k-warp reduction;
     the pooler epilogue combines row tt and row tt + 8 (each with its escape corrections and k-warp sums) before the
     bf16 rounding, the (1 + w_pe) scale and the sum of squares, so the MoE reads exactly what it reads today.
     The 1/rho(s1) scalar is applied explicitly on both paths (29p's R1b eps trick would save nothing here, the scalar
     folds into the two per-token coefficients; it would also change the MoE's eps and the range of its fp16 x).
  E3 _boundary2 recomputes s1 = a1*s + b1*a/rho8(a) from the stream and the o projection (both before its PDL wait).
  E4 _after_attention: at T <= 8 with RR on and the o projection on sk2, arm E1 / E2 (one-shot host state, as the RR
     extras) and skip _boundary1; sk2_o1_take() must report both launches, else it raises.
  E5 prepare: _np_o1_check after the RR check: O1 vs the v2bw4 path (RR on) at T 1/2/3/5/8, local_start 0/96, stream
     scales 2 / 0.02 / 30. Ids equal, or every differing token a near tie under the fp64 h of the same input (gap of the
     chosen expert below the 8th best <= 2e-3; ROUTE_TOL is 5e-2); out / s2 close on the other tokens. O1 off on a miss.
Extension name o1nb_ (bf16_proj); the MoE / attention builds are unchanged (v2bw4's names).
usage: python3 problems/decode_layer/o1_nobarrier/make_o1.py
"""
import hashlib
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
LAYER = HERE.parent
BASE = LAYER / "np2rr_v2b" / "cand_v2bw4.py"
BASE_MD5 = "7e60888d543edc5393147394516746db"
VAR = sys.argv[1] if len(sys.argv) > 1 else "o1"   # o1 | o1b (s1 written by the fused kernel's routing warps; 0574) | o1c
assert VAR in ("o1", "o1b", "o1c"), VAR   # o1c = o1b + the o epilogue's / s1's inputs loaded early (0578)
OUT = HERE / {"o1": "cand_o1.py", "o1b": "cand_o1b.py", "o1c": "cand_o1c.py"}[VAR]
s = BASE.read_text()
if hashlib.md5(s.encode()).hexdigest() != BASE_MD5:
    sys.exit("cand_v2bw4.py is not the base this generator was written for")


def sub(old, new, count=1):
    global s
    c = s.count(old)
    if c != count:
        sys.exit(f"{c}x (want {count}): {old[:140]!r}")
    s = s.replace(old, new)


# ------------------------------------------------------------------------------------------------ C++ host state (E4)
sub("""int64_t sk2_rr_take() {
  const int64_t n = g_rr_taken;""", """// NotPellew o1: _boundary1 deleted at M <= 8. sk2_set_o1 arms the NEXT non-fused launch (the o projection),
// sk2_set_o1f the NEXT fused one (one-shot, as the routing extras); sk2_o1_take() reports how many took them (2 = both)
static const float* g_o1_s = nullptr;
static const __nv_bfloat16* g_o1_g1 = nullptr;
static const __nv_bfloat16* g_o1_gw = nullptr;
static __nv_bfloat16* g_o1_x2 = nullptr;
static float* g_o1_sl = nullptr;
static float* g_o1f_sl = nullptr;
static int g_o1_taken = 0;
void sk2_set_o1(int64_t st, int64_t g1, int64_t gw, int64_t x2, int64_t sl) {
  g_o1_s = reinterpret_cast<const float*>(st); g_o1_g1 = reinterpret_cast<const __nv_bfloat16*>(g1);
  g_o1_gw = reinterpret_cast<const __nv_bfloat16*>(gw); g_o1_x2 = reinterpret_cast<__nv_bfloat16*>(x2);
  g_o1_sl = reinterpret_cast<float*>(sl);
}
void sk2_set_o1f(int64_t sl) { g_o1f_sl = reinterpret_cast<float*>(sl); }
int64_t sk2_o1_take() {
  const int64_t n = g_o1_taken;
  g_o1_taken = 0; g_o1_s = nullptr; g_o1_g1 = nullptr; g_o1_gw = nullptr; g_o1_x2 = nullptr; g_o1_sl = nullptr;
  g_o1f_sl = nullptr;
  return n;
}
int64_t sk2_rr_take() {
  const int64_t n = g_rr_taken;""")
sub("""void sk2_set_rr(int64_t gpre, int64_t xpart, int64_t bias, int64_t ls, int64_t ids, int64_t lids, int64_t wts);
int64_t sk2_rr_take();
\"\"\"""", """void sk2_set_rr(int64_t gpre, int64_t xpart, int64_t bias, int64_t ls, int64_t ids, int64_t lids, int64_t wts);
int64_t sk2_rr_take();
void sk2_set_o1(int64_t st, int64_t g1, int64_t gw, int64_t x2, int64_t sl);
void sk2_set_o1f(int64_t sl);
int64_t sk2_o1_take();
\"\"\"""")
sub('''functions=["skinny_tma_a", "gemm90", "wide", "sk2", "gq", "sk2f", "sk2_set_pdl", "sk2_set_rr", "sk2_rr_take"],''',
    '''functions=["skinny_tma_a", "gemm90", "wide", "sk2", "gq", "sk2f", "sk2_set_pdl", "sk2_set_rr", "sk2_rr_take",
                       "sk2_set_o1", "sk2_set_o1f", "sk2_o1_take"],''')
sub("""                'int64_t sk2_rr_take() { return 0; }')""", """                'int64_t sk2_rr_take() { return 0; }\\n'
                'void sk2_set_o1(int64_t, int64_t, int64_t, int64_t, int64_t) {}\\n'
                'void sk2_set_o1f(int64_t) {}\\n'
                'int64_t sk2_o1_take() { return 0; }')""")

# ------------------------------------------------------------------------------------------------ kernel signature
sub("""           const int* __restrict__ rr_ls, int* __restrict__ rr_ids, int* __restrict__ rr_lids, float* __restrict__ rr_wts) {
#if __CUDA_ARCH__ >= 900""", """           const int* __restrict__ rr_ls, int* __restrict__ rr_ids, int* __restrict__ rr_lids, float* __restrict__ rr_wts,
           const float* __restrict__ o1s, const __nv_bfloat16* __restrict__ o1g1, const __nv_bfloat16* __restrict__ o1gw,
           __nv_bfloat16* __restrict__ o1x2, float* __restrict__ o1sl) {
#if __CUDA_ARCH__ >= 900""")
# x rows (E2): the fused O1 launch reads 8 + M rows of x2; M stays the token count
sub("""  const int Mb = PK ? M : TOKR;""", """  // NotPellew o1: the fused launch's x = x2 (s-part rows 0..7, a-part rows 8..8+M-1); M stays the token count
  const bool o1f = FUSE && MT == 1 && TOKR == 16 && o1sl != nullptr;
  const int Mx = o1f ? 8 + M : M;   // x rows (TMA box, packing, escape lanes)
  const int Mb = PK ? Mx : TOKR;""")
sub("""ldsm_x4((PK && trow[mt] >= M) ? zrow""", """ldsm_x4((PK && trow[mt] >= Mx) ? zrow""", 2)   # router + pooler loops
sub("""          if (lane < M && kk >= kbeg) {""", """          if (lane < Mx && kk >= kbeg) {   // (o1: every x2 row, both parts)""")
sub("""  __shared__ int np_rtop;   // NotPellew np2rr v2b: this CTA finalized the last router tile (read by the routing warps)""",
    """  __shared__ int np_rtop;   // NotPellew np2rr v2b: this CTA finalized the last router tile (read by the routing warps)
  __shared__ float np_o1k[2][8];                        // NotPellew o1: k1, k2 per token (routing warps -> consumers)
  __shared__ float np_o1w[(FUSE && MT == 1) ? NP_RRW : 1][8][4];   // NotPellew o1: per-routing-warp partial sums""")

# ------------------------------------------------------------------------------------------------ E2: routing warps
sub("""    if (warp >= NW + 1 + NESC) {   // NotPellew np2rr v2b: NP_RRW routing warps, off the consumers' path
      asm volatile("bar.sync 2, %0;" :: "n"(NC + NP_RRW * 32) : "memory");   // the consumers' verdict (np_rtop)""",
    """    if (warp >= NW + 1 + NESC) {   // NotPellew np2rr v2b: NP_RRW routing warps, off the consumers' path
      if (o1f) {   // NotPellew o1: k1, k2 per token from the o projection's [token][256 CTAs] float4 partial sums
        const int rw = warp - (NW + 1 + NESC);
        float4 v[8];
#pragma unroll
        for (int t = 0; t < 8; ++t) {   // every load in flight first (2 per token and lane), then the sums
          v[t] = make_float4(0.f, 0.f, 0.f, 0.f);
          if (t < M) {
            const float4* p = reinterpret_cast<const float4*>(o1sl) + t * 256 + rw * 32 + lane;
            const float4 p0 = __ldcg(p), p1 = __ldcg(p + NP_RRW * 32);
            v[t].x = p0.x + p1.x; v[t].y = p0.y + p1.y; v[t].z = p0.z + p1.z; v[t].w = p0.w + p1.w;
          }
        }
#pragma unroll
        for (int t = 0; t < 8; ++t) {
#pragma unroll
          for (int o = 16; o; o >>= 1) {
            v[t].x += __shfl_xor_sync(0xffffffffu, v[t].x, o);
            v[t].y += __shfl_xor_sync(0xffffffffu, v[t].y, o);
            v[t].z += __shfl_xor_sync(0xffffffffu, v[t].z, o);
            v[t].w += __shfl_xor_sync(0xffffffffu, v[t].w, o);
          }
          if (lane == 0) { np_o1w[rw][t][0] = v[t].x; np_o1w[rw][t][1] = v[t].y; np_o1w[rw][t][2] = v[t].z; np_o1w[rw][t][3] = v[t].w; }
        }
        asm volatile("bar.sync 3, %0;" :: "n"(NP_RRW * 32) : "memory");   // the routing warps' partials are in
        if (rw == 0 && lane < 8) {
          float k1 = 0.f, k2 = 0.f;
          if (lane < M) {
            float sa = 0.f, sss = 0.f, ssa = 0.f, saa = 0.f;
#pragma unroll
            for (int w = 0; w < NP_RRW; ++w) {
              sa += np_o1w[w][lane][0]; sss += np_o1w[w][lane][1]; ssa += np_o1w[w][lane][2]; saa += np_o1w[w][lane][3];
            }
            const float inv = rsqrtf(sa / 8192.f + 1e-8f);                 // 1 / rho8(a)
            const float ss1 = sss + 2.f * inv * ssa + inv * inv * saa;    // ||s1||^2
            k1 = rsqrtf(ss1 / 8192.f + 1e-5f);                            // 1 / rho5(s1)
            k2 = k1 * inv;
          }
          np_o1k[0][lane] = k1;
          np_o1k[1][lane] = k2;
        }
        asm volatile("bar.arrive 4, %0;" :: "n"(NC + NP_RRW * 32) : "memory");   // to the consumers (no wait)
      }
      asm volatile("bar.sync 2, %0;" :: "n"(NC + NP_RRW * 32) : "memory");   // the consumers' verdict (np_rtop)""")

# ------------------------------------------------------------------------------------------------ E2: router combine
sub("""    __shared__ __align__(16) float np_redr[WSK * TOKS * 8];
    float* redr = np_redr;""", """    __shared__ __align__(16) float np_redr[WSK * TOKS * 8];
    float* redr = np_redr;
    if constexpr (MT == 1) {
      if (o1f) {   // NotPellew o1: token g's logit partial = k1 * (s-part row g) + k2 * (a-part row g + 8), hi + lo each
        asm volatile("bar.sync 4, %0;" :: "n"(NC + NP_RRW * 32) : "memory");   // k1, k2 from the routing warps
        const float k1 = np_o1k[0][g], k2 = np_o1k[1][g];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          accr[0][0][e] = k1 * (accr[0][0][e] + accr[1][0][e]) + k2 * (accr[0][0][e + 2] + accr[1][0][e + 2]);
          accr[1][0][e] = 0.f;
          accr[0][0][e + 2] = 0.f;
          accr[1][0][e + 2] = 0.f;
        }
      }
    }""")

# ------------------------------------------------------------------------------------------------ E2: pooler combine
sub("""#pragma unroll
          for (int w = 0; w < WSK; ++w) {
            const float4 pv = *reinterpret_cast<const float4*>(red + (w * TOKS + tt) * RP + row);
            v.x += pv.x; v.y += pv.y; v.z += pv.z; v.w += pv.w;
          }
          const float2 fl = __bfloat1622float2(__floats2bfloat162_rn(v.x, v.y));""",
    """#pragma unroll
          for (int w = 0; w < WSK; ++w) {
            const float4 pv = *reinterpret_cast<const float4*>(red + (w * TOKS + tt) * RP + row);
            v.x += pv.x; v.y += pv.y; v.z += pv.z; v.w += pv.w;
          }
          if (o1f) {   // NotPellew o1: p = k1 * (s-part row tt) + k2 * (a-part row tt + 8), each summed as above
            float4 u = make_float4(0.f, 0.f, 0.f, 0.f);
            if constexpr (COMP) {
#pragma unroll
              for (int c = 0; c < NESC; ++c) {
                u.x += corr[c * CSZ + (tt + 8) * CP + row];
                u.y += corr[c * CSZ + (tt + 8) * CP + row + 1];
                u.z += corr[c * CSZ + (tt + 8) * CP + row + 2];
                u.w += corr[c * CSZ + (tt + 8) * CP + row + 3];
              }
            }
#pragma unroll
            for (int w = 0; w < WSK; ++w) {
              const float4 pv = *reinterpret_cast<const float4*>(red + (w * TOKS + tt + 8) * RP + row);
              u.x += pv.x; u.y += pv.y; u.z += pv.z; u.w += pv.w;
            }
            const float k1 = np_o1k[0][tt], k2 = np_o1k[1][tt];
            v.x = k1 * v.x + k2 * u.x; v.y = k1 * v.y + k2 * u.y; v.z = k1 * v.z + k2 * u.z; v.w = k1 * v.w + k2 * u.w;
          }
          const float2 fl = __bfloat1622float2(__floats2bfloat162_rn(v.x, v.y));""")

# ------------------------------------------------------------------------------------------------ E1: o projection epilogue
sub("""  } else
  for (int idx = tid; idx < R4 * M; idx += NC) {""", """  } else if (!FUSE && sizeof(OutT) == 2 && CL == 1 && o1x2 != nullptr) {
    if constexpr (!FUSE && sizeof(OutT) == 2 && CL == 1 && R4 <= 32 && (32 % R4) == 0) {
      // NotPellew o1 (o projection, M <= 8): a as before (BF16); x2[t] = bf16((1 + w) a1 s), x2[8 + t] = bf16((1 + w) b1 a)
      // from the stored (rounded) a; rows M..7 of the s-part zero; four partial sums per token over this CTA's R columns
      // -> o1sl[t][cta] (segments of R4 lanes, warp-uniform trip count; the a-part's sums use the rounded a too)
      for (int base = tid - lane; base < R4 * 8; base += NC) {
        const int idx = base + lane;
        const bool ok = idx < R4 * 8;
        const int tt = ok ? idx / R4 : 0, row = ok ? (idx - tt * R4) * 4 : 0;
        const int col = cta * R + row;
        float4 sm = make_float4(0.f, 0.f, 0.f, 0.f);
        if (ok && tt < M) {
          float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
          if constexpr (COMP) {
#pragma unroll
            for (int c = 0; c < NESC; ++c) {
              v.x += corr[c * CSZ + tt * CP + row];
              v.y += corr[c * CSZ + tt * CP + row + 1];
              v.z += corr[c * CSZ + tt * CP + row + 2];
              v.w += corr[c * CSZ + tt * CP + row + 3];
            }
          }
#pragma unroll
          for (int w = 0; w < WSK; ++w) {
            const float4 p = *reinterpret_cast<const float4*>(red + (w * TOKS + tt) * RP + row);
            v.x += p.x; v.y += p.y; v.z += p.z; v.w += p.w;
          }
          __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y), hi = __floats2bfloat162_rn(v.z, v.w);
          uint2 pk;
          pk.x = *reinterpret_cast<uint32_t*>(&lo);
          pk.y = *reinterpret_cast<uint32_t*>(&hi);
          *reinterpret_cast<uint2*>(out + (size_t)tt * N + col) = pk;
          const float2 al = __bfloat1622float2(lo), ah = __bfloat1622float2(hi);
          const float av[4] = {al.x, al.y, ah.x, ah.y};
          const float4 sv4 = __ldg(reinterpret_cast<const float4*>(o1s + (size_t)tt * 8192 + col));
          const float sv[4] = {sv4.x, sv4.y, sv4.z, sv4.w};
          float us[4], ua[4];
#pragma unroll
          for (int c = 0; c < 4; ++c) {   // a1, b1 as _gate_ab (the checkpoint's BF16 gate / 0.3)
            const float gw_ = __bfloat162float(o1g1[col + c]) / 0.3f;
            const float b1 = 1.f / (1.f + expf(-gw_));
            const float a1 = sqrtf(fmaxf((1.f / (1.f + expf(gw_))) * (1.f + b1), 1e-3f));
            const float wn = 1.f + __bfloat162float(o1gw[col + c]);
            const float as_ = a1 * sv[c], ba = b1 * av[c];
            us[c] = as_ * wn;
            ua[c] = ba * wn;
            sm.x += av[c] * av[c]; sm.y += as_ * as_; sm.z += as_ * ba; sm.w += ba * ba;
          }
          __nv_bfloat162 u0 = __floats2bfloat162_rn(us[0], us[1]), u1 = __floats2bfloat162_rn(us[2], us[3]);
          __nv_bfloat162 w0 = __floats2bfloat162_rn(ua[0], ua[1]), w1 = __floats2bfloat162_rn(ua[2], ua[3]);
          uint2 pu, pa;
          pu.x = *reinterpret_cast<uint32_t*>(&u0); pu.y = *reinterpret_cast<uint32_t*>(&u1);
          pa.x = *reinterpret_cast<uint32_t*>(&w0); pa.y = *reinterpret_cast<uint32_t*>(&w1);
          *reinterpret_cast<uint2*>(o1x2 + (size_t)tt * 8192 + col) = pu;
          *reinterpret_cast<uint2*>(o1x2 + (size_t)(8 + tt) * 8192 + col) = pa;
        } else if (ok) {   // s-part rows M..7: zeros (the fused kernel's MMA rows of absent tokens)
          *reinterpret_cast<uint2*>(o1x2 + (size_t)tt * 8192 + col) = make_uint2(0u, 0u);
        }
#pragma unroll
        for (int o = 1; o < R4; o <<= 1) {
          sm.x += __shfl_xor_sync(0xffffffffu, sm.x, o);
          sm.y += __shfl_xor_sync(0xffffffffu, sm.y, o);
          sm.z += __shfl_xor_sync(0xffffffffu, sm.z, o);
          sm.w += __shfl_xor_sync(0xffffffffu, sm.w, o);
        }
        if (ok && tt < M && (lane & (R4 - 1)) == 0)
          *reinterpret_cast<float4*>(o1sl + ((size_t)tt * gridDim.x + cta) * 4) = sm;
      }
    }
  } else
  for (int idx = tid; idx < R4 * M; idx += NC) {""")

# ------------------------------------------------------------------------------------------------ launcher
sub("""  auto go = [&](auto pkc) {
    constexpr bool PK = decltype(pkc)::value;
    auto kern = sk2_kernel<MT, TOKR, NT, NWR, WSK, UPW, NSTAGE, COMP, HL, NACC, CL, OutT, PK, FUSE>;""",
    """  // NotPellew o1: a fused launch armed by sk2_set_o1f (with the routing extras) reads x2's 8 + M rows
  const bool o1f = FUSE && MT == 1 && TOKR == 16 && g_o1f_sl != nullptr && g_rr_ids != nullptr && M <= 8;
  const int Mx = o1f ? 8 + M : M;
  auto go = [&](auto pkc) {
    constexpr bool PK = decltype(pkc)::value;
    auto kern = sk2_kernel<MT, TOKR, NT, NWR, WSK, UPW, NSTAGE, COMP, HL, NACC, CL, OutT, PK, FUSE>;""")
sub("""    CUtensorMap xm = make_map_x3d(x.data_ptr(), (uint64_t)M, (uint64_t)K, PK ? (uint32_t)M : (uint32_t)TOKR, UPS);""",
    """    CUtensorMap xm = make_map_x3d(x.data_ptr(), (uint64_t)Mx, (uint64_t)K, PK ? (uint32_t)Mx : (uint32_t)TOKR, UPS);""")
sub("""        g_rr_ids = nullptr; g_rr_lids = nullptr; g_rr_wts = nullptr;
        ++g_rr_taken;
      }
    }""", """        g_rr_ids = nullptr; g_rr_lids = nullptr; g_rr_wts = nullptr;
        ++g_rr_taken;
      }
    }
    // NotPellew o1: the o projection's extras (next non-fused BF16-out launch, M <= 8, 256 CTAs) / the fused x2 mode
    const float* q0 = nullptr; const __nv_bfloat16* q1 = nullptr; const __nv_bfloat16* q2 = nullptr;
    __nv_bfloat16* q3 = nullptr; float* q4 = nullptr;
    if constexpr (FUSE) {
      if (o1f) { q4 = g_o1f_sl; g_o1f_sl = nullptr; ++g_o1_taken; }
    } else if constexpr (sizeof(OutT) == 2 && CL == 1) {
      if (g_o1_x2 != nullptr && M <= 8 && N / R == 256) {
        q0 = g_o1_s; q1 = g_o1_g1; q2 = g_o1_gw; q3 = g_o1_x2; q4 = g_o1_sl;
        g_o1_s = nullptr; g_o1_g1 = nullptr; g_o1_gw = nullptr; g_o1_x2 = nullptr; g_o1_sl = nullptr;
        ++g_o1_taken;
      }
    }""")
sub("""                                        wsr, outr, part, rcnt, pdl, r0, r1, r2, r3, r4, r5, r6));""",
    """                                        wsr, outr, part, rcnt, pdl, r0, r1, r2, r3, r4, r5, r6, q0, q1, q2, q3, q4));""")
sub("""                                                                               wsr, outr, part, rcnt, 0, r0, r1, r2, r3, r4, r5, r6);""",
    """                                                                               wsr, outr, part, rcnt, 0, r0, r1, r2, r3, r4, r5, r6,
                                                                               q0, q1, q2, q3, q4);""")
sub("""  if (TOKR == 8 || M < TOKR) go(std::true_type{}); else go(std::false_type{});""",
    """  if (TOKR == 8 || Mx < TOKR) go(std::true_type{}); else go(std::false_type{});""")

# ------------------------------------------------------------------------------------------------ fused launcher (Python)
sub('''def bfp_fused_pooler_router(x, state):''', '''def bfp_fused_pooler_router(x, state, m=None, tokr=None):''')
sub('''    m = x.shape[0]
    assert m <= 32 and state.get("sm90") and "pooler" in state["sk2"] and "router" in state["sk2"]''',
    '''    m = x.shape[0] if m is None else m   # NotPellew o1: x = x2 (8 + m rows), m tokens, the 16-token instance
    assert m <= 32 and state.get("sm90") and "pooler" in state["sk2"] and "router" in state["sk2"]''')
sub('''    ext.sk2f(stream, rstream, x, out, outr, tab, pmax, b4, state["fused_part"], state["fused_cnt"], m, bfp__sk2_tokr(m))''',
    '''    ext.sk2f(stream, rstream, x, out, outr, tab, pmax, b4, state["fused_part"], state["fused_cnt"], m,
             bfp__sk2_tokr(m) if tokr is None else tokr)''')

# ------------------------------------------------------------------------------------------------ E3: _boundary2
sub('''def _boundary2(P, S: tl.constexpr, T, NU: tl.constexpr, S1, A2, B2, GPOST, GNEXT, SOUT, HOUT,
               USE_PDL: tl.constexpr = False):''', '''def _boundary2(P, S: tl.constexpr, T, NU: tl.constexpr, S1, A2, B2, GPOST, GNEXT, SOUT, HOUT,
               USE_PDL: tl.constexpr = False, O1: tl.constexpr = False, AO=None, STREAM=None, A1=None):''')
sub('''    s1v = tl.load(S1 + t * 8192 + offs)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()   # trigger early: dependents may become resident now
        tl.extra.cuda.gdc_wait()   # P (the unpooler) is the producer's output''',
    '''    if O1:   # NotPellew o1: no _boundary1, s1 = a1 * s + b1 * a / rho8(a) here (a: the o projection, BF16; it and the
        # stream completed before this kernel began, as S1 did: every kernel in between triggers after its own wait)
        a1v, b1v = _gate_ab(A1, offs)
        av = tl.load(AO + t * 8192 + offs).to(tl.float32)
        s1v = a1v * tl.load(STREAM + t * 8192 + offs) + b1v * (av * tl.rsqrt(tl.sum(av * av, 0) / 8192.0 + 1e-8))
    else:
        s1v = tl.load(S1 + t * 8192 + offs)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()   # trigger early: dependents may become resident now
        tl.extra.cuda.gdc_wait()   # P (the unpooler) is the producer's output''')

# ------------------------------------------------------------------------------------------------ E4: glue
sub('''    s1 = torch.empty((T, HIDDEN), **f32)
    h = torch.empty((T, HIDDEN), device=dev, dtype=torch.bfloat16)
    if v2:''', '''    s1 = torch.empty((T, HIDDEN), **f32)
    h = torch.empty((T, HIDDEN), device=dev, dtype=torch.bfloat16)
    o1 = _np_o1_use(state, data, T, v2, gate)   # NotPellew o1: _boundary1 deleted (o projection + fused kernel do it)
    state["o1_last"] = o1
    if o1:
        x2 = torch.empty((8 + T, HIDDEN), device=dev, dtype=torch.bfloat16)   # [s-part rows 0..7 | a-part rows 8..]
        o1sl = torch.empty((T * 256 * 4,), **f32)                            # [token][o CTA] float4 partial sums
        bfp__get_ext().sk2_set_o1(data["stream"].data_ptr(), state["gate1"].data_ptr(), state["g_preffn"].data_ptr(),
                                  x2.data_ptr(), o1sl.data_ptr())
        Po, So = dense(o_in, state["o"], T, state, "o")
    elif v2:''')
sub('''        if rr:
            bfp__get_ext().sk2_set_rr(state["g_preexp"].data_ptr(), rr_xpart.data_ptr(), state["bias"].data_ptr(),
                                      data["local_start"].data_ptr(), rr_ids.data_ptr(), rr_lids.data_ptr(),
                                      rr_wts.data_ptr())
        P, S = bfp_fused_pooler_router(h, state["bfp"]), -1
        if rr and bfp__get_ext().sk2_rr_take() != 1:
            rr = False''', '''        if rr:
            bfp__get_ext().sk2_set_rr(state["g_preexp"].data_ptr(), rr_xpart.data_ptr(), state["bias"].data_ptr(),
                                      data["local_start"].data_ptr(), rr_ids.data_ptr(), rr_lids.data_ptr(),
                                      rr_wts.data_ptr())
            if o1:
                bfp__get_ext().sk2_set_o1f(o1sl.data_ptr())
        if o1:   # NotPellew o1: x2 instead of h, T tokens through the 16-token instance (routing warps)
            P, S = bfp_fused_pooler_router(x2, state["bfp"], m=T, tokr=16), -1
        else:
            P, S = bfp_fused_pooler_router(h, state["bfp"]), -1
        if rr and bfp__get_ext().sk2_rr_take() != 1:
            rr = False
        if o1 and (bfp__get_ext().sk2_o1_take() != 2 or not rr):
            raise RuntimeError("o1: the o projection / fused launch did not take the o1 extras")''')
sub('''        _boundary2[(T,)](P, S, T, nu, s1, state["gate2"], state["gate2"], state["g_postffn"], state["g_next"],
                         s2, out, num_warps=16, USE_PDL=_pdl(T), launch_pdl=_pdl(T))''',
    '''        if o1:   # NotPellew o1: s1 from the stream and the o projection
            _boundary2[(T,)](P, S, T, nu, s1, state["gate2"], state["gate2"], state["g_postffn"], state["g_next"],
                             s2, out, num_warps=16, USE_PDL=_pdl(T), launch_pdl=_pdl(T), O1=True, AO=Po,
                             STREAM=data["stream"], A1=state["gate1"])
        else:
            _boundary2[(T,)](P, S, T, nu, s1, state["gate2"], state["gate2"], state["g_postffn"], state["g_next"],
                             s2, out, num_warps=16, USE_PDL=_pdl(T), launch_pdl=_pdl(T))''')

# ------------------------------------------------------------------------------------------------ E4 / E5: use + check
sub('''NP_RR = True   # NotPellew np2rr: routing in the fused pooler + router kernel at T <= 16 (prepare's check may turn it off)
''', '''NP_RR = True   # NotPellew np2rr: routing in the fused pooler + router kernel at T <= 16 (prepare's check may turn it off)
NP_O1 = True   # NotPellew o1: _boundary1 deleted at T <= 8 (o projection epilogue + fused kernel; prepare's check may turn it off)


def _np_o1_use(state, data, T, v2, gate):
    """NotPellew o1 applies: T <= 8, RR on, the decode glue (no gluev2, o_in already normed), the o projection on sk2
    (BF16 out), FP32 stream, BF16 gate / norm weights, prepare's check passed."""
    if not NP_O1 or T > 8 or v2 or gate is not None or not state.get("o1_ok") or not _np_rr_use(state, T, v2):
        return False
    st_ = data["stream"]
    if st_.dtype != torch.float32 or not st_.is_contiguous() or tuple(st_.shape) != (T, HIDDEN):
        return False
    mmp_ = state.get("mm_pick", {})
    if mmp_.get((T, "o"), mmp_.get((_bucket(T), "o"), False)) != "bfp" or T > BFP_MAX_T:
        return False
    b_ = state["bfp"]
    ch = b_.get("choice", {}).get(("o", T)) or bfp__nearby_choice("o", T, b_) or bfp__static_choice("o", T, b_)
    return ch[0] == "sk2" and "o8h_r88" in b_.get("sk2", {})


def _np_o1_check(st):
    """NotPellew o1: _after_attention with O1 off (v2bw4: RR on, _boundary1) vs on, real weights, random o_in / stream at
    T 1 / 2 / 3 / 5 / 8, local_start 0 / 96, stream scales 2 / 0.02 / 30. Ids equal, or each differing token a near tie
    under the fp64 h of the same input (the chosen experts' biased scores at most 2e-3 below the 8th best; the judge
    allows 5e-2); out / s2 close on the tokens with equal ids; the O1 path taken. O1 off on any miss."""
    st["o1_ok"] = False
    if not NP_O1 or not st.get("np_rr_ok") or st.get("bfp") is None:
        return
    if st["gate1"].dtype != torch.bfloat16 or st["g_preffn"].dtype != torch.bfloat16:
        print("[o1] gate / norm weights not BF16: O1 off", flush=True)
        return
    dev = st["gate1"].device
    g = torch.Generator(device=dev).manual_seed(7719)
    wo = st["o"].double()
    rw = (st["pr"][4096:4352].double() + st["pr"][4352:4608].double())   # the router as hi + lo
    gw = 1.0 + st["g_preffn"].double()
    wg = st["gate1"].double() / 0.3
    b1 = torch.sigmoid(wg)
    a1 = torch.sqrt(torch.clamp(torch.sigmoid(-wg) * (1.0 + b1), min=1e-3))
    worst, used, ties, ntok = 0.0, [], 0, 0
    try:
        for T in (1, 2, 3, 5, 8):
            for ls in (0, 96):
                for sc in (2.0, 0.02, 30.0):
                    o_in = (torch.randn((T, 1024), generator=g, device=dev) * 0.5).to(torch.bfloat16)
                    data = {"stream": torch.randn((T, HIDDEN), generator=g, device=dev) * sc,
                            "local_start": torch.tensor([ls], dtype=torch.int32, device=dev)}
                    st["o1_ok"] = False
                    ref = _after_attention(data, st, o_in, None, T)
                    st["o1_ok"] = True
                    st["o1_last"] = False
                    new = _after_attention(data, st, o_in, None, T)
                    torch.cuda.synchronize()
                    if st["o1_last"]:
                        used.append(T)
                    same = (ref[2] == new[2]).all(-1)
                    ntok += T
                    if not bool(same.all()):
                        a = (o_in.double() @ wo.T).to(torch.bfloat16).double()
                        s1 = a1 * data["stream"].double() + b1 * a / torch.sqrt(a.pow(2).mean(-1, keepdim=True) + 1e-8)
                        h = s1 / torch.sqrt(s1.pow(2).mean(-1, keepdim=True) + 1e-5) * gw
                        bs = torch.sigmoid((h @ rw.T) * 0.1767766952966369) + st["bias"].double()
                        best8 = bs.topk(8, -1).values[:, -1:]
                        gap = (best8 - bs.gather(1, new[2].long())).max(-1).values
                        bad = (~same) & (gap > 2e-3)
                        if bool(bad.any()):
                            print(f"[o1] check T={T} ls={ls} sc={sc}: ids differ beyond a near tie "
                                  f"(gap {float(gap.max()):.2e}): O1 off", flush=True)
                            st["o1_ok"] = False
                            return
                        ties += int((~same).sum())
                    if not bool(same.any()):
                        continue
                    m_ = same[:, None]
                    e1 = float(((new[0].float() - ref[0].float()) * m_).norm() / (ref[0].float() * m_).norm())
                    e2 = float(((new[1] - ref[1]) * m_).norm() / (ref[1] * m_).norm())
                    worst = max(worst, e1, e2)
                    if not (e1 < 2e-2 and e2 < 5e-3):
                        print(f"[o1] check T={T} ls={ls} sc={sc}: rel out {e1:.2e}, s2 {e2:.2e}: O1 off", flush=True)
                        st["o1_ok"] = False
                        return
        if sorted(set(used)) != [1, 2, 3, 5, 8]:
            print(f"[o1] check: the O1 path ran only at {sorted(set(used))}: O1 off", flush=True)
            st["o1_ok"] = False
            return
        st["o1_ok"] = True
    except Exception as ex:  # noqa: BLE001
        st["o1_ok"] = False
        print("[o1] check failed, O1 off:", repr(ex)[:200], flush=True)
        return
    print(f"[o1] O1 on (_boundary1 deleted at T <= 8), worst rel {worst:.1e}, near-tie id changes {ties}/{ntok} tokens",
          flush=True)
''')
sub('''        _np_rr_check(st)    # NotPellew np2rr
        _np_ph("np2rr RR check")''', '''        _np_rr_check(st)    # NotPellew np2rr
        _np_ph("np2rr RR check")
    if _np_left(NP_CHECK_S) > 0:
        _np_o1_check(st)    # NotPellew o1
        _np_ph("o1 check")''')

# ------------------------------------------------------------------------------------------------ names, header
sub('name=f"np2rrw_dl_okc_bf16proj_v86y4_{arch}"', 'name=f"o1nb_dl_okc_bf16proj_v86y4_{arch}"')
sub("# Changes by team NotPellew (np2rr v2b on gld_hw2 = ",
    "# Changes by team NotPellew (o1 = np2rr v2b w4 + _boundary1 deleted at T <= 8: the o projection's epilogue writes the two "
    "scaled activation rows and four per-token sums, the fused pooler / router kernel combines its two accumulators per token "
    "with k1 = 1/rho(s1), k2 = k1/rho(a), _boundary2 recomputes s1 (problems/decode_layer/o1_nobarrier/make_o1.py); "
    "np2rr v2b on gld_hw2 = ")

# ------------------------------------------------------------------------------------------------ o1b (job 0574 follow-up)
# 0574 spans: o + pr chain -2.1 us at d1, but _boundary2 +2.1 us (its pre-wait window is only the unpooler's epilogue, so
# recomputing s1 there lands on the tail). o1b: the fused kernel's routing warps (idle during the pooler stream, holding
# 1/rho8(a)) write s1 = a1 * s + b1 * a / rho8(a) for their CTA's 64 columns; _boundary2 is v2bw4's again (reads s1).
if VAR in ("o1b", "o1c"):
    # E3 reverted: _boundary2 and its call exactly as in v2bw4
    sub("""               USE_PDL: tl.constexpr = False, O1: tl.constexpr = False, AO=None, STREAM=None, A1=None):""",
        """               USE_PDL: tl.constexpr = False):""")
    sub("""    if O1:   # NotPellew o1: no _boundary1, s1 = a1 * s + b1 * a / rho8(a) here (a: the o projection, BF16; it and the
        # stream completed before this kernel began, as S1 did: every kernel in between triggers after its own wait)
        a1v, b1v = _gate_ab(A1, offs)
        av = tl.load(AO + t * 8192 + offs).to(tl.float32)
        s1v = a1v * tl.load(STREAM + t * 8192 + offs) + b1v * (av * tl.rsqrt(tl.sum(av * av, 0) / 8192.0 + 1e-8))
    else:
        s1v = tl.load(S1 + t * 8192 + offs)
""", """    s1v = tl.load(S1 + t * 8192 + offs)
""")
    sub("""        if o1:   # NotPellew o1: s1 from the stream and the o projection
            _boundary2[(T,)](P, S, T, nu, s1, state["gate2"], state["gate2"], state["g_postffn"], state["g_next"],
                             s2, out, num_warps=16, USE_PDL=_pdl(T), launch_pdl=_pdl(T), O1=True, AO=Po,
                             STREAM=data["stream"], A1=state["gate1"])
        else:
            _boundary2[(T,)](P, S, T, nu, s1, state["gate2"], state["gate2"], state["g_postffn"], state["g_next"],
                             s2, out, num_warps=16, USE_PDL=_pdl(T), launch_pdl=_pdl(T))""",
        """        _boundary2[(T,)](P, S, T, nu, s1, state["gate2"], state["gate2"], state["g_postffn"], state["g_next"],
                         s2, out, num_warps=16, USE_PDL=_pdl(T), launch_pdl=_pdl(T))   # (o1b: s1 from the fused kernel)""")
    # host state: the fused launch also gets the stream, the gate, a (the o projection) and s1's buffer
    sub("""static float* g_o1f_sl = nullptr;""", """static float* g_o1f_sl = nullptr;
static const float* g_o1f_s = nullptr;            // NotPellew o1b: stream, gate, a, s1 out for the fused launch
static const __nv_bfloat16* g_o1f_g1 = nullptr;
static const __nv_bfloat16* g_o1f_a = nullptr;
static float* g_o1f_s1 = nullptr;""")
    sub("""void sk2_set_o1f(int64_t sl) { g_o1f_sl = reinterpret_cast<float*>(sl); }""",
        """void sk2_set_o1f(int64_t sl, int64_t st, int64_t g1, int64_t a, int64_t s1) {
  g_o1f_sl = reinterpret_cast<float*>(sl); g_o1f_s = reinterpret_cast<const float*>(st);
  g_o1f_g1 = reinterpret_cast<const __nv_bfloat16*>(g1); g_o1f_a = reinterpret_cast<const __nv_bfloat16*>(a);
  g_o1f_s1 = reinterpret_cast<float*>(s1);
}""")
    sub("""  g_o1f_sl = nullptr;
  return n;""", """  g_o1f_sl = nullptr; g_o1f_s = nullptr; g_o1f_g1 = nullptr; g_o1f_a = nullptr; g_o1f_s1 = nullptr;
  return n;""")
    sub("""void sk2_set_o1f(int64_t sl);""", """void sk2_set_o1f(int64_t sl, int64_t st, int64_t g1, int64_t a, int64_t s1);""")
    sub("""                'void sk2_set_o1f(int64_t) {}\\n'""", """                'void sk2_set_o1f(int64_t, int64_t, int64_t, int64_t, int64_t) {}\\n'""")
    # kernel: two more parameters (s1 out, a in)
    sub("""           __nv_bfloat16* __restrict__ o1x2, float* __restrict__ o1sl) {""",
        """           __nv_bfloat16* __restrict__ o1x2, float* __restrict__ o1sl, float* __restrict__ o1s1,
           const __nv_bfloat16* __restrict__ o1a) {""")
    sub("""    __nv_bfloat16* q3 = nullptr; float* q4 = nullptr;
    if constexpr (FUSE) {
      if (o1f) { q4 = g_o1f_sl; g_o1f_sl = nullptr; ++g_o1_taken; }""",
        """    __nv_bfloat16* q3 = nullptr; float* q4 = nullptr; float* q5 = nullptr; const __nv_bfloat16* q6 = nullptr;
    if constexpr (FUSE) {
      if (o1f) {
        q0 = g_o1f_s; q1 = g_o1f_g1; q4 = g_o1f_sl; q5 = g_o1f_s1; q6 = g_o1f_a;
        g_o1f_sl = nullptr; g_o1f_s = nullptr; g_o1f_g1 = nullptr; g_o1f_a = nullptr; g_o1f_s1 = nullptr;
        ++g_o1_taken;
      }""")
    sub("""r0, r1, r2, r3, r4, r5, r6, q0, q1, q2, q3, q4));""", """r0, r1, r2, r3, r4, r5, r6, q0, q1, q2, q3, q4, q5, q6));""")
    sub("""                                                                               q0, q1, q2, q3, q4);""",
        """                                                                               q0, q1, q2, q3, q4, q5, q6);""")
    # routing warps: 1/rho8(a) into shared memory too, then s1 for this CTA's 64 columns
    sub("""  __shared__ float np_o1k[2][8];                        // NotPellew o1: k1, k2 per token (routing warps -> consumers)""",
        """  __shared__ float np_o1k[3][8];                        // NotPellew o1: k1, k2 (o1b: + 1/rho8(a)) per token""")
    sub("""          np_o1k[0][lane] = k1;
          np_o1k[1][lane] = k2;
        }
        asm volatile("bar.arrive 4, %0;" :: "n"(NC + NP_RRW * 32) : "memory");   // to the consumers (no wait)""",
        """          np_o1k[0][lane] = k1;
          np_o1k[1][lane] = k2;
          np_o1k[2][lane] = k1 > 0.f ? k2 / k1 : 0.f;   // 1/rho8(a)
        }
        asm volatile("bar.arrive 4, %0;" :: "n"(NC + NP_RRW * 32) : "memory");   // to the consumers (no wait)
        asm volatile("bar.sync 3, %0;" :: "n"(NP_RRW * 32) : "memory");          // (o1b) every routing warp sees them
        {   // NotPellew o1b: s1 = a1 * s + b1 * a / rho8(a) for this CTA's 64 columns (_boundary1's s1; _boundary2 reads it)
          const int i = rw * 32 + lane, t = i >> 4, col = cta * 64 + (i & 15) * 4;
          if (t < M) {
            const float inv = np_o1k[2][t];
            const float4 sv = __ldg(reinterpret_cast<const float4*>(o1s + (size_t)t * 8192 + col));
            const uint2 ar = __ldcg(reinterpret_cast<const uint2*>(o1a + (size_t)t * 8192 + col));
            const float2 a01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ar.x));
            const float2 a23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ar.y));
            const float sv_[4] = {sv.x, sv.y, sv.z, sv.w}, av_[4] = {a01.x, a01.y, a23.x, a23.y};
            float r[4];
#pragma unroll
            for (int c = 0; c < 4; ++c) {   // a1, b1 as _gate_ab
              const float gw_ = __bfloat162float(o1g1[col + c]) / 0.3f;
              const float b1 = 1.f / (1.f + expf(-gw_));
              const float a1 = sqrtf(fmaxf((1.f / (1.f + expf(gw_))) * (1.f + b1), 1e-3f));
              r[c] = a1 * sv_[c] + b1 * (av_[c] * inv);
            }
            *reinterpret_cast<float4*>(o1s1 + (size_t)t * 8192 + col) = make_float4(r[0], r[1], r[2], r[3]);
          }
        }""")
    sub("""            if o1:
                bfp__get_ext().sk2_set_o1f(o1sl.data_ptr())""",
        """            if o1:   # (o1b: + stream, gate, a = the o projection, s1 out)
                bfp__get_ext().sk2_set_o1f(o1sl.data_ptr(), data["stream"].data_ptr(), state["gate1"].data_ptr(),
                                           Po.data_ptr(), s1.data_ptr())""")
    sub('name=f"o1nb_dl_okc_bf16proj_v86y4_{arch}"', 'name=f"o1nc_dl_okc_bf16proj_v86y4_{arch}"')
    sub("# Changes by team NotPellew (o1 = np2rr v2b w4 + _boundary1 deleted at T <= 8: ",
        "# Changes by team NotPellew (o1b = o1 with s1 written by the fused kernel's routing warps instead of recomputed in "
        "_boundary2; o1 = np2rr v2b w4 + _boundary1 deleted at T <= 8: ")

# ------------------------------------------------------------------------------------------------ o1c (job 0578 follow-up)
# 0578 (d1 sliding increments, v2bw4 -> o1b): o projection +1.76 us (its epilogue's stream / gate / norm-weight loads are a
# cold dependent round trip after the main loop), fused +1.20 us. o1c: the o epilogue threads load those (no producer
# dependency) into registers at the start of the consumer section, first used in the epilogue; the routing warps load
# s1's inputs before the k1 / k2 sums.
if VAR == "o1c":
    sub("""  float acc[NACC][MT][NT][4];""", """  // NotPellew o1c: the o projection's epilogue inputs (stream, gate, norm weight; no producer dependency) now, used
  // only in the epilogue, so their latency hides behind the main loop
  float4 o1_sv = make_float4(0.f, 0.f, 0.f, 0.f);
  uint2 o1_gr = make_uint2(0u, 0u), o1_wr = make_uint2(0u, 0u);
  // (only the o projection's instance: o8h at 8 tokens; every other sk2 instance keeps its registers)
  if constexpr (!FUSE && sizeof(OutT) == 2 && CL == 1 && MT == 1 && TOKR == 8 && R == 32 && NT == 4 && NWR == 1 &&
                WSK == 4 && UPW == 1) {
    static_assert(NW * 32 >= (R / 4) * 8, "o1c: one epilogue pass");
    if (o1x2 != nullptr && tid < (R / 4) * 8) {
      const int tt_ = tid / (R / 4), col_ = cta * R + (tid - tt_ * (R / 4)) * 4;
      if (tt_ < M) o1_sv = __ldg(reinterpret_cast<const float4*>(o1s + (size_t)tt_ * 8192 + col_));
      o1_gr = __ldg(reinterpret_cast<const uint2*>(o1g1 + col_));
      o1_wr = __ldg(reinterpret_cast<const uint2*>(o1gw + col_));
    }
  }
  float acc[NACC][MT][NT][4];""")
    sub("""          const float4 sv4 = __ldg(reinterpret_cast<const float4*>(o1s + (size_t)tt * 8192 + col));""",
        """          const float4 sv4 = o1_sv;   // (o1c: loaded before the main loop; idx == tid in the single pass)""")
    sub("""          for (int c = 0; c < 4; ++c) {   // a1, b1 as _gate_ab (the checkpoint's BF16 gate / 0.3)
            const float gw_ = __bfloat162float(o1g1[col + c]) / 0.3f;""",
        """          const float2 g01_ = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&o1_gr.x));
          const float2 g23_ = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&o1_gr.y));
          const float2 w01_ = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&o1_wr.x));
          const float2 w23_ = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&o1_wr.y));
          const float gv_[4] = {g01_.x, g01_.y, g23_.x, g23_.y}, wv_[4] = {w01_.x, w01_.y, w23_.x, w23_.y};
#pragma unroll
          for (int c = 0; c < 4; ++c) {   // a1, b1 as _gate_ab (the checkpoint's BF16 gate / 0.3)
            const float gw_ = gv_[c] / 0.3f;""")
    sub("""            const float wn = 1.f + __bfloat162float(o1gw[col + c]);""", """            const float wn = 1.f + wv_[c];""")
    # fused: s1's inputs before the k1 / k2 sums
    sub("""        const int rw = warp - (NW + 1 + NESC);""", """        const int rw = warp - (NW + 1 + NESC);
        const int s1i = rw * 32 + lane, s1t = s1i >> 4, s1c = cta * 64 + (s1i & 15) * 4;   // (o1c) s1's inputs first
        float4 s1sv = make_float4(0.f, 0.f, 0.f, 0.f);
        uint2 s1ar = make_uint2(0u, 0u), s1gr = make_uint2(0u, 0u);
        if (s1t < M) {
          s1sv = __ldg(reinterpret_cast<const float4*>(o1s + (size_t)s1t * 8192 + s1c));
          s1ar = __ldcg(reinterpret_cast<const uint2*>(o1a + (size_t)s1t * 8192 + s1c));
          s1gr = __ldg(reinterpret_cast<const uint2*>(o1g1 + s1c));
        }""")
    sub("""          const int i = rw * 32 + lane, t = i >> 4, col = cta * 64 + (i & 15) * 4;
          if (t < M) {
            const float inv = np_o1k[2][t];
            const float4 sv = __ldg(reinterpret_cast<const float4*>(o1s + (size_t)t * 8192 + col));
            const uint2 ar = __ldcg(reinterpret_cast<const uint2*>(o1a + (size_t)t * 8192 + col));""",
        """          const int t = s1t, col = s1c;
          if (t < M) {
            const float inv = np_o1k[2][t];
            const float4 sv = s1sv;
            const uint2 ar = s1ar;
            const float2 gg01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&s1gr.x));
            const float2 gg23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&s1gr.y));
            const float ggv[4] = {gg01.x, gg01.y, gg23.x, gg23.y};""")
    sub("""            for (int c = 0; c < 4; ++c) {   // a1, b1 as _gate_ab
              const float gw_ = __bfloat162float(o1g1[col + c]) / 0.3f;""",
        """            for (int c = 0; c < 4; ++c) {   // a1, b1 as _gate_ab
              const float gw_ = ggv[c] / 0.3f;""")
    sub('name=f"o1nc_dl_okc_bf16proj_v86y4_{arch}"', 'name=f"o1nd_dl_okc_bf16proj_v86y4_{arch}"')
    sub("# Changes by team NotPellew (o1b = o1 with s1 written",
        "# Changes by team NotPellew (o1c = o1b with the o epilogue's and s1's inputs loaded early; o1b = o1 with s1 written")
OUT.write_text(s)
print(f"wrote {OUT} {len(s.encode())} bytes md5 {hashlib.md5(s.encode()).hexdigest()}")
