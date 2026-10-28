"""Generate cand_vj_np2g.py = cand_vj_np2c.py (read only, md5-checked) + R2M: routing in the MoE prologue at T <= 32
(fusion round, decision 2; removing _route_split is worth up to +2.80 %, MEASURED 0253; ROOFLINE_np2b.md §14).

What moves where (T <= 32, the pooler / router on bf16_proj, the moe agent's kernel, no gluev2):
1. Top-8 routing -> the MoE kernel's prologue (every CTA, identical result, consumer threads only, after the producer
   warps leave and before FAST1). A warp per token, two tokens in flight per warp: 8 logits per lane,
   sc = sigmoid(logit * 0.1767766952966369), key = sc + bias; 8 rounds of warp argmax (redux.sync max of an
   order-preserving uint key, then min index among the tied lanes = tl.argmax's lowest index); weights sc / (sum of
   the 8 + 1e-15). Local ids (id - local_start + 256) % 256 < 32 else -1 go straight into S.eid (route() skips its
   topk_ids loads), the weights into S.frw[256], the per-token rstd into S.frs[32]; CTA 0 writes the global ids
   (kernel_fn's third output). FAST1 reads S.eid, the final combine S.frw.
2. The pre-expert norm: the pooler's sk2 epilogue (fused pooler + router at T 1-16, the separate pooler at T 32)
   stores x' = bf16(bf16(p) * (1 + pre_expert_norm)) and adds each token's sum of bf16(p)^2 (one RED per token per
   CTA after a segment shuffle over the token's R/4 lanes; 128 B per token) into xss, zeroed by _boundary1 of the
   same call (after its PDL wait). The MoE's phase-A epilogue multiplies gate and up by rstd[token] at all 9 SwiGLU
   sites (exact algebra: W (x * r) = r * W x; only the bf16 rounding point of x moves).
3. One-shot host setters (consumed by the next launch, so nothing else sees them): sk2_set_pool (the next bf16
   N = 4096 sk2 launch; sk2_pool_take() reports it), okc_set_froute (the next okc_run). If the pooler launch did not
   take it, the call falls back to _route_split on the plain pooled output.
4. prepare: _after_attention with R2M off vs on at T 1, 3, 8, 12, 16, 24, 32 and local_start 0 / 96 (real weights,
   random o_in / stream): ids exact, out / s2 close, and the fused path really taken; R2M off on any miss.
Extension names: the MoE and bf16_proj builds np2c_ -> np2g_ (attention unchanged).
usage: python3 problems/decode_layer/rebase/make_np2g.py
"""
import hashlib
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
SRC = HERE / "cand_vj_np2c.py"
OUT = HERE / "cand_vj_np2g.py"
NP2C_MD5 = "ef265935566ed8d2a51754311754e448"
s = SRC.read_text()
if hashlib.md5(s.encode()).hexdigest() != NP2C_MD5:
    sys.exit("cand_vj_np2c.py is not the np2c this generator was written for")


def sub(old, new, count=1):
    global s
    c = s.count(old)
    if c != count:
        sys.exit(f"{c}x (want {count}): {old[:110]!r}")
    s = s.replace(old, new)


# ------------------------------------------------------------------------------------------------ MoE kernel source
sub("""  const __nv_bfloat16* x; const int* topk_ids; const float* topk_w;
  int M, lo, nloc;
""", """  const __nv_bfloat16* x; const int* topk_ids; const float* topk_w;
  int M, lo, nloc;
  // NotPellew np2g R2M: routing in the prologue when fr_logits != null (M <= 32, lo == 0): router logits [M, 256] fp32,
  // bias [256] fp32, local_start [1], per-token sums of bf16(pooled)^2 (128 B apart), the global ids output [M, 8]
  const float* fr_logits; const float* fr_bias; const int* fr_ls; const float* fr_xss; int* fr_ids;
""")
sub("""  short pos[EMAX];   // entry -> pair position, -1 if not local
};""", """  short pos[EMAX];   // entry -> pair position, -1 if not local
  float frw[256];    // NotPellew np2g R2M: routing weights per entry (fused routing, M <= 32)
  float frs[32];     // NotPellew np2g R2M: per-token pre-expert rstd
};
// NotPellew np2g R2M: the routing inputs, from shared memory when the prologue computed them
#define NP2G_FR_ON (p.fr_logits != nullptr)
#define NP2G_TID(i) (NP2G_FR_ON ? (int)reinterpret_cast<const Smem*>(smem_raw)->eid[(i)] + p.lo : __ldg(p.topk_ids + (i)))
#define NP2G_TW(i) (NP2G_FR_ON ? reinterpret_cast<const Smem*>(smem_raw)->frw[(i)] : p.topk_w[(i)])
#define NP2G_TWG(i) (NP2G_FR_ON ? reinterpret_cast<const Smem*>(smem_raw)->frw[(i)] : __ldg(p.topk_w + (i)))
#define NP2G_RS(q) (NP2G_FR_ON ? reinterpret_cast<const Smem*>(smem_raw)->frs[reinterpret_cast<const Smem*>(smem_raw)->ent[(q)] >> 3] : 1.f)""")
# route(): the topk_ids loads only without fused routing (S.eid is filled already)
sub("""  if (tid < NW * 32) S.wc[tid >> 5][tid & 31] = 0;
#if OKC_RLOAD && OKC_WGS  // (the small builds lose 1-2% with it: their E is at most 256)
""", """  if (tid < NW * 32) S.wc[tid >> 5][tid & 31] = 0;
  if (!NP2G_FR_ON) {   // NotPellew np2g R2M: the fused routing step wrote S.eid already
#if OKC_RLOAD && OKC_WGS  // (the small builds lose 1-2% with it: their E is at most 256)
""")
sub("""    S.eid[i] = (signed char)((e >= 0 && e < p.nloc) ? e : -1);
  }
#endif
  CTA_SYNC();
""", """    S.eid[i] = (signed char)((e >= 0 && e < p.nloc) ? e : -1);
  }
#endif
  }
  CTA_SYNC();
""")
# the routing step itself, before the kernel
sub("""// a volatile shared load at every use: hoisted, the pointer would stay live across the accumulate loops (96-register
// cap: spills)""", """// ---------------------------------------------------------------- NotPellew np2g R2M: routing in the prologue
// Every CTA, identical result, consumer threads only. A warp per token, two tokens in flight per warp. Keys: an
// order-preserving uint of sigmoid(logit / sqrt(32)) + bias; per round the warp's largest key (redux max), then the
// lowest expert id among the lanes holding it (redux min) = tl.argmax; the winner's key -> 0 (below every finite key).
__device__ __forceinline__ unsigned np2g_key(float v) {
  const unsigned u = __float_as_uint(v);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__device__ __forceinline__ void np2g_froute(const Params& p, Smem& S) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  constexpr int NWC = NT / 32;
  const int ls = __ldg(p.fr_ls);
  float bias[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) bias[j] = __ldg(p.fr_bias + j * 32 + lane);
  for (int t0 = warp; t0 < p.M; t0 += 2 * NWC) {
    const int t1 = t0 + NWC;
    const bool v1 = t1 < p.M;
    float sc0[8], sc1[8];
    unsigned k0[8], k1[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float l0 = __ldcg(p.fr_logits + t0 * 256 + j * 32 + lane);
      const float l1 = v1 ? __ldcg(p.fr_logits + t1 * 256 + j * 32 + lane) : 0.f;
      sc0[j] = 1.f / (1.f + __expf(-l0 * 0.1767766952966369f));
      sc1[j] = 1.f / (1.f + __expf(-l1 * 0.1767766952966369f));
      k0[j] = np2g_key(sc0[j] + bias[j]);
      k1[j] = np2g_key(sc1[j] + bias[j]);
    }
    int id0 = 0, id1 = 0;
    float w0 = 0.f, w1 = 0.f;
#pragma unroll 1
    for (int k = 0; k < 8; ++k) {   // (rounds are sequential: unrolling only grows the once-run prologue code)
      unsigned b0 = k0[0], b1 = k1[0];
      int j0 = 0, j1 = 0;
#pragma unroll
      for (int j = 1; j < 8; ++j) {
        if (k0[j] > b0) { b0 = k0[j]; j0 = j; }
        if (k1[j] > b1) { b1 = k1[j]; j1 = j; }
      }
      const unsigned m0 = __reduce_max_sync(0xffffffffu, b0), m1 = __reduce_max_sync(0xffffffffu, b1);
      const unsigned e0 = __reduce_min_sync(0xffffffffu, b0 == m0 ? (unsigned)(j0 * 32 + lane) : 0xffffu);
      const unsigned e1 = __reduce_min_sync(0xffffffffu, b1 == m1 ? (unsigned)(j1 * 32 + lane) : 0xffffu);
      float s0 = 0.f, s1 = 0.f;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        if (j == j0) s0 = sc0[j];
        if (j == j1) s1 = sc1[j];
      }
      const float x0 = __shfl_sync(0xffffffffu, s0, (int)(e0 & 31u)), x1 = __shfl_sync(0xffffffffu, s1, (int)(e1 & 31u));
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        if ((unsigned)(j * 32 + lane) == e0) k0[j] = 0u;
        if ((unsigned)(j * 32 + lane) == e1) k1[j] = 0u;
      }
      if (lane == k) { id0 = (int)e0; w0 = x0; id1 = (int)e1; w1 = x1; }
    }
    float q0 = lane < 8 ? w0 : 0.f, q1 = lane < 8 ? w1 : 0.f;
#pragma unroll
    for (int o = 4; o; o >>= 1) {
      q0 += __shfl_xor_sync(0xffffffffu, q0, o);
      q1 += __shfl_xor_sync(0xffffffffu, q1, o);
    }
    if (lane < 8) {
      const int qa = t0 * 8 + lane, la = (id0 - ls + 256) & 255;
      S.eid[qa] = (signed char)(la < 32 ? la : -1);
      S.frw[qa] = w0 / (q0 + 1e-15f);
      if (blockIdx.x == 0) p.fr_ids[qa] = id0;
      if (v1) {
        const int qb = t1 * 8 + lane, lb = (id1 - ls + 256) & 255;
        S.eid[qb] = (signed char)(lb < 32 ? lb : -1);
        S.frw[qb] = w1 / (q1 + 1e-15f);
        if (blockIdx.x == 0) p.fr_ids[qb] = id1;
      }
    }
  }
  for (int t = tid; t < p.M; t += NT) S.frs[t] = rsqrtf(__ldcg(p.fr_xss + t * 32) * (1.f / 4096.f) + 1e-5f);
}

// a volatile shared load at every use: hoisted, the pointer would stay live across the accumulate loops (96-register
// cap: spills)""")
sub("""    if (tid < NT + 32) wgs_wproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));
    else wgs_xproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));
    return;
  }
#endif
#if FAST1_ON
""", """    if (tid < NT + 32) wgs_wproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));
    else wgs_xproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));
    return;
  }
#endif
  if (NP2G_FR_ON) {   // NotPellew np2g R2M: top-8 routing of this launch's tokens, before anything reads it
    np2g_froute(p, S);
    CTA_SYNC();
  }
#if FAST1_ON
""")
# FAST1 and the final combine read the fused routing
sub("if (i < p.M * 8) { e = __ldg(p.topk_ids + i) - p.lo; if (e < 0 || e >= p.nloc) e = -1; }",
    "if (i < p.M * 8) { e = NP2G_TID(i) - p.lo; if (e < 0 || e >= p.nloc) e = -1; }")
sub("const int ev0 = ln < E8 ? __ldg(p.topk_ids + ln) : 0, ev1 = ln + 32 < E8 ? __ldg(p.topk_ids + ln + 32) : 0;",
    "const int ev0 = ln < E8 ? NP2G_TID(ln) : 0, ev1 = ln + 32 < E8 ? NP2G_TID(ln + 32) : 0;")
sub("const int e = __ldg(p.topk_ids + i) - p.lo;", "const int e = NP2G_TID(i) - p.lo;", 2)
sub("wvp[s] = (qvp[s] >= 0) ? __ldg(p.topk_w + tkp * 8 + s) : 0.f;", "wvp[s] = (qvp[s] >= 0) ? NP2G_TWG(tkp * 8 + s) : 0.f;")
sub("p.topk_w[tk * 8 + sl]", "NP2G_TW(tk * 8 + sl)")
sub("p.topk_w[tk * 8 + s]", "NP2G_TW(tk * 8 + s)", 2)
# phase A: gate and up times the token's pre-expert rstd (all 9 SwiGLU sites)
sub("const float gt = s0 * gsc, up = s1 * gsc;",
    "const float gsr = gsc * NP2G_RS(st + tk);   // NotPellew np2g R2M\n          const float gt = s0 * gsr, up = s1 * gsr;", 6)
sub("      float gt = r[h] * gsc, up = r[2 + h] * gsc;",
    "      const float gsr = gsc * NP2G_RS(pstart + tk);   // NotPellew np2g R2M\n      float gt = r[h] * gsr, up = r[2 + h] * gsr;")
sub("const float gt = (h ? sm.y : sm.x) * gsc, up = (h ? sm.w : sm.z) * gsc;",
    "const float gsr = gsc * NP2G_RS(st + tk);   // NotPellew np2g R2M\n          const float gt = (h ? sm.y : sm.x) * gsr, up = (h ? sm.w : sm.z) * gsr;")
sub("const float gt = d4[h] * gsc, up = d4[2 + h] * gsc;",
    "const float gsr = gsc * NP2G_RS(jst + tk);   // NotPellew np2g R2M\n        const float gt = d4[h] * gsr, up = d4[2 + h] * gsr;")
# host: one-shot setter consumed by okc_run
sub("""static int g_okc_pdl = 0;  // launch with programmatic stream serialization (PDL); off unless okc_set_pdl(1)
""", """static int g_okc_pdl = 0;  // launch with programmatic stream serialization (PDL); off unless okc_set_pdl(1)
// NotPellew np2g R2M: fused routing for the NEXT okc_run only (one-shot)
static const float* g_np2g_logits = nullptr;
static const float* g_np2g_bias = nullptr;
static const int* g_np2g_ls = nullptr;
static const float* g_np2g_xss = nullptr;
static int* g_np2g_ids = nullptr;
void okc_set_froute(int64_t logits, int64_t bias, int64_t ls, int64_t xss, int64_t ids) {
  g_np2g_logits = reinterpret_cast<const float*>(logits); g_np2g_bias = reinterpret_cast<const float*>(bias);
  g_np2g_ls = reinterpret_cast<const int*>(ls); g_np2g_xss = reinterpret_cast<const float*>(xss);
  g_np2g_ids = reinterpret_cast<int*>(ids);
}
""")
sub("""  p.M = (int)x.size(0); p.lo = (int)lo; p.nloc = (int)nloc;
""", """  p.M = (int)x.size(0); p.lo = (int)lo; p.nloc = (int)nloc;
  p.fr_logits = g_np2g_logits; p.fr_bias = g_np2g_bias; p.fr_ls = g_np2g_ls; p.fr_xss = g_np2g_xss; p.fr_ids = g_np2g_ids;
  g_np2g_logits = nullptr; g_np2g_bias = nullptr; g_np2g_ls = nullptr; g_np2g_xss = nullptr; g_np2g_ids = nullptr;
  TORCH_CHECK(p.fr_logits == nullptr || (p.M <= 32 && lo == 0 && p.fr_bias && p.fr_ls && p.fr_xss && p.fr_ids),
              "np2g fused routing: M <= 32, lo == 0 and every pointer set");
""")
sub("""void okc_set_coop(int64_t m);
\"\"\"
_MOE = None""", """void okc_set_coop(int64_t m);
void okc_set_froute(int64_t logits, int64_t bias, int64_t ls, int64_t xss, int64_t ids);
\"\"\"
_MOE = None""")
sub('''            name=f"np2c_dl_okc_moe_w4a16_v216x_{tag}_sm{arch}",   # NotPellew h1 K4''',
    '''            name=f"np2g_dl_okc_moe_w4a16_v216x_{tag}_sm{arch}",   # NotPellew h1 K4''')
sub('''            functions=["okc_run", "okc_set_pdl", "okc_set_coop"],   # NotPellew h1 K3''',
    '''            functions=["okc_run", "okc_set_pdl", "okc_set_coop", "okc_set_froute"],   # NotPellew h1 K3, np2g''')

# ------------------------------------------------------------------------------------------- bf16_proj sk2: pooler
sub("""static int g_sk2_pdl = 0;
void sk2_set_pdl(int64_t n) { g_sk2_pdl = (int)n; }
""", """static int g_sk2_pdl = 0;
void sk2_set_pdl(int64_t n) { g_sk2_pdl = (int)n; }
// NotPellew np2g R2M: the NEXT bf16 N = 4096 (pooler) sk2 launch scales its output by (1 + gpre) and adds per-token
// sums of bf16(out)^2 into xss[t * 32] (one-shot; sk2_pool_take() returns how many launches took it and clears it)
static const __nv_bfloat16* g_np2g_gpre = nullptr;
static float* g_np2g_xss = nullptr;
static int g_np2g_taken = 0;
void sk2_set_pool(int64_t gpre, int64_t xss) {
  g_np2g_gpre = reinterpret_cast<const __nv_bfloat16*>(gpre); g_np2g_xss = reinterpret_cast<float*>(xss);
}
int64_t sk2_pool_take() {
  const int64_t n = g_np2g_taken;
  g_np2g_taken = 0; g_np2g_gpre = nullptr; g_np2g_xss = nullptr;
  return n;
}
""")
sub("""           float* __restrict__ part, int* __restrict__ rcnt, int pdl) {""",
    """           float* __restrict__ part, int* __restrict__ rcnt, int pdl,
           const __nv_bfloat16* __restrict__ pgpre, float* __restrict__ pxss) {""")
sub("""  constexpr int R4 = R / 4;
  for (int idx = tid; idx < R4 * M; idx += NC) {
    const int tt = idx / R4, row = (idx - tt * R4) * 4;""", """  constexpr int R4 = R / 4;
  constexpr bool NP2G_POOLOK = sizeof(OutT) == 2 && R4 <= 32 && (32 % R4) == 0;
  if (NP2G_POOLOK && pgpre != nullptr) {
    if constexpr (NP2G_POOLOK) {
      // NotPellew np2g R2M (pooler): x' = bf16(bf16(v) * (1 + gpre)) and the token's sum of bf16(v)^2 (segment of
      // R4 lanes, one RED per token per CTA). Warp-uniform trip count: every lane reaches the shuffles.
      for (int base = tid - lane; base < R4 * M; base += NC) {
        const int idx = base + lane;
        const bool ok = idx < R4 * M;
        const int tt = ok ? idx / R4 : 0, row = ok ? (idx - tt * R4) * 4 : 0;
        float ss = 0.f;
        if (ok) {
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
            const float4 pv = *reinterpret_cast<const float4*>(red + (w * TOKS + tt) * RP + row);
            v.x += pv.x; v.y += pv.y; v.z += pv.z; v.w += pv.w;
#pragma unroll
            for (int c = 0; c < CL - 1; ++c) {
              const float4 qv = *reinterpret_cast<const float4*>(peer + ((c * WSK + w) * TOKS + tt) * RP + row);
              v.x += qv.x; v.y += qv.y; v.z += qv.z; v.w += qv.w;
            }
          }
          const float2 fl = __bfloat1622float2(__floats2bfloat162_rn(v.x, v.y));
          const float2 fh = __bfloat1622float2(__floats2bfloat162_rn(v.z, v.w));
          ss = fl.x * fl.x + fl.y * fl.y + fh.x * fh.x + fh.y * fh.y;
          const int col = cta * R + row;
          const uint2 gq = __ldg(reinterpret_cast<const uint2*>(pgpre + col));
          const float2 g01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gq.x));
          const float2 g23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gq.y));
          __nv_bfloat162 lo = __floats2bfloat162_rn(fl.x * (1.f + g01.x), fl.y * (1.f + g01.y));
          __nv_bfloat162 hi = __floats2bfloat162_rn(fh.x * (1.f + g23.x), fh.y * (1.f + g23.y));
          uint2 pk;
          pk.x = *reinterpret_cast<uint32_t*>(&lo);
          pk.y = *reinterpret_cast<uint32_t*>(&hi);
          *reinterpret_cast<uint2*>(out + (size_t)tt * N + col) = pk;
        }
#pragma unroll
        for (int o = 1; o < R4; o <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        if (ok && (lane & (R4 - 1)) == 0) atomicAdd(pxss + tt * 32, ss);
      }
    }
  } else
  for (int idx = tid; idx < R4 * M; idx += NC) {
    const int tt = idx / R4, row = (idx - tt * R4) * 4;""")
sub("""    const int pdl = g_sk2_pdl;
    if (CL > 1 || pdl > 0) {""", """    const int pdl = g_sk2_pdl;
    const __nv_bfloat16* pgp = nullptr;   // NotPellew np2g R2M: the pooler epilogue (one-shot, bf16 N = 4096 only)
    float* pxs = nullptr;
    if constexpr (sizeof(OutT) == 2 && R / 4 <= 32 && (32 % (R / 4)) == 0) {
      if (g_np2g_gpre != nullptr && N == 4096 && M <= 32) {
        pgp = g_np2g_gpre; pxs = g_np2g_xss;
        g_np2g_gpre = nullptr; g_np2g_xss = nullptr;
        ++g_np2g_taken;
      }
    }
    if (CL > 1 || pdl > 0) {""")
sub("""                                        wsr, outr, part, rcnt, pdl));""",
    """                                        wsr, outr, part, rcnt, pdl, pgp, pxs));""")
sub("""                                                                               wsr, outr, part, rcnt, 0);""",
    """                                                                               wsr, outr, part, rcnt, 0, pgp, pxs);""")
sub("""void sk2_set_pdl(int64_t n);
\"\"\"""", """void sk2_set_pdl(int64_t n);
void sk2_set_pool(int64_t gpre, int64_t xss);
int64_t sk2_pool_take();
\"\"\"""")
sub("""                'void sk2_set_pdl(int64_t) {}')""",
    """                'void sk2_set_pdl(int64_t) {}\\n'
                'void sk2_set_pool(int64_t, int64_t) {}\\n'
                'int64_t sk2_pool_take() { return 0; }')""")
sub('''            name=f"np2c_dl_okc_bf16proj_v86y4_{arch}"''', '''            name=f"np2g_dl_okc_bf16proj_v86y4_{arch}"''')
sub('''            functions=["skinny_tma_a", "gemm90", "wide", "sk2", "gq", "sk2f", "sk2_set_pdl"],''',
    '''            functions=["skinny_tma_a", "gemm90", "wide", "sk2", "gq", "sk2f", "sk2_set_pdl", "sk2_set_pool", "sk2_pool_take"],''')

# ------------------------------------------------------------------------------------- _boundary1 zeroes xss
sub('''def _boundary1(P, S: tl.constexpr, T, STREAM, A1, B1, G, S1OUT, HOUT, USE_PDL: tl.constexpr = False):''',
    '''def _boundary1(P, S: tl.constexpr, T, STREAM, A1, B1, G, S1OUT, HOUT, USE_PDL: tl.constexpr = False,
               XSS=None, ZXS: tl.constexpr = False):''')
sub('''        tl.extra.cuda.gdc_wait()   # P (the o-projection) is the producer's output
    a = tl.zeros([8192], dtype=tl.float32)''', '''        tl.extra.cuda.gdc_wait()   # P (the o-projection) is the producer's output
    if ZXS:   # NotPellew np2g R2M: this call's pre-expert sums (the pooler epilogue adds to them, later)
        tl.store(XSS + t * 32, 0.0)
    a = tl.zeros([8192], dtype=tl.float32)''')

# ------------------------------------------------------------------------------------- Python: wiring + self-check
sub('''def _after_attention(data, state, o_in, gate, T):''', '''NP2G_FR = True   # NotPellew np2g R2M: routing in the MoE prologue at T <= 32 (prepare's check may turn it off)


def _np2g_use(state, T, v2):
    """NotPellew np2g R2M applies: T <= 32, pooler / router on bf16_proj, the moe agent's kernel, no gluev2."""
    if not NP2G_FR or v2 or T > 32 or not state.get("np2g_ok") or state.get("bfp") is None or not state["ma_ok"]:
        return False
    mmp_ = state.get("mm_pick", {})
    ppick_ = mmp_.get((T, "pr"), mmp_.get((_bucket(T), "pr"), False))
    if ppick_ not in ("bfpf", "bfp") or (ppick_ == "bfpf" and not state.get("sm90", True)):
        return False
    moe_ = state["moe_pick"].get(T, state["moe_pick"].get(_bucket(T), "agent"))
    if moe_ == "marlin" and state["bank"] is None:
        moe_ = "agent"
    if moe_ == "agent" and state["bank"] is not None and _np_moe_build_of(T) in state.get("np_moe_bad", ()):
        return False
    return moe_ == "agent" and MOE_HAS_PDL


def _np2g_check(st):
    """NotPellew np2g R2M: _after_attention with the fused routing off vs on (real weights, random o_in / stream) at
    T 1, 3, 8, 12, 16, 24, 32 and local_start 0 / 96: ids exact, out / s2 close, the fused path taken. Off on a miss."""
    st["np2g_ok"] = False
    if not NP2G_FR or st.get("bfp") is None or not st.get("ma_ok"):
        return
    dev = st["gate1"].device
    g = torch.Generator(device=dev).manual_seed(5309)
    worst, used = 0.0, []
    try:
        for T in (1, 3, 8, 12, 16, 24, 32):
            for ls in (0, 96):
                o_in = (torch.randn((T, 1024), generator=g, device=dev) * 0.5).to(torch.bfloat16)
                data = {"stream": torch.randn((T, HIDDEN), generator=g, device=dev) * 2.0,
                        "local_start": torch.tensor([ls], dtype=torch.int32, device=dev)}
                st["np2g_ok"] = False
                ref = _after_attention(data, st, o_in, None, T)
                st["np2g_ok"] = True
                st["np2g_last"] = False
                new = _after_attention(data, st, o_in, None, T)
                torch.cuda.synchronize()
                if st["np2g_last"]:
                    used.append((T, ls))
                if not torch.equal(ref[2], new[2]):
                    nbad = int((ref[2] != new[2]).any(-1).sum())
                    print(f"[np2g] R2M check T={T} ls={ls}: ids differ on {nbad} tokens: R2M off", flush=True)
                    st["np2g_ok"] = False
                    return
                e1 = float((new[0].float() - ref[0].float()).norm() / ref[0].float().norm())
                e2 = float((new[1] - ref[1]).norm() / ref[1].norm())
                worst = max(worst, e1, e2)
                if not (e1 < 2e-2 and e2 < 5e-3):
                    print(f"[np2g] R2M check T={T} ls={ls}: rel out {e1:.2e}, s2 {e2:.2e}: R2M off", flush=True)
                    st["np2g_ok"] = False
                    return
        st["np2g_ok"] = True
    except Exception as ex:  # noqa: BLE001
        st["np2g_ok"] = False
        print("[np2g] R2M check failed, R2M off:", repr(ex)[:200], flush=True)
        return
    print(f"[np2g] R2M on (routing in the MoE prologue), worst rel {worst:.1e}, fused at {sorted(set(t for t, _ in used))}",
          flush=True)


def _after_attention(data, state, o_in, gate, T):''')
sub('''    s1 = torch.empty((T, HIDDEN), **f32)
    h = torch.empty((T, HIDDEN), device=dev, dtype=torch.bfloat16)
    if v2:
        # o projection with no K split''', '''    s1 = torch.empty((T, HIDDEN), **f32)
    h = torch.empty((T, HIDDEN), device=dev, dtype=torch.bfloat16)
    fr = _np2g_use(state, T, v2)   # NotPellew np2g R2M: routing in the MoE prologue
    xss = torch.empty((T * 32,), **f32) if fr else None   # zeroed by _boundary1 below, summed by the pooler epilogue
    if v2:
        # o projection with no K split''')
sub('''        _boundary1[(T,)](P, S, T, data["stream"], state["gate1"], state["gate1"], state["g_preffn"], s1, h,
                         num_warps=16, USE_PDL=_pdl(T), launch_pdl=_pdl(T))''', '''        _boundary1[(T,)](P, S, T, data["stream"], state["gate1"], state["gate1"], state["g_preffn"], s1, h,
                         num_warps=16, USE_PDL=_pdl(T), launch_pdl=_pdl(T), XSS=xss, ZXS=fr)''')
sub('''        _bfp_pdl(T)
        P, S = bfp_fused_pooler_router(h, state["bfp"]), -1''', '''        _bfp_pdl(T)
        if fr:   # NotPellew np2g R2M: the pooler epilogue writes x' and the per-token sums
            bfp__get_ext().sk2_set_pool(state["g_preexp"].data_ptr(), xss.data_ptr())
        P, S = bfp_fused_pooler_router(h, state["bfp"]), -1
        if fr and bfp__get_ext().sk2_pool_take() != 1:
            fr = False''')
sub('''        pooled = _bfp_gemm(state, "pool", h, T, D_EXPERT, HIDDEN)          # bf16 [T, 4096]''',
    '''        if fr:   # NotPellew np2g R2M
            bfp__get_ext().sk2_set_pool(state["g_preexp"].data_ptr(), xss.data_ptr())
        pooled = _bfp_gemm(state, "pool", h, T, D_EXPERT, HIDDEN)          # bf16 [T, 4096]
        if fr and bfp__get_ext().sk2_pool_take() != 1:
            fr = False''')
sub('''    else:
        P, S = dense(h, state["pr"], T, state, "pr")
    ids = torch.empty((T, 8), device=dev, dtype=torch.int32)''', '''    else:
        P, S = dense(h, state["pr"], T, state, "pr")
    fr = fr and S == -1   # NotPellew np2g R2M
    ids = torch.empty((T, 8), device=dev, dtype=torch.int32)''')
sub('''    xm = torch.empty((T, D_EXPERT), device=dev, dtype=torch.bfloat16)
    if S == -1:  # pooler and router came from the bf16_proj kernels as two separate tensors''', '''    xm = torch.empty((T, D_EXPERT), device=dev, dtype=torch.bfloat16)
    fr = fr and use_ma
    state["np2g_last"] = fr
    if fr:   # NotPellew np2g R2M: x' from the pooler epilogue; top-8, weights and the norm's rstd in the MoE prologue
        xm, fr_logits = P
    elif S == -1:  # pooler and router came from the bf16_proj kernels as two separate tensors''')
sub('''        for m0 in range(0, T, _MA_MMAX):      # (their scratch is sized for MMAX: T > 384 would overrun it)
            m1 = min(T, m0 + _MA_MMAX)
            ext.okc_run(''', '''        for m0 in range(0, T, _MA_MMAX):      # (their scratch is sized for MMAX: T > 384 would overrun it)
            m1 = min(T, m0 + _MA_MMAX)
            if fr:   # NotPellew np2g R2M (T <= 32: one launch)
                ext.okc_set_froute(fr_logits.data_ptr(), state["bias"].data_ptr(), data["local_start"].data_ptr(),
                                   xss.data_ptr(), ids.data_ptr())
            ext.okc_run(''')
# prepare: the check after the moe / pooler checks, before the warm-up
sub('''    if not NP_TUNE:
        _np_warm(st)        # NotPellew h1b B1''', '''    if _np_left(NP_CHECK_S) > 0:
        _np2g_check(st)     # NotPellew np2g R2M
        _np_ph("np2g R2M check")
    if not NP_TUNE:
        _np_warm(st)        # NotPellew h1b B1''')
sub("# Changes by team NotPellew (", "# Changes by team NotPellew (cand_vj_np2g = cand_vj_np2c + R2M routing in the MoE prologue, rebase/make_np2g.py;\n# ", 1)
OUT.write_text(s)
print(f"wrote {OUT} {len(s.encode())} bytes md5 {hashlib.md5(s.encode()).hexdigest()}")
