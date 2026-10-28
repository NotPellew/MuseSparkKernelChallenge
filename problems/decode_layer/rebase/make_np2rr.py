"""Generate cand_vj_np2rr.py = cand_vj_np2w.py (read only, md5-checked) + RR: _route_split removed at T <= 16
(Yannic-approved, orchestrator 2026-10-28 ~19:50 UTC; removal measured +2.80 % in 0253, fused-path shapes only here).

Where the routing work goes (the fused pooler + router sk2f path: T 1-16, the moe agent's tiny / tiny2 / mid builds):
1. Top-8 in sk2f. The CTA that finalizes the LAST of the 32 router tiles runs sigmoid -> top-8 -> weights -> local ids for
   all M tokens (warp per token; np2g's redux code, unit-tested exact vs tl.argmax by lab/r2m_unit.py) and writes
   ids / local ids / weights, replacing _route_split's outputs.
   - How it knows it is last: a second-level counter rcnt[32] (the fused path's counter buffer grows from 32 to 33 ints),
     add acq_rel after its own tile's finalize. Monotonic mod 32, like vjeux's per-tile mod-4 counters, so no reset.
   - Reads the 256 logits per token with ld.cg after the acquire.
2. The pre-expert norm. sk2f's pooler epilogue stores x' = bf16(bf16(p) * (1 + pre_expert_norm)) and one partial
   Σ bf16(p)^2 per (CTA, token) into xpart[cta * 32 + t]: a fixed slot, no atomics, deterministic.
   The MoE (non-WGS builds only) sums the 128 partials per token in fixed order before route() and multiplies gate
   and up by rstd before SiLU at the 8 non-WGS SwiGLU sites. The WGS build compiles its sites to the old code
   (NP_RR_RS = 1).
3. _route_split is skipped on that path; x' goes to the MoE as x.
One-shot host setters (sk2_set_rr for the next fused launch, okc_set_rr for the next okc_run); if the fused launch did
not take it, the call falls back to _route_split on the plain pooled output. sk2's four load-bearing
fence.proxy.async.shared::cta stay as they are (GROKBOT 10-28i); no new arrive.
prepare: _after_attention with RR off vs on at T 1, 3, 8, 12, 16 and local_start 0 / 96 (ids exact, out / s2 close,
the fused path taken); RR off on any miss.
Extension names: bf16_proj np2w_ -> np2rr_, MoE np2b_ -> np2rr_.
usage: python3 problems/decode_layer/rebase/make_np2rr.py"""
import hashlib
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
NP2W_MD5 = "f94e8b59fd6080533f379383e6506085"
OUT = HERE / "cand_vj_np2rr.py"
s = (HERE / "cand_vj_np2w.py").read_text()
if hashlib.md5(s.encode()).hexdigest() != NP2W_MD5:
    sys.exit("cand_vj_np2w.py is not the np2w this generator was written for")


def sub(old, new, count=1):
    global s
    c = s.count(old)
    if c != count:
        sys.exit(f"{c}x (want {count}): {old[:110]!r}")
    s = s.replace(old, new)


# ------------------------------------------------------------------------------------------ bf16_proj sk2 / sk2f
sub("""static int g_sk2_pdl = 0;
void sk2_set_pdl(int64_t n) { g_sk2_pdl = (int)n; }
""", """static int g_sk2_pdl = 0;
void sk2_set_pdl(int64_t n) { g_sk2_pdl = (int)n; }
// NotPellew np2rr: routing + pre-expert norm in the NEXT fused pooler + router launch (one-shot; sk2_rr_take() reports)
static const __nv_bfloat16* g_rr_gpre = nullptr;
static float* g_rr_xpart = nullptr;
static const float* g_rr_bias = nullptr;
static const int* g_rr_ls = nullptr;
static int* g_rr_ids = nullptr;
static int* g_rr_lids = nullptr;
static float* g_rr_wts = nullptr;
static int g_rr_taken = 0;
void sk2_set_rr(int64_t gpre, int64_t xpart, int64_t bias, int64_t ls, int64_t ids, int64_t lids, int64_t wts) {
  g_rr_gpre = reinterpret_cast<const __nv_bfloat16*>(gpre); g_rr_xpart = reinterpret_cast<float*>(xpart);
  g_rr_bias = reinterpret_cast<const float*>(bias); g_rr_ls = reinterpret_cast<const int*>(ls);
  g_rr_ids = reinterpret_cast<int*>(ids); g_rr_lids = reinterpret_cast<int*>(lids); g_rr_wts = reinterpret_cast<float*>(wts);
}
int64_t sk2_rr_take() {
  const int64_t n = g_rr_taken;
  g_rr_taken = 0; g_rr_gpre = nullptr; g_rr_xpart = nullptr; g_rr_bias = nullptr; g_rr_ls = nullptr;
  g_rr_ids = nullptr; g_rr_lids = nullptr; g_rr_wts = nullptr;
  return n;
}
// NotPellew np2rr: top-8 of one token's 256 router logits in one warp (sc = sigmoid(logit / sqrt(32)), key sc + bias,
// largest key first, lowest expert id on ties = tl.argmax; np2g's code, unit-tested by lab/r2m_unit.py)
__device__ __forceinline__ unsigned np_rr_key(float v) {
  const unsigned u = __float_as_uint(v);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__device__ __forceinline__ void np_rr_topk(const float* __restrict__ logits, const float* __restrict__ bias, int ls, int t,
                                           int* __restrict__ ids, int* __restrict__ lids, float* __restrict__ wts) {
  const int lane = threadIdx.x & 31;
  float sc[8];
  unsigned k[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const float l = __ldcg(logits + (size_t)t * 256 + j * 32 + lane);
    sc[j] = 1.f / (1.f + __expf(-l * 0.1767766952966369f));
    k[j] = np_rr_key(sc[j] + __ldg(bias + j * 32 + lane));
  }
  int myid = 0;
  float myw = 0.f;
#pragma unroll 1
  for (int kk = 0; kk < 8; ++kk) {
    unsigned b = k[0];
    int jb = 0;
#pragma unroll
    for (int j = 1; j < 8; ++j) if (k[j] > b) { b = k[j]; jb = j; }
    const unsigned m = __reduce_max_sync(0xffffffffu, b);
    const unsigned e = __reduce_min_sync(0xffffffffu, b == m ? (unsigned)(jb * 32 + lane) : 0xffffu);
    float sv = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) if (j == jb) sv = sc[j];
    const float val = __shfl_sync(0xffffffffu, sv, (int)(e & 31u));
#pragma unroll
    for (int j = 0; j < 8; ++j) if ((unsigned)(j * 32 + lane) == e) k[j] = 0u;
    if (lane == kk) { myid = (int)e; myw = val; }
  }
  float ws = lane < 8 ? myw : 0.f;
#pragma unroll
  for (int o = 4; o; o >>= 1) ws += __shfl_xor_sync(0xffffffffu, ws, o);
  if (lane < 8) {
    const int lid = (myid - ls + 256) & 255;
    ids[t * 8 + lane] = myid;
    lids[t * 8 + lane] = lid < 32 ? lid : -1;
    wts[t * 8 + lane] = myw / (ws + 1e-15f);
  }
}
""")
sub("""           float* __restrict__ part, int* __restrict__ rcnt, int pdl) {""",
    """           float* __restrict__ part, int* __restrict__ rcnt, int pdl,
           const __nv_bfloat16* __restrict__ rr_gpre, float* __restrict__ rr_xpart, const float* __restrict__ rr_bias,
           const int* __restrict__ rr_ls, int* __restrict__ rr_ids, int* __restrict__ rr_lids, float* __restrict__ rr_wts) {""")
# routing by the CTA that finalized the last router tile (inside the FUSE block, after its tile's finalize)
sub("""    named_bar(1, NC);   // the ring (redr) is reused by the pooler epilogue below
  }""", """    named_bar(1, NC);   // the ring (redr) is reused by the pooler epilogue below
    if (rr_ids != nullptr) {   // NotPellew np2rr: the CTA that finalized the LAST of the 32 router tiles routes
      __shared__ int s_rtop;
      if (tid == 0) {
        int top = 0;
        if (s_rlast) {   // this CTA wrote tile rt's logits (all threads, then the barrier above): release them
          int old;
          asm volatile("atom.add.acq_rel.gpu.global.s32 %0, [%1], 1;" : "=r"(old) : "l"(rcnt + 32) : "memory");
          top = (old & 31) == 31;
        }
        s_rtop = top;
      }
      named_bar(1, NC);
      if (s_rtop) {
        const int ls = __ldg(rr_ls);
        for (int t = warp; t < M; t += NW) np_rr_topk(outr, rr_bias, ls, t, rr_ids, rr_lids, rr_wts);
      }
    }
  }""")
# pooler epilogue: x' and the per-(CTA, token) partial sums of squares
sub("""  constexpr int R4 = R / 4;
  for (int idx = tid; idx < R4 * M; idx += NC) {
    const int tt = idx / R4, row = (idx - tt * R4) * 4;""", """  constexpr int R4 = R / 4;
  constexpr bool NP_RR_OK = FUSE && sizeof(OutT) == 2 && R4 <= 32 && (32 % R4) == 0;
  if (NP_RR_OK && rr_gpre != nullptr) {
    if constexpr (NP_RR_OK) {
      // NotPellew np2rr (fused pooler): x' = bf16(bf16(v) * (1 + gpre)); the token's sum of bf16(v)^2 over this CTA's
      // R rows into its own slot rr_xpart[cta * 32 + token] (segment of R4 lanes; warp-uniform trip count)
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
          }
          const float2 fl = __bfloat1622float2(__floats2bfloat162_rn(v.x, v.y));
          const float2 fh = __bfloat1622float2(__floats2bfloat162_rn(v.z, v.w));
          ss = fl.x * fl.x + fl.y * fl.y + fh.x * fh.x + fh.y * fh.y;
          const int col = cta * R + row;
          const uint2 gq = __ldg(reinterpret_cast<const uint2*>(rr_gpre + col));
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
        if (ok && (lane & (R4 - 1)) == 0) rr_xpart[cta * 32 + tt] = ss;
      }
    }
  } else
  for (int idx = tid; idx < R4 * M; idx += NC) {
    const int tt = idx / R4, row = (idx - tt * R4) * 4;""")
sub("""    const int pdl = g_sk2_pdl;
    if (CL > 1 || pdl > 0) {""", """    const int pdl = g_sk2_pdl;
    // NotPellew np2rr: the routing / norm extras go to the next FUSED launch only (one-shot)
    const __nv_bfloat16* r0 = nullptr; float* r1 = nullptr; const float* r2 = nullptr; const int* r3 = nullptr;
    int* r4 = nullptr; int* r5 = nullptr; float* r6 = nullptr;
    if constexpr (FUSE) {
      if (g_rr_ids != nullptr && M <= 32) {
        r0 = g_rr_gpre; r1 = g_rr_xpart; r2 = g_rr_bias; r3 = g_rr_ls; r4 = g_rr_ids; r5 = g_rr_lids; r6 = g_rr_wts;
        g_rr_gpre = nullptr; g_rr_xpart = nullptr; g_rr_bias = nullptr; g_rr_ls = nullptr;
        g_rr_ids = nullptr; g_rr_lids = nullptr; g_rr_wts = nullptr;
        ++g_rr_taken;
      }
    }
    if (CL > 1 || pdl > 0) {""")
sub("""                                        wsr, outr, part, rcnt, pdl));""",
    """                                        wsr, outr, part, rcnt, pdl, r0, r1, r2, r3, r4, r5, r6));""")
sub("""                                                                               wsr, outr, part, rcnt, 0);""",
    """                                                                               wsr, outr, part, rcnt, 0, r0, r1, r2, r3, r4, r5, r6);""")
sub("""void sk2_set_pdl(int64_t n);
\"\"\"""", """void sk2_set_pdl(int64_t n);
void sk2_set_rr(int64_t gpre, int64_t xpart, int64_t bias, int64_t ls, int64_t ids, int64_t lids, int64_t wts);
int64_t sk2_rr_take();
\"\"\"""")
sub("""                'void sk2_set_pdl(int64_t) {}')""",
    """                'void sk2_set_pdl(int64_t) {}\\n'
                'void sk2_set_rr(int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t) {}\\n'
                'int64_t sk2_rr_take() { return 0; }')""")
sub('name=f"np2w_dl_okc_bf16proj_v86y4_{arch}"', 'name=f"np2rr_dl_okc_bf16proj_v86y4_{arch}"')
sub('''            functions=["skinny_tma_a", "gemm90", "wide", "sk2", "gq", "sk2f", "sk2_set_pdl"],''',
    '''            functions=["skinny_tma_a", "gemm90", "wide", "sk2", "gq", "sk2f", "sk2_set_pdl", "sk2_set_rr", "sk2_rr_take"],''')
sub('''        state["fused_cnt"] = torch.zeros(32, dtype=torch.int32, device=x.device)''',
    '''        state["fused_cnt"] = torch.zeros(33, dtype=torch.int32, device=x.device)   # NotPellew np2rr: [32] = all tiles''')

# ------------------------------------------------------------------------------------------------- MoE kernel
sub("""  unsigned long long* dbg;
};""", """  unsigned long long* dbg;
  const float* rr_xpart;   // NotPellew np2rr: [128 pooler CTAs][32] partial sums of bf16(pooled)^2 (null: off)
};""")
sub("""  short pos[EMAX];   // entry -> pair position, -1 if not local
};""", """  short pos[EMAX];   // entry -> pair position, -1 if not local
#if !OKC_WGS
  float frs[16];     // NotPellew np2rr: per-token pre-expert rstd (M <= 16)
#endif
};
#if OKC_WGS
#define NP_RR_RS(q) 1.f
#else
#define NP_RR_RS(q) (p.rr_xpart != nullptr ? reinterpret_cast<const Smem*>(smem_raw)->frs[reinterpret_cast<const Smem*>(smem_raw)->ent[(q)] >> 3] : 1.f)
#endif""")
sub("""  route(p, S);
""", """#if !OKC_WGS
  if (p.rr_xpart != nullptr) {   // NotPellew np2rr: rstd per token from the pooler's 128 per-CTA partials (fixed order)
    const int lw = tid >> 5, ll = tid & 31;
    for (int t = lw; t < p.M; t += NT / 32) {
      float v = 0.f;
#pragma unroll
      for (int i = 0; i < 4; ++i) v += __ldcg(p.rr_xpart + (ll + 32 * i) * 32 + t);
#pragma unroll
      for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
      if (ll == 0) S.frs[t] = rsqrtf(v * (1.f / 4096.f) + 1e-5f);
    }
  }
#endif
  route(p, S);
""")
sub("const float gt = s0 * gsc, up = s1 * gsc;",
    "const float gsr = gsc * NP_RR_RS(st + tk);   // NotPellew np2rr\n          const float gt = s0 * gsr, up = s1 * gsr;", 6)
sub("      float gt = r[h] * gsc, up = r[2 + h] * gsc;",
    "      const float gsr = gsc * NP_RR_RS(pstart + tk);   // NotPellew np2rr\n      float gt = r[h] * gsr, up = r[2 + h] * gsr;")
sub("const float gt = (h ? sm.y : sm.x) * gsc, up = (h ? sm.w : sm.z) * gsc;",
    "const float gsr = gsc * NP_RR_RS(st + tk);   // NotPellew np2rr\n          const float gt = (h ? sm.y : sm.x) * gsr, up = (h ? sm.w : sm.z) * gsr;")
sub("""static int g_okc_pdl = 0;  // launch with programmatic stream serialization (PDL); off unless okc_set_pdl(1)
""", """static int g_okc_pdl = 0;  // launch with programmatic stream serialization (PDL); off unless okc_set_pdl(1)
static const float* g_rr_xpart = nullptr;   // NotPellew np2rr: for the NEXT okc_run only (one-shot)
void okc_set_rr(int64_t xpart) { g_rr_xpart = reinterpret_cast<const float*>(xpart); }
""")
sub("""  p.M = (int)x.size(0); p.lo = (int)lo; p.nloc = (int)nloc;
""", """  p.M = (int)x.size(0); p.lo = (int)lo; p.nloc = (int)nloc;
  p.rr_xpart = g_rr_xpart;   // NotPellew np2rr (one-shot)
  g_rr_xpart = nullptr;
  TORCH_CHECK(p.rr_xpart == nullptr || p.M <= 16, "np2rr: M <= 16");
""")
sub("""void okc_set_coop(int64_t m);
\"\"\"
_MOE = None""", """void okc_set_coop(int64_t m);
void okc_set_rr(int64_t xpart);
\"\"\"
_MOE = None""")
sub('''            name=f"np2b_dl_okc_moe_w4a16_v216x_{tag}_sm{arch}",   # NotPellew h1 K4''',
    '''            name=f"np2rr_dl_okc_moe_w4a16_v216x_{tag}_sm{arch}",   # NotPellew h1 K4''')
sub('''            functions=["okc_run", "okc_set_pdl", "okc_set_coop"],   # NotPellew h1 K3''',
    '''            functions=["okc_run", "okc_set_pdl", "okc_set_coop", "okc_set_rr"],   # NotPellew h1 K3, np2rr''')

# ---------------------------------------------------------------------------------------------- Python wiring
sub('''def _after_attention(data, state, o_in, gate, T):''', '''NP_RR = True   # NotPellew np2rr: routing in the fused pooler + router kernel at T <= 16 (prepare's check may turn it off)


def _np_rr_use(state, T, v2):
    """NotPellew np2rr applies: T <= 16, the fused pooler + router (bfpf), the moe agent's non-WGS small builds, no
    gluev2, prepare's check passed."""
    if not NP_RR or v2 or T > 16 or not state.get("np_rr_ok") or state.get("bfp") is None or not state["ma_ok"]:
        return False
    mmp_ = state.get("mm_pick", {})
    if mmp_.get((T, "pr"), mmp_.get((_bucket(T), "pr"), False)) != "bfpf":
        return False
    moe_ = state["moe_pick"].get(T, state["moe_pick"].get(_bucket(T), "agent"))
    if moe_ == "marlin" and state["bank"] is None:
        moe_ = "agent"
    b_ = _np_moe_build_of(T)
    if moe_ != "agent" or b_ == "main" or (state["bank"] is not None and b_ in state.get("np_moe_bad", ())):
        return False
    defs_ = {"tiny": MOE_TINY_DEFINES, "tiny2": MOE_TINY2_DEFINES, "mid": MOE_MID_DEFINES}[b_]
    return "-DOKC_WGS=1" not in tuple(defs_) and MOE_HAS_PDL


def _np_rr_check(st):
    """NotPellew np2rr: _after_attention with RR off vs on (real weights, random o_in / stream) at T 1, 3, 8, 12, 16 and
    local_start 0 / 96: ids exact, out / s2 close, the fused path taken. RR off on any miss."""
    st["np_rr_ok"] = False
    if not NP_RR or st.get("bfp") is None or not st.get("ma_ok"):
        return
    dev = st["gate1"].device
    g = torch.Generator(device=dev).manual_seed(7717)
    worst, used = 0.0, []
    try:
        for T in (1, 3, 8, 12, 16):
            for ls in (0, 96):
                o_in = (torch.randn((T, 1024), generator=g, device=dev) * 0.5).to(torch.bfloat16)
                data = {"stream": torch.randn((T, HIDDEN), generator=g, device=dev) * 2.0,
                        "local_start": torch.tensor([ls], dtype=torch.int32, device=dev)}
                st["np_rr_ok"] = False
                ref = _after_attention(data, st, o_in, None, T)
                st["np_rr_ok"] = True
                st["np_rr_last"] = False
                new = _after_attention(data, st, o_in, None, T)
                torch.cuda.synchronize()
                if st["np_rr_last"]:
                    used.append(T)
                if not torch.equal(ref[2], new[2]):
                    nbad = int((ref[2] != new[2]).any(-1).sum())
                    print(f"[np2rr] RR check T={T} ls={ls}: ids differ on {nbad} tokens: RR off", flush=True)
                    st["np_rr_ok"] = False
                    return
                e1 = float((new[0].float() - ref[0].float()).norm() / ref[0].float().norm())
                e2 = float((new[1] - ref[1]).norm() / ref[1].norm())
                worst = max(worst, e1, e2)
                if not (e1 < 2e-2 and e2 < 5e-3):
                    print(f"[np2rr] RR check T={T} ls={ls}: rel out {e1:.2e}, s2 {e2:.2e}: RR off", flush=True)
                    st["np_rr_ok"] = False
                    return
        st["np_rr_ok"] = True
    except Exception as ex:  # noqa: BLE001
        st["np_rr_ok"] = False
        print("[np2rr] RR check failed, RR off:", repr(ex)[:200], flush=True)
        return
    print(f"[np2rr] RR on (routing in the fused pooler + router kernel), worst rel {worst:.1e}, fused at {sorted(set(used))}",
          flush=True)


def _after_attention(data, state, o_in, gate, T):''')
sub('''    # 4. pooler + router (BF16 hi + lo rows, FP32 accumulation), routing, pre-expert norm
    mmp = state.get("mm_pick", {})''', '''    # 4. pooler + router (BF16 hi + lo rows, FP32 accumulation), routing, pre-expert norm
    rr = _np_rr_use(state, T, v2)   # NotPellew np2rr: routing + norm inside the fused pooler + router kernel
    if rr:
        rr_ids = torch.empty((T, 8), device=dev, dtype=torch.int32)
        rr_lids = torch.empty((T, 8), device=dev, dtype=torch.int32)
        rr_wts = torch.empty((T, 8), **f32)
        rr_xpart = torch.empty((128 * 32,), **f32)   # [pooler CTA][token]: every slot t < T is written
    mmp = state.get("mm_pick", {})''')
sub('''        _bfp_pdl(T)
        P, S = bfp_fused_pooler_router(h, state["bfp"]), -1''', '''        _bfp_pdl(T)
        if rr:
            bfp__get_ext().sk2_set_rr(state["g_preexp"].data_ptr(), rr_xpart.data_ptr(), state["bias"].data_ptr(),
                                      data["local_start"].data_ptr(), rr_ids.data_ptr(), rr_lids.data_ptr(),
                                      rr_wts.data_ptr())
        P, S = bfp_fused_pooler_router(h, state["bfp"]), -1
        if rr and bfp__get_ext().sk2_rr_take() != 1:
            rr = False''')
sub('''    else:
        P, S = dense(h, state["pr"], T, state, "pr")
    ids = torch.empty((T, 8), device=dev, dtype=torch.int32)
    lids = torch.empty((T, 8), device=dev, dtype=torch.int32)
    wts = torch.empty((T, 8), **f32)''', '''    else:
        P, S = dense(h, state["pr"], T, state, "pr")
    rr = rr and S == -1
    ids = torch.empty((T, 8), device=dev, dtype=torch.int32)
    lids = torch.empty((T, 8), device=dev, dtype=torch.int32)
    wts = torch.empty((T, 8), **f32)
    if rr:   # NotPellew np2rr: the fused kernel wrote them
        ids, lids, wts = rr_ids, rr_lids, rr_wts''')
sub('''    xm = torch.empty((T, D_EXPERT), device=dev, dtype=torch.bfloat16)
    if S == -1:  # pooler and router came from the bf16_proj kernels as two separate tensors''', '''    xm = torch.empty((T, D_EXPERT), device=dev, dtype=torch.bfloat16)
    rr = rr and use_ma
    state["np_rr_last"] = rr
    if rr:   # NotPellew np2rr: x' = pooled * (1 + norm weight) from the fused kernel; routing written there too
        xm = P[0]
    elif S == -1:  # pooler and router came from the bf16_proj kernels as two separate tensors''')
sub('''        for m0 in range(0, T, _MA_MMAX):      # (their scratch is sized for MMAX: T > 384 would overrun it)
            m1 = min(T, m0 + _MA_MMAX)
            ext.okc_run(''', '''        for m0 in range(0, T, _MA_MMAX):      # (their scratch is sized for MMAX: T > 384 would overrun it)
            m1 = min(T, m0 + _MA_MMAX)
            if rr:   # NotPellew np2rr (T <= 16: one launch)
                ext.okc_set_rr(rr_xpart.data_ptr())
            ext.okc_run(''')
sub('''    if not NP_TUNE:
        _np_warm(st)        # NotPellew h1b B1''', '''    if _np_left(NP_CHECK_S) > 0:
        _np_rr_check(st)    # NotPellew np2rr
        _np_ph("np2rr RR check")
    if not NP_TUNE:
        _np_warm(st)        # NotPellew h1b B1''')
sub("# Changes by team NotPellew (", "# Changes by team NotPellew (cand_vj_np2rr = cand_vj_np2w + RR: _route_split removed at T <= 16, rebase/make_np2rr.py;\n# ", 1)
if "v2a" in sys.argv[1:]:
    # v2a (orchestrator 20:10 UTC): token-major partial sums [token][cta] (the MoE reads 4 contiguous lines per token,
    # not 128 strided ones), the pre-expert norm weights in shared memory from kernel entry (before the PDL wait), the
    # router bias prefetched into L2 at entry (the top-8 CTA's bias loads hit L2)
    OUT = HERE / "cand_vj_np2rr2a.py"
    sub("        if (ok && (lane & (R4 - 1)) == 0) rr_xpart[cta * 32 + tt] = ss;",
        "        if (ok && (lane & (R4 - 1)) == 0) rr_xpart[tt * 128 + cta] = ss;   // NotPellew np2rr v2a: [token][cta]")
    sub("          const uint2 gq = __ldg(reinterpret_cast<const uint2*>(rr_gpre + col));\n"
        "          const float2 g01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gq.x));\n"
        "          const float2 g23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gq.y));\n"
        "          __nv_bfloat162 lo = __floats2bfloat162_rn(fl.x * (1.f + g01.x), fl.y * (1.f + g01.y));\n"
        "          __nv_bfloat162 hi = __floats2bfloat162_rn(fh.x * (1.f + g23.x), fh.y * (1.f + g23.y));",
        "          __nv_bfloat162 lo = __floats2bfloat162_rn(fl.x * np_rr_g[row], fl.y * np_rr_g[row + 1]);   // (v2a: smem)\n"
        "          __nv_bfloat162 hi = __floats2bfloat162_rn(fh.x * np_rr_g[row + 2], fh.y * np_rr_g[row + 3]);")
    sub("  const int P = (CL == 1 && pdl > 0) ? min(pdl, min(NSTAGE, nst)) : 1;\n",
        "  const int P = (CL == 1 && pdl > 0) ? min(pdl, min(NSTAGE, nst)) : 1;\n"
        "  // NotPellew np2rr v2a: weights only (no producer dependency), before the PDL wait: this CTA's 32 pre-expert norm\n"
        "  // weights (1 + w) into shared memory for the pooler epilogue; CTA 0 prefetches the router bias for the top-8 CTA\n"
        "  __shared__ float np_rr_g[FUSE ? 32 : 1];   // (non-fused instances: 4 B, their rings are sized to the opt-in)\n"
        "  if constexpr (FUSE && R == 32) {\n"
        "    if (rr_gpre != nullptr && tid < 32) np_rr_g[tid] = 1.f + __bfloat162float(rr_gpre[cta * 32 + tid]);\n"
        "    if (rr_bias != nullptr && blockIdx.x == 0 && tid < 8)\n"
        "      asm volatile(\"prefetch.global.L2 [%0];\" :: \"l\"(rr_bias + tid * 32));\n"
        "  }\n")
    sub("      for (int i = 0; i < 4; ++i) v += __ldcg(p.rr_xpart + (ll + 32 * i) * 32 + t);",
        "      for (int i = 0; i < 4; ++i) v += __ldcg(p.rr_xpart + t * 128 + ll + 32 * i);   // (v2a: [token][cta])")
    sub("        rr_xpart = torch.empty((128 * 32,), **f32)   # [pooler CTA][token]: every slot t < T is written",
        "        rr_xpart = torch.empty((32 * 128,), **f32)   # [token][pooler CTA] (v2a): every slot t < T is written")
    sub('name=f"np2rr_dl_okc_bf16proj_v86y4_{arch}"', 'name=f"np2rra_dl_okc_bf16proj_v86y4_{arch}"')
    sub('name=f"np2rr_dl_okc_moe_w4a16_v216x_{tag}_sm{arch}"', 'name=f"np2rra_dl_okc_moe_w4a16_v216x_{tag}_sm{arch}"')
    sub("# Changes by team NotPellew (cand_vj_np2rr = ", "# Changes by team NotPellew (cand_vj_np2rr2a = np2rr v2a (make_np2rr.py v2a); cand_vj_np2rr = ", 1)
OUT.write_text(s)
print(f"wrote {OUT} {len(s.encode())} bytes md5 {hashlib.md5(s.encode()).hexdigest()}")
