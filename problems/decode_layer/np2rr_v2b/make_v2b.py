"""Generate cand_v2b.py = the decode freeze base gemm_largeT/cand_gld_hw2.py (408fee1e, read only, md5-checked)
+ np2rr v1 + v2a (rebase/make_np2rr.py's own edit list, executed against this base: _route_split removed at T <= 16, top-8
in the fused pooler + router kernel, pre-expert norm partials [token][cta], norm weights in smem, bias prefetch)
+ v2b (this file):
  B1 router stages FIRST in the fused sk2f launch (logical stage order: the 4 router stages, then the 16 pooler stages; the
     producer, the PDL prologue and the escape warps follow the same order), so the router tile is finalized early;
  B2 the router piece's k-warp reduction goes through a dedicated 4 KB shared buffer (the ring is busy with pooler stages);
  B3 two dedicated routing warps (fused 8 / 16-token instances: +64 threads; the 32-token one keeps consumer routing): they wait on named barrier 2 for the consumers'
     verdict (this CTA finalized the last of the 32 router tiles) and run the exact top-8 (np2g's warp redux code, as
     v1 / v2a; bias loaded once, the next token's logits prefetched) while the consumers keep streaming the pooler;
  P4 the MoE's pre-expert rstd loop (np2rr Problem 4, np2rr_p4/HANDOFF.md §4): the FAST1 weight-issue warp takes no
     token and every warp issues all its tokens' loads before reducing (same summation order: bitwise identical).
Math: the router accumulators, the 4-quarter / per-warp summation orders and the top-8 are unchanged from v2a.
Extension names np2rrb_ (bf16_proj, MoE). usage: python3 problems/decode_layer/np2rr_v2b/make_v2b.py
"""
import hashlib
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
LAYER = HERE.parent
BASE = LAYER / "gemm_largeT" / "cand_gld_hw2.py"
BASE_MD5 = "408fee1e6601cb22bc88bd3b5d62887c"
VAR = sys.argv[1] if len(sys.argv) > 1 else "v2b"   # v2b | v2b8 (routing in sk2f at T <= 8 only) | w4 (4 routing warps)
assert VAR in ("v2b", "v2b8", "w4"), VAR
OUT = HERE / {"v2b": "cand_v2b.py", "v2b8": "cand_v2b8.py", "w4": "cand_v2bw4.py"}[VAR]

# ---- np2rr v1 + v2a, from make_np2rr.py itself (single source of truth), retargeted to the gld_hw2 base
src = (LAYER / "rebase" / "make_np2rr.py").read_text()
for old, new in (('s = (HERE / "cand_vj_np2w.py").read_text()', "s = BASE_TEXT"),
                 ("if hashlib.md5(s.encode()).hexdigest() != NP2W_MD5:", "if hashlib.md5(s.encode()).hexdigest() != BASE_MD5:"),
                 ('if "v2a" in sys.argv[1:]:', "if True:   # (make_v2b: v2a always)")):
    assert src.count(old) == 1, old
    src = src.replace(old, new)
tail = src.rindex("OUT.write_text(s)")
src = src[:tail]
ns = {"__file__": str(LAYER / "rebase" / "make_np2rr.py"), "BASE_TEXT": BASE.read_text(), "BASE_MD5": BASE_MD5,
      "__name__": "make_np2rr_lib"}
exec(compile(src, "make_np2rr.py", "exec"), ns)
s = ns["s"]


def sub(old, new, count=1):
    global s
    c = s.count(old)
    if c != count:
        sys.exit(f"{c}x (want {count}): {old[:120]!r}")
    s = s.replace(old, new)


# ---------------------------------------------------------------------------------------------- sk2f: B1 / B2 / B3
sub("""__device__ __forceinline__ void np_rr_topk(""", """#define NP_RRW 2   // NotPellew np2rr v2b: routing warps per fused CTA
__device__ __forceinline__ void np_rr_topk(""")
# B3: the warp loop (exact math of np_rr_topk; bias once, next token's logits prefetched)
sub("""  float ws = lane < 8 ? myw : 0.f;
#pragma unroll
  for (int o = 4; o; o >>= 1) ws += __shfl_xor_sync(0xffffffffu, ws, o);
  if (lane < 8) {
    const int lid = (myid - ls + 256) & 255;
    ids[t * 8 + lane] = myid;
    lids[t * 8 + lane] = lid < 32 ? lid : -1;
    wts[t * 8 + lane] = myw / (ws + 1e-15f);
  }
}
""", """  float ws = lane < 8 ? myw : 0.f;
#pragma unroll
  for (int o = 4; o; o >>= 1) ws += __shfl_xor_sync(0xffffffffu, ws, o);
  if (lane < 8) {
    const int lid = (myid - ls + 256) & 255;
    ids[t * 8 + lane] = myid;
    lids[t * 8 + lane] = lid < 32 ? lid : -1;
    wts[t * 8 + lane] = myw / (ws + 1e-15f);
  }
}
// NotPellew np2rr v2b: one routing warp, tokens t0, t0 + dt, ...: np_rr_topk's exact selection (same keys, same rounds,
// same ties: largest key, then the lowest expert id), the router bias loaded once and the next token's logits in flight
// while the current token is selected
__device__ __forceinline__ void np_rr_route_warp(const float* __restrict__ logits, const float* __restrict__ bias, int ls,
                                                 int M, int t0, int dt, int* __restrict__ ids, int* __restrict__ lids,
                                                 float* __restrict__ wts) {
  const int lane = threadIdx.x & 31;
  float bj[8], cur[8], nxt[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) { bj[j] = __ldg(bias + j * 32 + lane); cur[j] = 0.f; nxt[j] = 0.f; }
  if (t0 < M) {
#pragma unroll
    for (int j = 0; j < 8; ++j) cur[j] = __ldcg(logits + (size_t)t0 * 256 + j * 32 + lane);
  }
#pragma unroll 1
  for (int t = t0; t < M; t += dt) {
    if (t + dt < M) {
#pragma unroll
      for (int j = 0; j < 8; ++j) nxt[j] = __ldcg(logits + (size_t)(t + dt) * 256 + j * 32 + lane);
    }
    float sc[8];
    unsigned k[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      sc[j] = 1.f / (1.f + __expf(-cur[j] * 0.1767766952966369f));
      k[j] = np_rr_key(sc[j] + bj[j]);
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
#pragma unroll
    for (int j = 0; j < 8; ++j) cur[j] = nxt[j];
  }
}
""")
sub("__global__ void __launch_bounds__((NWR * WSK + 1 + (COMP ? (NSTAGE >= 4 ? 4 : NSTAGE) : 1)) * 32, 1)",
    "__global__ void __launch_bounds__((NWR * WSK + 1 + (COMP ? (NSTAGE >= 4 ? 4 : NSTAGE) : 1)) * 32 + ((FUSE && MT == 1) ? NP_RRW * 32 : 0), 1)")
# B1: the PDL prologue's stages are the first LOGICAL stages (router stages when fused), never past the 4 router stages
sub("  const int P = (CL == 1 && pdl > 0) ? min(pdl, min(NSTAGE, nst)) : 1;\n",
    "  const int P = (CL == 1 && pdl > 0) ? min(pdl, min(NSTAGE, FUSE ? NSTR : nst)) : 1;   // (v2b: router stages first)\n")
sub("""  __shared__ float np_rr_g[FUSE ? 32 : 1];   // (non-fused instances: 4 B, their rings are sized to the opt-in)""",
    """  __shared__ float np_rr_g[FUSE ? 32 : 1];   // (non-fused instances: 4 B, their rings are sized to the opt-in)
  __shared__ int np_rtop;   // NotPellew np2rr v2b: this CTA finalized the last router tile (read by the routing warps)""")
sub("""    for (int st = 0; st < P; ++st) {
      mbar_expect_tx(full0 + 8 * st, ((dgv & 4) ? 0 : XBYr) + WBY);
      bulk_g2s(sbase + st * SST + XBY, wsrc + (size_t)(gs0 + st) * wstride, WBY, full0 + 8 * st);
    }
    if (pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    if (!(dgv & 4))
      for (int st = 0; st < P; ++st) tma_load_3d(sbase + st * SST, &xmap, full0 + 8 * st, 0, 0, (gs0 + st) * UPS);""",
    """    for (int st = 0; st < P; ++st) {
      if constexpr (FUSE) {   // NotPellew np2rr v2b: the router stages come first (router stage rq * 4 + st of tile rt)
        mbar_expect_tx(full0 + 8 * st, XBYr + WBYR);
        bulk_g2s(sbase + st * SST + XBY, wsr + (size_t)(rq * NSTR + st) * (32 * WBYR), WBYR, full0 + 8 * st);
      } else {
        mbar_expect_tx(full0 + 8 * st, ((dgv & 4) ? 0 : XBYr) + WBY);
        bulk_g2s(sbase + st * SST + XBY, wsrc + (size_t)(gs0 + st) * wstride, WBY, full0 + 8 * st);
      }
    }
    if (pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    if (FUSE || !(dgv & 4))
      for (int st = 0; st < P; ++st)
        tma_load_3d(sbase + st * SST, &xmap, full0 + 8 * st, 0, 0, FUSE ? (rq * NSTR + st) * UPS : (gs0 + st) * UPS);""")
sub("""        if (!FUSE || st < nst) {
          mbar_expect_tx(full0 + 8 * slot, ((dgv & 4) ? 0 : XBYr) + WBY);
          bulk_g2s(s0 + XBY, wsrc + (size_t)(gs0 + st) * wstride, WBY, full0 + 8 * slot);
          if (!(dgv & 4)) tma_load_3d(s0, &xmap, full0 + 8 * slot, 0, 0, (gs0 + st) * UPS);
        } else {   // router piece: global router stage rq * 4 + j of tile rt
          const int gsr = rq * NSTR + (st - nst);""",
    """        if (!FUSE || st >= NSTR) {   // (v2b: logical stage st = pooler stage st - NSTR when fused)
          const int ps = FUSE ? st - NSTR : st;
          mbar_expect_tx(full0 + 8 * slot, ((dgv & 4) ? 0 : XBYr) + WBY);
          bulk_g2s(s0 + XBY, wsrc + (size_t)(gs0 + ps) * wstride, WBY, full0 + 8 * slot);
          if (!(dgv & 4)) tma_load_3d(s0, &xmap, full0 + 8 * slot, 0, 0, (gs0 + ps) * UPS);
        } else {   // router piece first (v2b): global router stage rq * 4 + st of tile rt
          const int gsr = rq * NSTR + st;""")
# escape warps: same logical order (router stages first: hand back only; pooler stages by their pooler index)
sub("""        if (FUSE && st >= nst) {   // router stages: nothing to correct, only the slot hand-back (in order, as below)""",
    """        if (FUSE && st < NSTR) {   // router stages (first, v2b): nothing to correct, only the slot hand-back (in order)""")
sub("""        const int kbeg = (gs0 + st) * KST, kend = kbeg + KST;""",
    """        const int ps = FUSE ? st - NSTR : st;   // (v2b: pooler stage of logical stage st)
        const int kbeg = (gs0 + ps) * KST, kend = kbeg + KST;""")
sub("""        if ((st % NESC) != ew) {   // another warp's stage: skip its escapes, hand the slot back""",
    """        if ((ps % NESC) != ew) {   // another warp's stage: skip its escapes, hand the slot back""")
# B3: the routing warps (before the escape-warp branch: their indices are NW + 1 + NESC ..)
sub("""  if (warp >= NW + 1) {
    // NESC escape warps take turns on the stages""", """  if constexpr (FUSE && MT == 1) {   // (32-token instances: no routing warps, their registers are full)
    if (warp >= NW + 1 + NESC) {   // NotPellew np2rr v2b: NP_RRW routing warps, off the consumers' path
      asm volatile("bar.sync 2, %0;" :: "n"(NC + NP_RRW * 32) : "memory");   // the consumers' verdict (np_rtop)
      if (np_rtop) np_rr_route_warp(outr, rr_bias, __ldg(rr_ls), M, warp - (NW + 1 + NESC), NP_RRW, rr_ids, rr_lids, rr_wts);
      return;
    }
  }
  if (warp >= NW + 1) {
    // NESC escape warps take turns on the stages""")
# consumers: the old tail router block is cut out ...
a = s.index("""  if constexpr (FUSE) {
    // router piece: 8 rows (one tile) over 4 stages of 8 units; hi and lo BF16 tiles into two FP32 accumulators""")
b = s.index("""  if (trace && lane == 0) tr[1 + warp] = gtime();   // per consumer warp: main loop done""")
old_block = s[a:b]
assert old_block.count("np_rr_topk(outr, rr_bias, ls, t, rr_ids, rr_lids, rr_wts)") == 1
s = s[:a] + s[b:]
# ... and rebuilt before the pooler loop (router stages are logical stages 0..3)
new_block = old_block
for o, n in (("    // router piece: 8 rows (one tile) over 4 stages of 8 units; hi and lo BF16 tiles into two FP32 accumulators",
              "    // NotPellew np2rr v2b: the router piece FIRST (8 rows = one tile, over 4 stages of 8 units; hi and lo BF16 tiles\n"
              "    // into two FP32 accumulators): its logits and the routing are done early, not on this CTA's tail"),
             ("    for (int st = nst; st < nstt; ++st) {", "    for (int st = 0; st < NSTR; ++st) {"),
             ("""    // k-warp reduction of the 8 x TOKS piece through the (now idle) ring: redr[wk][tok][8]
    if constexpr (COMP) mbar_wait(cbar, 0);   // the escape warps are done with the ring too
    named_bar(1, NC);
    float* redr = reinterpret_cast<float*>(gbase);""",
              """    // k-warp reduction of the 8 x TOKS piece through a dedicated buffer (v2b: the ring holds pooler stages now)
    __shared__ __align__(16) float np_redr[WSK * TOKS * 8];
    float* redr = np_redr;"""),
             ("""    named_bar(1, NC);   // the ring (redr) is reused by the pooler epilogue below
""", """    named_bar(1, NC);
"""),
             ("""      named_bar(1, NC);
      if (s_rtop) {
        const int ls = __ldg(rr_ls);
        for (int t = warp; t < M; t += NW) np_rr_topk(outr, rr_bias, ls, t, rr_ids, rr_lids, rr_wts);
      }
    }
  }""", """      if (tid == 0) np_rtop = s_rtop;
    } else if (tid == 0) {
      np_rtop = 0;
    }
    if constexpr (MT == 1) {
      // hand the verdict to the routing warps without waiting for them (bar.arrive: the consumers go on streaming)
      asm volatile("bar.arrive 2, %0;" :: "n"(NC + NP_RRW * 32) : "memory");
    } else {   // 32-token instances (never on the np2rr path, T <= 16): no routing warps, the consumers route (v1 / v2a)
      named_bar(1, NC);
      if (rr_ids != nullptr && np_rtop) {
        const int ls = __ldg(rr_ls);
        for (int t = warp; t < M; t += NW) np_rr_topk(outr, rr_bias, ls, t, rr_ids, rr_lids, rr_wts);
      }
    }
  }""")):
    assert new_block.count(o) == 1, o[:80]
    new_block = new_block.replace(o, n)
sub("""  for (int st = 0; st < nst; ++st) {
    const int slot = st % NSTAGE;
    mbar_wait(full0 + 8 * slot, (st / NSTAGE) & 1);
    if (trace && warp == 0 && lane == 0) tr[16 + 3 * st + 1] = gtime();""", new_block + """  for (int st = FUSE ? NSTR : 0; st < nstt; ++st) {   // (v2b: logical stages; the pooler's when fused)
    const int slot = st % NSTAGE;
    mbar_wait(full0 + 8 * slot, (st / NSTAGE) & 1);
    if (trace && warp == 0 && lane == 0) tr[16 + 3 * st + 1] = gtime();""")
sub("      lc.blockDim = dim3((NW + 1 + NESC) * 32);", "      lc.blockDim = dim3((NW + 1 + NESC) * 32 + ((FUSE && MT == 1) ? NP_RRW * 32 : 0));   // (v2b: + routing warps)")
sub("      kern<<<N / R, (NW + 1 + NESC) * 32, smem,", "      kern<<<N / R, (NW + 1 + NESC) * 32 + ((FUSE && MT == 1) ? NP_RRW * 32 : 0), smem,")

# ------------------------------------------------------------------------------------------------------- MoE: P4
sub("""  if (p.rr_xpart != nullptr) {   // NotPellew np2rr: rstd per token from the pooler's 128 per-CTA partials (fixed order)
    const int lw = tid >> 5, ll = tid & 31;
    for (int t = lw; t < p.M; t += NT / 32) {
      float v = 0.f;
#pragma unroll
      for (int i = 0; i < 4; ++i) v += __ldcg(p.rr_xpart + t * 128 + ll + 32 * i);   // (v2a: [token][cta])
#pragma unroll
      for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
      if (ll == 0) S.frs[t] = rsqrtf(v * (1.f / 4096.f) + 1e-5f);
    }
  }""", """  if (p.rr_xpart != nullptr) {   // NotPellew np2rr: rstd per token from the pooler's 128 per-CTA partials (fixed order)
    // v2b (np2rr Problem 4, job 0530): the FAST1 weight-issue warp takes no token (it would reach route()'s first barrier
    // one or two L2 round trips late), and each warp issues all its tokens' loads before reducing (one round trip);
    // the summation order per token is unchanged (loads i = 0..3, then the butterfly)
    constexpr int RW = (FAST1_ON && NW > 1) ? NW - 1 : NW;
    constexpr int TPW = (16 + RW - 1) / RW;   // M <= 16 on this path
    const int lw = tid >> 5, ll = tid & 31;
    if (lw < RW) {
      float v[TPW];
#pragma unroll
      for (int k = 0; k < TPW; ++k) {
        const int t = lw + k * RW;
        v[k] = 0.f;
        if (t < p.M) {
#pragma unroll
          for (int i = 0; i < 4; ++i) v[k] += __ldcg(p.rr_xpart + t * 128 + ll + 32 * i);   // ([token][cta])
        }
      }
#pragma unroll
      for (int k = 0; k < TPW; ++k) {
        const int t = lw + k * RW;
#pragma unroll
        for (int o = 16; o; o >>= 1) v[k] += __shfl_xor_sync(0xffffffffu, v[k], o);
        if (ll == 0 && t < p.M) S.frs[t] = rsqrtf(v[k] * (1.f / 4096.f) + 1e-5f);
      }
    }
  }""")

# ------------------------------------------------------------------------------------------------- names, header
sub('name=f"np2rra_dl_okc_bf16proj_v86y4_{arch}"', 'name=f"np2rrb_dl_okc_bf16proj_v86y4_{arch}"')
sub('name=f"np2rra_dl_okc_moe_w4a16_v216x_{tag}_sm{arch}"', 'name=f"np2rrb_dl_okc_moe_w4a16_v216x_{tag}_sm{arch}"')
sub("# Changes by team NotPellew (cand_vj_np2rr2a = ", "# Changes by team NotPellew (np2rr v2b on gld_hw2 = np2rr v2a + router stages first + 2 routing warps in the "
    "fused pooler / router kernel + the MoE rstd fix (problems/decode_layer/np2rr_v2b/make_v2b.py); cand_vj_np2rr2a = ", 1)
# ---------------------------------------------------------------------------------- variants (job 0562 follow-ups)
if VAR == "v2b8":   # 0562: T 1 / 8 REAL WIN, T 16 REAL LOSS (sk2f tail): keep _route_split at T 9..16
    sub("""    if not NP_RR or v2 or T > 16 or not state.get("np_rr_ok")""",
        """    if not NP_RR or v2 or T > NP_RR_MAXT or not state.get("np_rr_ok")""")
    sub("""NP_RR = True   # NotPellew np2rr: routing in the fused pooler + router kernel at T <= 16 (prepare's check may turn it off)""",
        """NP_RR = True   # NotPellew np2rr: routing in the fused pooler + router kernel at T <= 16 (prepare's check may turn it off)
NP_RR_MAXT = 8   # NotPellew np2rr v2b8: only up to 8 tokens (job 0562: T 16 REAL LOSS from the sk2f routing tail)""")
if VAR == "w4":     # 4 routing warps: 4 tokens per warp at T 16 (8 warps spilled in the 16-token instance: 96-reg cap)
    sub("#define NP_RRW 2   // NotPellew np2rr v2b: routing warps per fused CTA",
        "#define NP_RRW 4   // NotPellew np2rr v2b (w4): routing warps per fused CTA")
    sub('name=f"np2rrb_dl_okc_bf16proj_v86y4_{arch}"', 'name=f"np2rrw_dl_okc_bf16proj_v86y4_{arch}"')
    sub('name=f"np2rrb_dl_okc_moe_w4a16_v216x_{tag}_sm{arch}"', 'name=f"np2rrw_dl_okc_moe_w4a16_v216x_{tag}_sm{arch}"')
OUT.write_text(s)
print(f"wrote {OUT} {len(s.encode())} bytes md5 {hashlib.md5(s.encode()).hexdigest()}")
