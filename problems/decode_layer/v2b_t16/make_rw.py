"""Item A (v2bw4's T <= 16 remainder): cand_rw_<base>.py = an O1 decode file (o1_nobarrier/cand_o1c.py 8021de4b or
cand_o1b.py ae66a636, read only, md5-checked) with the fused kernel's ROUTER EPILOGUE moved from the consumers to the
routing warps (16- / 8-token instances, MT == 1; the 32-token instance is unchanged).

Measured motivation: router-first ordering alone costs ~+1.8 us of pr at T16 even with routing off (0565: v2b8 18.0 vs
16.2 us), and v2bw4's pr is 19.5 vs 16.3 us at T16. In v2bw4 / o1 the consumers, right after their 4 router stages and
before the pooler stream, do: (o1) a named-barrier wait for k1 / k2, the k-warp reduction, the quarter partial store, a
release atomic with its L2 round trip, the last-quarter L2 sum into the logits, the second-level acq_rel atomic, and
four CTA barriers.
Edits (tagged "NotPellew rw"):
  R1 consumers (MT == 1): write their raw per-warp router partials (both rows g / g + 8 of every thread, no O1 combine)
     to the dedicated buffer, bar.arrive 5, and go straight to the pooler stages; the O1 k1 / k2 hand-off (named barrier
     4) moves to the start of the pooler epilogue, by when the routing warps have long arrived.
  R2 routing warps (128 threads = the 16 x 8 piece): after the O1 scalars / s1 (unchanged), bar.sync 5; element i =
     (token, row): the k-warp sum (O1: k1 * rows g + k2 * rows g + 8, combined after the k-warp sum), the quarter
     partial store, a routing-warp barrier, the release atomic, the last-quarter sum into the logits, the second-level
     atomic, then the routing (top CTA) exactly as before. Same atomics, same quarter order (deterministic), same top-8.
  The barrier verdict handshake (named barrier 2) is gone: the routing warps decide np_rtop themselves.
Extension name rw<b|c>_ (bf16_proj only). usage: python3 problems/decode_layer/v2b_t16/make_rw.py o1c|o1b
"""
import hashlib
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
O1 = HERE.parent / "o1_nobarrier"
VAR = sys.argv[1] if len(sys.argv) > 1 else "o1c"
T8 = "--t8" in sys.argv[2:]   # rw8: the routing-warp router epilogue only at M <= 8 (0586/0587: rw +2.5 us of pr at T16)
BASES = {"o1c": ("cand_o1c.py", "8021de4b30c82d1df892c9b61354fbb2", "o1nd_", "rwc_"),
         "o1b": ("cand_o1b.py", "ae66a636cf3c5abed14af209fda86cb8", "o1nc_", "rwb_")}
fn, md5, pre_old, pre_new = BASES[VAR]
s = (O1 / fn).read_text()
if hashlib.md5(s.encode()).hexdigest() != md5:
    sys.exit(f"{fn} is not the base this generator was written for")
OUT = HERE / (f"cand_rw8_{VAR}.py" if T8 else f"cand_rw_{VAR}.py")
if T8:
    pre_new = pre_new.replace("rw", "rw8")


def sub(old, new, count=1):
    global s
    c = s.count(old)
    if c != count:
        sys.exit(f"{c}x (want {count}): {old[:140]!r}")
    s = s.replace(old, new)


# ---------------------------------------------------------------------------------- shared state for the routing warps
sub("""  __shared__ float np_o1k[3][8];""", """  __shared__ float np_o1k[3][8];
  __shared__ int np_rlast;                              // NotPellew rw: this CTA's router quarter was the tile's last""")
# np_redr moves to kernel scope (the routing warps read it)
sub("""    // k-warp reduction of the 8 x TOKS piece through a dedicated buffer (v2b: the ring holds pooler stages now)
    __shared__ __align__(16) float np_redr[WSK * TOKS * 8];
    float* redr = np_redr;""", """    // k-warp reduction of the 8 x TOKS piece through a dedicated buffer (v2b: the ring holds pooler stages now)
    float* redr = np_redr;""")
sub("""  __shared__ int np_rtop;   // NotPellew np2rr v2b: this CTA finalized the last router tile (read by the routing warps)""",
    """  __shared__ int np_rtop;   // NotPellew np2rr v2b: this CTA finalized the last router tile (read by the routing warps)
  __shared__ __align__(16) float np_redr[FUSE ? WSK * TOKS * 8 : 1];   // NotPellew rw: (kernel scope) router partials""")

# ---------------------------------------------------------------------------------- R2: routing warps
sub("""      asm volatile("bar.sync 2, %0;" :: "n"(NC + NP_RRW * 32) : "memory");   // the consumers' verdict (np_rtop)
      if (np_rtop) np_rr_route_warp(outr, rr_bias, __ldg(rr_ls), M, warp - (NW + 1 + NESC), NP_RRW, rr_ids, rr_lids, rr_wts);
      return;""", """      // NotPellew rw: the router epilogue, off the consumers' path (they arrived on 5 after their 4 router stages)
      static_assert(TOKS * 8 == NP_RRW * 32, "rw: one router element per routing thread");
@@RW8_RT_OPEN@@
      const int ri = tid - (NW + 1 + NESC) * 32;   // 0..127 = (token, row) of this CTA's 16 x 8 piece
      asm volatile("bar.sync 5, %0;" :: "n"(NC + NP_RRW * 32) : "memory");
      {
        const int tok = ri >> 3, row = ri & 7;
        float v = 0.f;
        if (o1f) {   // O1: token tok's logit partial = k1 * (s-part row tok) + k2 * (a-part row tok + 8), each k-warp summed
          if (tok < 8) {
            float vs = 0.f, va = 0.f;
#pragma unroll
            for (int w = 0; w < WSK; ++w) {
              vs += np_redr[(w * TOKS + tok) * 8 + row];
              va += np_redr[(w * TOKS + tok + 8) * 8 + row];
            }
            v = np_o1k[0][tok] * vs + np_o1k[1][tok] * va;
          }
        } else {
#pragma unroll
          for (int w = 0; w < WSK; ++w) v += np_redr[(w * TOKS + tok) * 8 + row];
        }
        __stcg(part + ((size_t)rt * 4 + rq) * 32 * 8 + ri, v);   // this CTA's quarter-K partial
      }
      asm volatile("bar.sync 3, %0;" :: "n"(NP_RRW * 32) : "memory");   // every partial stored (CTA order) before the release
      if (ri == 0) {
        int old;
        asm volatile("atom.add.release.gpu.global.s32 %0, [%1], 1;" : "=r"(old) : "l"(rcnt + rt) : "memory");
        np_rlast = (old & 3) == 3;
        if (np_rlast) asm volatile("fence.acq_rel.gpu;" ::: "memory");
      }
      asm volatile("bar.sync 3, %0;" :: "n"(NP_RRW * 32) : "memory");
      if (np_rlast) {   // the last of the tile's 4 quarters: add them in quarter order, write the router output
        const float* pr = part + (size_t)rt * 4 * 32 * 8;
        for (int i = ri; i < M * 8; i += NP_RRW * 32) {
          const float v = __ldcg(pr + i) + __ldcg(pr + 256 + i) + __ldcg(pr + 512 + i) + __ldcg(pr + 768 + i);
          outr[(size_t)(i >> 3) * 256 + rt * 8 + (i & 7)] = v;
        }
      }
      asm volatile("bar.sync 3, %0;" :: "n"(NP_RRW * 32) : "memory");   // tile rt's logits written (all routing threads)
      if (ri == 0) {
        int top = 0;
        if (rr_ids != nullptr && np_rlast) {   // release them; the CTA that finalized the LAST of the 32 tiles routes
          int old;
          asm volatile("atom.add.acq_rel.gpu.global.s32 %0, [%1], 1;" : "=r"(old) : "l"(rcnt + 32) : "memory");
          top = (old & 31) == 31;
        }
        np_rtop = top;
      }
      asm volatile("bar.sync 3, %0;" :: "n"(NP_RRW * 32) : "memory");
      if (np_rtop) np_rr_route_warp(outr, rr_bias, __ldg(rr_ls), M, warp - (NW + 1 + NESC), NP_RRW, rr_ids, rr_lids, rr_wts);
@@RW8_RT_CLOSE@@
      return;""")

# ---------------------------------------------------------------------------------- R1: consumers (MT == 1)
sub("""    if constexpr (MT == 1) {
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
    }
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int row = 2 * t4, tok = mt * 16 + g;
      redr[(wk * TOKS + tok) * 8 + row] = accr[0][mt][0] + accr[1][mt][0];
      redr[(wk * TOKS + tok) * 8 + row + 1] = accr[0][mt][1] + accr[1][mt][1];
      redr[(wk * TOKS + tok + 8) * 8 + row] = accr[0][mt][2] + accr[1][mt][2];
      redr[(wk * TOKS + tok + 8) * 8 + row + 1] = accr[0][mt][3] + accr[1][mt][3];
    }
    named_bar(1, NC);""", """#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int row = 2 * t4, tok = mt * 16 + g;
      redr[(wk * TOKS + tok) * 8 + row] = accr[0][mt][0] + accr[1][mt][0];
      redr[(wk * TOKS + tok) * 8 + row + 1] = accr[0][mt][1] + accr[1][mt][1];
      redr[(wk * TOKS + tok + 8) * 8 + row] = accr[0][mt][2] + accr[1][mt][2];
      redr[(wk * TOKS + tok + 8) * 8 + row + 1] = accr[0][mt][3] + accr[1][mt][3];
    }
    if constexpr (MT == 1) {
      // NotPellew rw: hand the raw partials to the routing warps (they do the whole router epilogue) and stream on
      asm volatile("bar.arrive 5, %0;" :: "n"(NC + NP_RRW * 32) : "memory");
    } else {
    named_bar(1, NC);""")
sub("""    if constexpr (MT == 1) {
      // hand the verdict to the routing warps without waiting for them (bar.arrive: the consumers go on streaming)
      asm volatile("bar.arrive 2, %0;" :: "n"(NC + NP_RRW * 32) : "memory");
    } else {   // 32-token instances (never on the np2rr path, T <= 16): no routing warps, the consumers route (v1 / v2a)
      named_bar(1, NC);
      if (rr_ids != nullptr && np_rtop) {
        const int ls = __ldg(rr_ls);
        for (int t = warp; t < M; t += NW) np_rr_topk(outr, rr_bias, ls, t, rr_ids, rr_lids, rr_wts);
      }
    }
  }""", """    {   // 32-token instances (never on the np2rr path, T <= 16): no routing warps, the consumers route (v1 / v2a)
      named_bar(1, NC);
      if (rr_ids != nullptr && np_rtop) {
        const int ls = __ldg(rr_ls);
        for (int t = warp; t < M; t += NW) np_rr_topk(outr, rr_bias, ls, t, rr_ids, rr_lids, rr_wts);
      }
    }
    }   // (rw: end of the MT == 2 consumer router epilogue)
  }""")
# the O1 k1 / k2 hand-off now at the start of the pooler epilogue (the routing warps arrived long before)
sub("""  if (NP_RR_OK && rr_gpre != nullptr) {
    if constexpr (NP_RR_OK) {""", """  if (NP_RR_OK && rr_gpre != nullptr) {
    if constexpr (NP_RR_OK) {
      if constexpr (MT == 1) {
        if (o1f) asm volatile("bar.sync 4, %0;" :: "n"(NC + NP_RRW * 32) : "memory");   // NotPellew rw: k1, k2 (O1)
      }""")

# ---------------------------------------------------------------------------------- names, header
sub(f'name=f"{pre_old}dl_okc_bf16proj_v86y4_{{arch}}"', f'name=f"{pre_new}dl_okc_bf16proj_v86y4_{{arch}}"')
sub("# Changes by team NotPellew (", "# Changes by team NotPellew (rw = the fused kernel's router epilogue moved from the consumers to the routing "
    "warps (problems/decode_layer/v2b_t16/make_rw.py); ")

# ---------------------------------------------------------------------------------- rw8 (--t8): rw only at M <= 8
if T8:   # T 9..16: o1c's consumer router epilogue + the barrier-2 verdict, unchanged (0586: rw +2.5 us of pr at T16)
    sub("@@RW8_RT_OPEN@@", "      if (M <= 8) {   // NotPellew rw8: the routing warps' router epilogue only up to 8 tokens")
    sub("@@RW8_RT_CLOSE@@", """      } else {   // rw8: 9..16 tokens as before (the consumers finalize, verdict on named barrier 2)
        asm volatile("bar.sync 2, %0;" :: "n"(NC + NP_RRW * 32) : "memory");
        if (np_rtop) np_rr_route_warp(outr, rr_bias, __ldg(rr_ls), M, warp - (NW + 1 + NESC), NP_RRW, rr_ids, rr_lids, rr_wts);
      }""")
    sub("""    if constexpr (MT == 1) {
      // NotPellew rw: hand the raw partials to the routing warps (they do the whole router epilogue) and stream on
      asm volatile("bar.arrive 5, %0;" :: "n"(NC + NP_RRW * 32) : "memory");
    } else {""", """    if (MT == 1 && M <= 8) {   // NotPellew rw8
      // NotPellew rw: hand the raw partials to the routing warps (they do the whole router epilogue) and stream on
      asm volatile("bar.arrive 5, %0;" :: "n"(NC + NP_RRW * 32) : "memory");
    } else {""")
    sub("""    {   // 32-token instances (never on the np2rr path, T <= 16): no routing warps, the consumers route (v1 / v2a)
      named_bar(1, NC);""", """    if constexpr (MT == 1) {   // rw8: 9..16 tokens: hand the verdict to the routing warps (no wait), as before
      asm volatile("bar.arrive 2, %0;" :: "n"(NC + NP_RRW * 32) : "memory");
    } else {   // 32-token instances (never on the np2rr path, T <= 16): no routing warps, the consumers route (v1 / v2a)
      named_bar(1, NC);""")
    sub("# Changes by team NotPellew (rw = ", "# Changes by team NotPellew (rw8 = rw at <= 8 tokens only; rw = ")
else:
    sub("@@RW8_RT_OPEN@@\n", "")
    sub("@@RW8_RT_CLOSE@@\n", "")
OUT.write_text(s)
print(f"wrote {OUT} {len(s.encode())} bytes md5 {hashlib.md5(s.encode()).hexdigest()}")
