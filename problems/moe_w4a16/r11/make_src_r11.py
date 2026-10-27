"""moe_cuda_src_r11.py = moe_cuda_src_r10.py + XR: x (hidden_states / inter) staged one k256 super-step ahead in a
per-lane cp.async shared-memory ring (2 slots x NT8 tiles x 8 chunks x 32 lanes x 16 B = NT8 x 8 KB per warp) instead
of one k32 chunk ahead in registers. Each lane copies exactly the 16-B pieces it later reads (token g, k 32c+8tig..+8
of chunk c), so a lane only reads its own cp.async data: cp.async.wait_group alone orders it (no cross-lane sync);
layout [slot][tile][chunk][lane] makes both the copies and the LDS.128 reads bank-conflict free.
Encoding: DSSE = dss + 64*xsel + 256*xld + 1024*xr (xr 1 = ring on; register weight ring only). K1 copies with
cp.async.ca (input), K2 with .cg (xld 1) or .ca (xld 2) -- always after griddepcontrol.wait (phase_loop runs after it)."""
import sys
src = open(sys.argv[1]).read()
def sub(old, new, n=1):
    global src
    assert src.count(old) == n, (old[:80], src.count(old))
    src = src.replace(old, new)

sub("""DEV void cp_commit() {""", """template <int XLD>
DEV void cp_async_x(uint32_t saddr, const void* g) {   // r11 x ring: .cg for xld 1, else .ca (L1-allocating)
  if (XLD == 1) asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(saddr), "l"(g) : "memory");
  else asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" ::"r"(saddr), "l"(g) : "memory");
}
DEV void cp_commit() {""")
# task_body: XR template param + xring arg
sub("""template <int W, int NTS, int NW, int KS, int RB, int DSS, bool GATED, bool SFGEN, int XCG = 0, bool SSQ = false,
          bool CPA = false, int XD = 1>
DEV void task_body(const GemmArgs& a, const int* s_int, const uint16_t* s_tok, float* s_red, const uint32_t* s_lut,
                   LoadRing<KS, RB, DSS, CPA>& ring, const TaskInfo& ti, int tl, int my_nt, int G, int NRBG,
                   int r, int ks, int lane, const __nv_bfloat16* const (&xp)[NTS],
                   const __nv_bfloat16* const (&xpn)[NTS], uint4 (&xc)[XD][NTS]) {""",
"""template <int W, int NTS, int NW, int KS, int RB, int DSS, bool GATED, bool SFGEN, int XCG = 0, bool SSQ = false,
          bool CPA = false, int XD = 1, int XR = 0>
DEV void task_body(const GemmArgs& a, const int* s_int, const uint16_t* s_tok, float* s_red, const uint32_t* s_lut,
                   LoadRing<KS, RB, DSS, CPA>& ring, const TaskInfo& ti, int tl, int my_nt, int G, int NRBG,
                   int r, int ks, int lane, const __nv_bfloat16* const (&xp)[NTS],
                   const __nv_bfloat16* const (&xpn)[NTS], uint4 (&xc)[XD][NTS], uint32_t xring = 0) {
  static_assert(XR == 0 || !CPA, "x ring only with the register weight ring");""")
sub("""      const bool last_ss = (ss0 + i == NSS - 1);   // then chunk 7 prefetches the next task's chunk 0
""", """      const bool last_ss = (ss0 + i == NSS - 1);   // then chunk 7 prefetches the next task's chunk 0
      const int xsg = tl * NSS + ss0 + i;            // this warp's super-step index over its tasks (x ring slot)
      if constexpr (XR > 0) {
        // next super-step's x into the other slot (this lane's own 8 chunks per tile), then wait for this one's
        const uint32_t nsl = xring + (uint32_t)(((xsg + 1) & 1) * NTS * 4096) + (uint32_t)lane * 16u;
        if (!last_ss) {
#pragma unroll
          for (int n = 0; n < W; n++)
#pragma unroll
            for (int j = 0; j < 8; j++) cp_async_x<XCG>(nsl + n * 4096 + j * 512, xs[n] + (8 + j) * 32);
        } else if (tl + 1 < my_nt) {
#pragma unroll
          for (int n = 0; n < NTS; n++)
#pragma unroll
            for (int j = 0; j < 8; j++) cp_async_x<XCG>(nsl + n * 4096 + j * 512, xpn[n] + (c_begin + j) * 32);
        }
        cp_commit();
        cp_wait<1>();
      }
      const uint32_t csl = xring + (uint32_t)((xsg & 1) * NTS * 4096) + (uint32_t)lane * 16u;
""")
sub("""        uint4 xv[W];
#pragma unroll
        for (int n = 0; n < W; n++) xv[n] = xc[cc % XD][n];
        // refill this slot with chunk cc + XD (past the task's k-range: the next task's first chunks)
        if (cc + XD < 8 || !last_ss) {""", """        uint4 xv[W];
        if constexpr (XR > 0) {
#pragma unroll
          for (int n = 0; n < W; n++) xv[n] = lds128(csl + n * 4096 + cc * 512);
        } else {
#pragma unroll
        for (int n = 0; n < W; n++) xv[n] = xc[cc % XD][n];
        }
        // refill this slot with chunk cc + XD (past the task's k-range: the next task's first chunks)
        if (XR > 0) {
        } else if (cc + XD < 8 || !last_ss) {""")
# phase_loop
sub("""template <int NW, int KS, int RB, int NT8, int DSS, bool GATED, bool SFGEN, bool ADAPT, int XCG, bool SSQ, bool CPA = false,
          int XD = 1>""", """template <int NW, int KS, int RB, int NT8, int DSS, bool GATED, bool SFGEN, bool ADAPT, int XCG, bool SSQ, bool CPA = false,
          int XD = 1, int XR = 0>""")
sub("""                    const uint32_t* s_lut, int my_nt, int NRBG, int lane, int pf_after = -1) {""",
    """                    const uint32_t* s_lut, int my_nt, int NRBG, int lane, int pf_after = -1, uint32_t xring = 0) {""")
sub("""  uint4 xc[XD][NT8];
  {
    const int c_begin = ks * NSS * 8;
#pragma unroll
    for (int j = 0; j < XD; j++)
#pragma unroll
      for (int n = 0; n < NT8; n++) xc[j][n] = ldg_xx<XCG>(xp[n] + (c_begin + j) * 32);
  }""", """  uint4 xc[XD][NT8];
  if constexpr (XR > 0) {   // x ring: super-step 0 of the first task into slot 0
    const int c_begin = ks * NSS * 8;
    const uint32_t sl = xring + (uint32_t)lane * 16u;
#pragma unroll
    for (int n = 0; n < NT8; n++)
#pragma unroll
      for (int j = 0; j < 8; j++) cp_async_x<XCG>(sl + n * 4096 + j * 512, xp[n] + (c_begin + j) * 32);
    cp_commit();
  } else {
    const int c_begin = ks * NSS * 8;
#pragma unroll
    for (int j = 0; j < XD; j++)
#pragma unroll
      for (int n = 0; n < NT8; n++) xc[j][n] = ldg_xx<XCG>(xp[n] + (c_begin + j) * 32);
  }""")
for w in ("NT8, NT8,", "1, NT8,", "(NT8 >= 4 ? 4 : 1), NT8,", "(NT8 >= 2 ? 2 : 1), NT8,"):
    sub(f"""      task_body<{w} NW, KS, RB, DSS, GATED, SFGEN, XCG, SSQ, CPA, XD>(a, s_int, s_tok, s_red, s_lut, ring, ti, tl, my_nt, G, NRBG, r, ks, lane, xp, xpn, xc);""",
        f"""      task_body<{w} NW, KS, RB, DSS, GATED, SFGEN, XCG, SSQ, CPA, XD, XR>(a, s_int, s_tok, s_red, s_lut, ring, ti, tl, my_nt, G, NRBG, r, ks, lane, xp, xpn, xc, xring);""")
# kernel: decode xr, place the ring, pass it
sub("""  constexpr int XLD = GATED ? 0 : DSSE / 256;                // r10: + 256 * xld (K2 inter-load flavor)""",
    """  constexpr int XLD = GATED ? 0 : (DSSE / 256) % 4;          // r10: + 256 * xld (K2 inter-load flavor)
  constexpr int XR = DSSE / 1024;                            // r11: + 1024 * xr (x super-step ring in smem)""")
sub("""  phase_start<NW, KS, RB, DSS>(ring, a, s_int, my_nt, NRBG, lane);
  if (a.pdl) griddep_wait();""", """  uint32_t xring = 0;
  if constexpr (XR > 0) {
    const size_t off = ((reinterpret_cast<size_t>(s_fred + NW * 8 + 8) - reinterpret_cast<size_t>(smem) + 15) & ~(size_t)15);
    xring = (uint32_t)__cvta_generic_to_shared(smem + off) + (uint32_t)((threadIdx.x >> 5) * 2 * NT8 * 4096);
  }
  phase_start<NW, KS, RB, DSS>(ring, a, s_int, my_nt, NRBG, lane);
  if (a.pdl) griddep_wait();""")
sub("""  phase_loop<NW, KS, RB, NT8, DSS, GATED, SFGEN, ADAPT, XLD, false, CPA, XD>(ring, a, s_int, s_tok, s_red, s_lut, my_nt, NRBG, lane,
                                                                      pf_after);""",
    """  phase_loop<NW, KS, RB, NT8, DSS, GATED, SFGEN, ADAPT, XLD, false, CPA, XD, XR>(ring, a, s_int, s_tok, s_red, s_lut, my_nt, NRBG,
                                                                          lane, pf_after, xring);""")
sub("""  if (v.dss %% 64 >= 16) b = ((b + 15) & ~(size_t)15) + (size_t)v.nw * (v.dss %% 64 - 16) * v.rb * CPA_SLOT;   // cp.async ring""",
    """  if (v.dss %% 64 >= 16) b = ((b + 15) & ~(size_t)15) + (size_t)v.nw * (v.dss %% 64 - 16) * v.rb * CPA_SLOT;   // cp.async ring
  if (v.dss / 1024) b = ((b + 15) & ~(size_t)15) + (size_t)v.nw * 2 * v.nt8 * 4096;   // r11 x ring""")
open(sys.argv[2], "w").write(src)
print("wrote", sys.argv[2])
