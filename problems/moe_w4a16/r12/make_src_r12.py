"""moe_cuda_src_r12.py = moe_cuda_src_r11.py + SK (K2 only): stream-K task split. Each CTA b of K2 takes the contiguous
range [U*b/G, U*(b+1)/G) of the flattened (task, super-step) space (U = tasks x NSS super-steps per k-slice), so every
CTA streams the same number of super-steps (K2's per-CTA tail measured 0.70-0.89 busy at bs16/32). Partial tasks are
legal because y is linear: an SK K2 adds its results into y with fp32 atomics (RED.ADD) and K1 zeroes the y rows of
the local pairs first (a.yz; K2 adds only after griddepcontrol.wait, i.e. after K1 completed). Encoding:
DSSE = dss + 64*xsel + 256*xld + 1024*xr + 4096*sk; SK needs a one-super-step loop (register ring DSS 1, or cp.async
ring with > 2 stages) and an x ring of <= 2 slots."""
import sys
src = open(sys.argv[1]).read()
def sub(old, new, n=1):
    global src
    assert src.count(old) == n, (old[:90], src.count(old))
    src = src.replace(old, new)

sub("constexpr int SI_CNT = 0, SI_TOKB = 32, SI_ACTE = 65, SI_ACTTB = 97, SI_NACT = 130, SI_T = 131, SI_ACTW = 132, SI_N = 164;",
    "constexpr int SI_CNT = 0, SI_TOKB = 32, SI_ACTE = 65, SI_ACTTB = 97, SI_NACT = 130, SI_T = 131, SI_ACTW = 132;\n"
    "constexpr int SI_SKT0 = 164, SI_SKLO = 165, SI_SKHI = 166, SI_SKQ = 167, SI_SKN = 168, SI_N = 172;\n"
    "// r12 hybrid stream-K: SKQ full round-robin tasks, then remainder tasks SKT0.. with head lo / tail hi, SKN rem steps")
sub("""  unsigned long long* tim;   // MOE_TIM: [grid][4] start, end, tasks, smid
};""", """  unsigned long long* tim;   // MOE_TIM: [grid][4] start, end, tasks, smid
  float* yz;                 // r12: K1 zeroes these y rows (local pairs) for a stream-K K2 that accumulates atomically
};""")
# task index / super-step range helpers (after decode_task)
sub("""DEV uint32_t sel_word(const uint4& v, int i)""", """// r12: CTA-local task tl -> global task (round robin, or the stream-K CTA's contiguous range) and its super-steps
// hybrid: the first SKQ tasks of every CTA are the usual round robin (full k-range, plain stores, neighbours share
// weights in L2); the last partial wave's tasks are split into equal contiguous super-step shares (fp32 RED into y)
template <bool SK>
DEV int task_of(const int* s_int, int tl, int G) {
  return (SK && tl >= s_int[SI_SKQ]) ? s_int[SI_SKT0] + tl - s_int[SI_SKQ] : (int)blockIdx.x + tl * G;
}
template <bool SK, int NSS>
DEV int ss_lo(const int* s_int, int tl) { return (SK && tl == s_int[SI_SKQ]) ? s_int[SI_SKLO] : 0; }
template <bool SK, int NSS>
DEV int ss_hi(const int* s_int, int tl, int my_nt) {
  return (SK && tl == my_nt - 1 && tl >= s_int[SI_SKQ]) ? s_int[SI_SKHI] : NSS;
}
template <bool SK>
DEV int ss_off(const int* s_int, int tl) { return (SK && tl >= s_int[SI_SKQ]) ? s_int[SI_SKLO] : 0; }   // seq. counters
template <bool SK>
DEV bool is_split(const int* s_int, int tl) { return SK && tl >= s_int[SI_SKQ]; }

DEV uint32_t sel_word(const uint4& v, int i)""")
# LoadRing gets SK
sub("""template <int KS, int RB, int DSS, bool CPA = false>
struct LoadRing {""", """template <int KS, int RB, int DSS, bool CPA = false, bool SK = false>
struct LoadRing {""")
sub("""    const TaskInfo ti = decode_task(s_int, (int)blockIdx.x + tl_ * G, NRBG);
    const size_t blk = (size_t)ti.e * a.nrb + (size_t)((ti.rbg * RBG + r) * RB);
    const int g = lane >> 2, tig = lane & 3;
    wp = a.wq + (blk * NSTEP + (size_t)ks * (NSTEP / KS)) * 32 + lane;
    sp = a.wsf + (blk * NSUP + (size_t)ks * NSS) * 16 + (CPA ? (lane & 15) : (g * 2 + (tig >> 1)));""",
"""    const TaskInfo ti = decode_task(s_int, task_of<SK>(s_int, tl_, G), NRBG);
    const size_t blk = (size_t)ti.e * a.nrb + (size_t)((ti.rbg * RBG + r) * RB);
    const int g = lane >> 2, tig = lane & 3;
    const int lo = ss_lo<SK, NSS>(s_int, tl_);   // stream-K head task starts mid k-slice
    wp = a.wq + (blk * NSTEP + (size_t)ks * (NSTEP / KS) + (size_t)lo * 4) * 32 + lane;
    sp = a.wsf + (blk * NSUP + (size_t)ks * NSS + lo) * 16 + (CPA ? (lane & 15) : (g * 2 + (tig >> 1)));""")
sub("""    if (++ss == NSS) {
      ss = 0;
      if (++tl < my_nt) set_task(a, s_int, tl, G, NRBG, RBG, r, ks, lane);
    }""", """    if (++ss == ss_hi<SK, NSS>(s_int, tl, my_nt)) {
      if (++tl < my_nt) {
        ss = ss_lo<SK, NSS>(s_int, tl);
        set_task(a, s_int, tl, G, NRBG, RBG, r, ks, lane);
      } else {
        ss = 0;
      }
    }""")
# task_body
sub("""          bool CPA = false, int XD = 1, int XR = 0>
DEV void task_body(const GemmArgs& a, const int* s_int, const uint16_t* s_tok, float* s_red, const uint32_t* s_lut,
                   LoadRing<KS, RB, DSS, CPA>& ring, const TaskInfo& ti, int tl, int my_nt, int G, int NRBG,""",
"""          bool CPA = false, int XD = 1, int XR = 0, bool SK = false>
DEV void task_body(const GemmArgs& a, const int* s_int, const uint16_t* s_tok, float* s_red, const uint32_t* s_lut,
                   LoadRing<KS, RB, DSS, CPA, SK>& ring, const TaskInfo& ti, int tl, int my_nt, int G, int NRBG,""")
sub("""  const int g = lane >> 2, tig = lane & 3;
  const int total = my_nt * NSS;
  const int rb0 = (ti.rbg * RBG + r) * RB;""", """  const int g = lane >> 2, tig = lane & 3;
  // super-steps of this task [lo, hi) (stream-K: head/tail tasks partial); counters run over the CTA's whole range
  const int lo0 = ss_off<SK>(s_int, tl);   // sequential super-step counter offset of this task
  const int lo = ss_lo<SK, NSS>(s_int, tl), hi = ss_hi<SK, NSS>(s_int, tl, my_nt);
  const int total = SK ? s_int[SI_SKQ] * NSS + s_int[SI_SKN] : my_nt * NSS;
  const int lon = (tl + 1 < my_nt) ? ss_lo<SK, NSS>(s_int, tl + 1) : 0;   // next task's first super-step
  const int rb0 = (ti.rbg * RBG + r) * RB;""")
sub("""  const int c_begin = ks * NSS * 8;
  int cabs = c_begin;
  // CPA: one super-step per loop iteration with a runtime stage index (compact code); the register ring needs
  // compile-time slots, so it unrolls DSS super-steps
  constexpr int UNR = (CPA && DSS > 2) ? 1 : DSS;   // r8: rings of <= 2 stages unrolled (compile-time slots)
  for (int ss0 = 0; ss0 < NSS; ss0 += UNR) {""", """  const int c_begin = ks * NSS * 8;
  int cabs = c_begin + lo * 8;
  // CPA: one super-step per loop iteration with a runtime stage index (compact code); the register ring needs
  // compile-time slots, so it unrolls DSS super-steps
  constexpr int UNR = (CPA && DSS > 2) ? 1 : DSS;   // r8: rings of <= 2 stages unrolled (compile-time slots)
  static_assert(!SK || (UNR == 1 && XR <= 2), "stream-K: one super-step per iteration, x ring of 2 slots");
  for (int ss0 = lo; ss0 < hi; ss0 += UNR) {""")
sub("""        ring.consume_cpa(UNR == 1 ? ss0 % DSS : i, lane, wv4, sc);""",
    """        ring.consume_cpa(UNR == 1 ? (SK ? (tl * NSS + ss0 - lo0) % DSS : ss0 % DSS) : i, lane, wv4, sc);""")
sub("""      if (tl * NSS + ss0 + i + DSS < total) ring.issue_dyn((CPA && UNR == 1) ? ss0 % DSS : i, a, s_int, my_nt, G, NRBG, RBG, r, ks, lane);""",
    """      if (tl * NSS + ss0 + i - lo0 + DSS < total)
        ring.issue_dyn((CPA && UNR == 1) ? (SK ? (tl * NSS + ss0 - lo0) % DSS : ss0 % DSS) : i, a, s_int, my_nt, G, NRBG, RBG, r, ks, lane);""")
sub("""      const bool last_ss = (ss0 + i == NSS - 1);   // then chunk 7 prefetches the next task's chunk 0
      const int xsg = tl * NSS + ss0 + i;            // this warp's super-step index over its tasks (x ring slot)""",
    """      const bool last_ss = (ss0 + i == hi - 1);   // then chunk 7 prefetches the next task's chunk 0
      const int xsg = tl * NSS + ss0 + i - lo0;      // this warp's super-step index over its tasks (x ring slot)""")
sub("""(uint32_t)(((xsg + XSL - 1) % XSL) * NTS * 4096) + (uint32_t)lane * 16u;
        if (ahead < NSS) {""", """(uint32_t)(((xsg + XSL - 1) % XSL) * NTS * 4096) + (uint32_t)lane * 16u;
        if (ahead < hi) {""")
sub("""                cp_async_x<XCG>(nsl + n * 4096 + j * 512, xpn[n] + (c_begin + (ahead - NSS) * 8 + j) * 32);""",
    """                cp_async_x<XCG>(nsl + n * 4096 + j * 512, xpn[n] + (c_begin + (lon + ahead - hi) * 8 + j) * 32);""")
sub("""          for (int n = 0; n < NTS; n++) xc[cc % XD][n] = ldg_xx<XCG>(xpn[n] + (c_begin + cc + XD - 8) * 32);""",
    """          for (int n = 0; n < NTS; n++) xc[cc % XD][n] = ldg_xx<XCG>(xpn[n] + (c_begin + lon * 8 + cc + XD - 8) * 32);""")
# epilogue: atomics for SK
sub("""            } else {
              float* y = reinterpret_cast<float*>(a.out) + (size_t)p * HD + rb * 16 + g;
              y[0] = acc[b][n][h] * gs;
              y[8] = acc[b][n][2 + h] * gs;
            }""", """            } else if (is_split<SK>(s_int, tl)) {   // stream-K: partial k-range sums, y zeroed by K1
              float* y = reinterpret_cast<float*>(a.out) + (size_t)p * HD + rb * 16 + g;
              atomicAdd(y, acc[b][n][h] * gs);
              atomicAdd(y + 8, acc[b][n][2 + h] * gs);
            } else {
              float* y = reinterpret_cast<float*>(a.out) + (size_t)p * HD + rb * 16 + g;
              y[0] = acc[b][n][h] * gs;
              y[8] = acc[b][n][2 + h] * gs;
            }""")
# phase_start
sub("""template <int NW, int KS, int RB, int DSS, bool CPA = false>
DEV void phase_start(LoadRing<KS, RB, DSS, CPA>& ring, const GemmArgs& a, const int* s_int, int my_nt, int NRBG, int lane) {
  constexpr int RBG = NW / KS, NSS = NSUP / KS;
  const int warp = threadIdx.x >> 5, r = warp % RBG, ks = warp / RBG, G = gridDim.x;
  ring.tl = 0;
  ring.ss = 0;
  ring.set_task(a, s_int, 0, G, NRBG, RBG, r, ks, lane);
  const int total = my_nt * NSS;""", """template <int NW, int KS, int RB, int DSS, bool CPA = false, bool SK = false>
DEV void phase_start(LoadRing<KS, RB, DSS, CPA, SK>& ring, const GemmArgs& a, const int* s_int, int my_nt, int NRBG, int lane) {
  constexpr int RBG = NW / KS, NSS = NSUP / KS;
  const int warp = threadIdx.x >> 5, r = warp % RBG, ks = warp / RBG, G = gridDim.x;
  ring.tl = 0;
  ring.ss = ss_lo<SK, NSS>(s_int, 0);
  ring.set_task(a, s_int, 0, G, NRBG, RBG, r, ks, lane);
  const int total = SK ? s_int[SI_SKQ] * NSS + s_int[SI_SKN] : my_nt * NSS;""")
# phase_loop
sub("""          int XD = 1, int XR = 0>
DEV void phase_loop(LoadRing<KS, RB, DSS, CPA>& ring,""", """          int XD = 1, int XR = 0, bool SK = false>
DEV void phase_loop(LoadRing<KS, RB, DSS, CPA, SK>& ring,""")
sub("""    const TaskInfo t0 = decode_task(s_int, (int)blockIdx.x, NRBG);""",
    """    const TaskInfo t0 = decode_task(s_int, task_of<SK>(s_int, 0, G), NRBG);""")
sub("""  if constexpr (XR > 0) {   // x ring: super-steps 0 .. XSL-2 of the first task into slots 0 .. XSL-2 (NSS >= 2)
    constexpr int XSL = XR == 3 ? 3 : 2;
    static_assert(NSS >= XSL - 1, "x ring prologue stays inside the first task");
    const int c_begin = ks * NSS * 8;""", """  if constexpr (XR > 0) {   // x ring: super-steps 0 .. XSL-2 of the first task into slots 0 .. XSL-2 (NSS >= 2)
    constexpr int XSL = XR == 3 ? 3 : 2;
    static_assert(NSS >= XSL - 1, "x ring prologue stays inside the first task");
    const int c_begin = ks * NSS * 8 + ss_lo<SK, NSS>(s_int, 0) * 8;""")
sub("""  } else {
    const int c_begin = ks * NSS * 8;
#pragma unroll
    for (int j = 0; j < XD; j++)""", """  } else {
    const int c_begin = ks * NSS * 8 + ss_lo<SK, NSS>(s_int, 0) * 8;
#pragma unroll
    for (int j = 0; j < XD; j++)""")
sub("""    const TaskInfo ti = decode_task(s_int, (int)blockIdx.x + tl * G, NRBG);
    const __nv_bfloat16* xpn[NT8];
    if (tl + 1 < my_nt) {
      const TaskInfo tn = decode_task(s_int, (int)blockIdx.x + (tl + 1) * G, NRBG);""",
"""    const TaskInfo ti = decode_task(s_int, task_of<SK>(s_int, tl, G), NRBG);
    const __nv_bfloat16* xpn[NT8];
    if (tl + 1 < my_nt) {
      const TaskInfo tn = decode_task(s_int, task_of<SK>(s_int, tl + 1, G), NRBG);""")
for w in ("NT8, NT8,", "1, NT8,", "(NT8 >= 4 ? 4 : 1), NT8,", "(NT8 >= 2 ? 2 : 1), NT8,"):
    sub(f"""      task_body<{w} NW, KS, RB, DSS, GATED, SFGEN, XCG, SSQ, CPA, XD, XR>(""",
        f"""      task_body<{w} NW, KS, RB, DSS, GATED, SFGEN, XCG, SSQ, CPA, XD, XR, SK>(""")
# kernel
sub("""  constexpr int XR = DSSE / 1024;                            // r11: + 1024 * xr (x super-step ring in smem)""",
    """  constexpr int XR = (DSSE / 1024) % 4;                      // r11: + 1024 * xr (x super-step ring in smem)
  constexpr bool SK = !GATED && (DSSE / 4096) % 2;           // r12: + 4096 * sk (stream-K K2, atomic y)""")
sub("""  const int T = s_int[SI_T];
  const int G = gridDim.x;
  const int my_nt = (T > (int)blockIdx.x) ? (T - (int)blockIdx.x + G - 1) / G : 0;""",
"""  const int T = s_int[SI_T];
  const int G = gridDim.x;
  int my_nt = (T > (int)blockIdx.x) ? (T - (int)blockIdx.x + G - 1) / G : 0;
  if constexpr (SK) {   // full waves round robin; the last partial wave's T % G tasks in equal super-step shares
    const int q = T / G, base = q * G;
    const long long U = (long long)(T - base) * NSS;
    const int sb = (int)(U * blockIdx.x / G), se = (int)(U * (blockIdx.x + 1) / G);
    my_nt = q;
    if (se > sb) {
      const int t0 = sb / NSS, t1 = (se - 1) / NSS;
      my_nt = q + t1 - t0 + 1;
      if (threadIdx.x == 0) {
        s_int[SI_SKT0] = base + t0;
        s_int[SI_SKLO] = sb - t0 * NSS;
        s_int[SI_SKHI] = se - t1 * NSS;
      }
    }
    if (threadIdx.x == 0) {
      s_int[SI_SKQ] = q;
      s_int[SI_SKN] = se - sb;
    }
    __syncthreads();
  }
  if (GATED && a.yz) {   // r12: zero the y rows of the local pairs for a stream-K K2 (adds after its PDL wait)
    const int npairs = s_int[SI_TOKB + 32];
    for (int i = (int)blockIdx.x; i < npairs; i += G) {
      float4* yr = reinterpret_cast<float4*>(a.yz + (size_t)s_tok[i] * HD);
      for (int j = threadIdx.x; j < HD / 4; j += NW * 32) yr[j] = make_float4(0.f, 0.f, 0.f, 0.f);
    }
  }""")
sub("""  LoadRing<KS, RB, DSS, CPA> ring;
  if constexpr (CPA) {""", """  LoadRing<KS, RB, DSS, CPA, SK> ring;
  if constexpr (CPA) {""")
sub("""  phase_start<NW, KS, RB, DSS>(ring, a, s_int, my_nt, NRBG, lane);""",
    """  phase_start<NW, KS, RB, DSS, CPA, SK>(ring, a, s_int, my_nt, NRBG, lane);""")
sub("""  phase_loop<NW, KS, RB, NT8, DSS, GATED, SFGEN, ADAPT, XLD, false, CPA, XD, XR>(ring,""",
    """  phase_loop<NW, KS, RB, NT8, DSS, GATED, SFGEN, ADAPT, XLD, false, CPA, XD, XR, SK>(ring,""")
# host
sub("""  if (v.dss / 1024) b = ((b + 15) & ~(size_t)15) + (size_t)(v.dss / 1024 == 1 ? v.nw : v.ks) * (v.dss / 1024 == 3 ? 3 : 2) * v.nt8 * 4096;   // r11 x ring""",
    """  const int xr = (v.dss / 1024) %% 4;
  if (xr) b = ((b + 15) & ~(size_t)15) + (size_t)(xr == 1 ? v.nw : v.ks) * (xr == 3 ? 3 : 2) * v.nt8 * 4096;   // r11 x ring""")
sub("""          int64_t pkb, int64_t pwhen, int64_t fuse, torch::Tensor cnt, torch::Tensor topw, torch::Tensor nw,
          torch::Tensor fout) {""", """          int64_t pkb, int64_t pwhen, int64_t fuse, torch::Tensor cnt, torch::Tensor topw, torch::Tensor nw,
          torch::Tensor fout, torch::Tensor yz) {""")
sub("""  a.tim = g_tim;
  void* args[] = {&a};""", """  a.tim = g_tim;
  // r12: K1 zeroes y (local pair rows) when given the [bs*8, HD] fp32 y of a stream-K K2 (else a dummy)
  a.yz = (v.gated && yz.scalar_type() == at::kFloat && yz.numel() == (int64_t)a.bs * 8 * moe::HD) ? yz.data_ptr<float>() : nullptr;
  void* args[] = {&a};""")
sub("""  a.tim = nullptr;
  m.g2 = a;""", """  a.tim = nullptr;
  a.yz = nullptr;
  m.g2 = a;""")
open(sys.argv[2], "w").write(src)
print("wrote", sys.argv[2])
