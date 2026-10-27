"""moe_cuda_src_r13.py = moe_cuda_src_r12.py + DYN (K1 and K2): dynamic task fetching. Per-CTA task times vary a lot on
the H200 (lab tail: CTAs with the same task count end 20-30% apart), so after two static round-robin tasks each CTA
takes its next task from a global atomic counter (fetched two tasks ahead by thread 0 into a 3-slot smem ring, made
visible by the per-task __syncthreads). Counters live in prepare-owned memory (set_dyn) and are self-resetting: the
last CTA of a launch (done counter) zeroes both. Encoding: dss + 8192*dyn (register weight ring, DSS <= 2, no SK);
SK template slot is now an int: 0 round robin, 1 hybrid stream-K, 2 dynamic."""
import re
import sys
src = open(sys.argv[1]).read()
def sub(old, new, n=1):
    global src
    assert src.count(old) == n, (old[:90], src.count(old))
    src = src.replace(old, new)

sub("constexpr int SI_SKT0 = 164, SI_SKLO = 165, SI_SKHI = 166, SI_SKQ = 167, SI_SKN = 168, SI_N = 172;",
    "constexpr int SI_SKT0 = 164, SI_SKLO = 165, SI_SKHI = 166, SI_SKQ = 167, SI_SKN = 168;\n"
    "constexpr int SI_DYN = 172, SI_N = 176;   // r13 dynamic tasks: task ids, 4-slot ring")
sub("""  float* yz;                 // r12: K1 zeroes these y rows (local pairs) for a stream-K K2 that accumulates atomically
};""", """  float* yz;                 // r12: K1 zeroes these y rows (local pairs) for a stream-K K2 that accumulates atomically
  int* dctr;                 // r13: [2] dynamic task counter + done counter of this kernel (self-resetting)
};""")
# helpers
sub("""template <bool SK>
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
DEV bool is_split(const int* s_int, int tl) { return SK && tl >= s_int[SI_SKQ]; }""",
"""// SK 2 (r13 dynamic): tasks 0, 1 static round robin, later ones fetched from the kernel's atomic counter
template <int SK>
DEV int task_of(const int* s_int, int tl, int G) {
  if (SK == 2) return tl < 2 ? (int)blockIdx.x + tl * G : s_int[SI_DYN + tl % 4];
  return (SK == 1 && tl >= s_int[SI_SKQ]) ? s_int[SI_SKT0] + tl - s_int[SI_SKQ] : (int)blockIdx.x + tl * G;
}
template <int SK, int NSS>
DEV int ss_lo(const int* s_int, int tl) { return (SK == 1 && tl == s_int[SI_SKQ]) ? s_int[SI_SKLO] : 0; }
template <int SK, int NSS>
DEV int ss_hi(const int* s_int, int tl, int my_nt) {
  return (SK == 1 && tl == my_nt - 1 && tl >= s_int[SI_SKQ]) ? s_int[SI_SKHI] : NSS;
}
template <int SK>
DEV int ss_off(const int* s_int, int tl) { return (SK == 1 && tl >= s_int[SI_SKQ]) ? s_int[SI_SKLO] : 0; }   // seq. counters
template <int SK>
DEV bool is_split(const int* s_int, int tl) { return SK == 1 && tl >= s_int[SI_SKQ]; }
template <int SK>
DEV bool more(const int* s_int, int tl, int my_nt, int G) {   // does CTA-local task tl exist
  return SK == 2 ? task_of<SK>(s_int, tl, G) < s_int[SI_T] : tl < my_nt;
}
// r13: end of a dynamic kernel's CTA: the last one to finish resets the task and done counters for the next launch
DEV void dyn_done(const int* dctr) {
  __syncthreads();
  if (threadIdx.x == 0 && dctr) {
    __threadfence();
    if (atomicAdd(const_cast<int*>(dctr) + 1, 1) == (int)gridDim.x - 1) {
      atomicExch(const_cast<int*>(dctr), 0);
      atomicExch(const_cast<int*>(dctr) + 1, 0);
    }
  }
}""")
sub("template <int KS, int RB, int DSS, bool CPA = false, bool SK = false>", "template <int KS, int RB, int DSS, bool CPA = false, int SK = 0>")
sub("""      if (++tl < my_nt) {
        ss = ss_lo<SK, NSS>(s_int, tl);""", """      if (more<SK>(s_int, ++tl, my_nt, G)) {
        ss = ss_lo<SK, NSS>(s_int, tl);""")
sub("          bool CPA = false, int XD = 1, int XR = 0, bool SK = false>\nDEV void task_body(",
    "          bool CPA = false, int XD = 1, int XR = 0, int SK = 0>\nDEV void task_body(")
sub("""  const int total = SK ? s_int[SI_SKQ] * NSS + s_int[SI_SKN] : my_nt * NSS;
  const int lon = (tl + 1 < my_nt) ? ss_lo<SK, NSS>(s_int, tl + 1) : 0;   // next task's first super-step""",
"""  const int total = SK == 1 ? s_int[SI_SKQ] * NSS + s_int[SI_SKN] : my_nt * NSS;
  const bool has_next = more<SK>(s_int, tl + 1, my_nt, G);
  const int lon = has_next ? ss_lo<SK, NSS>(s_int, tl + 1) : 0;   // next task's first super-step""")
sub("""  static_assert(!SK || (UNR == 1 && XR <= 2), "stream-K: one super-step per iteration, x ring of 2 slots");""",
    """  static_assert(SK != 1 || (UNR == 1 && XR <= 2), "stream-K: one super-step per iteration, x ring of 2 slots");
  // the load cursor (DSS super-steps ahead) must not enter task tl + 2 while task tl runs: its id is published by
  // task tl's end-of-task barrier
  static_assert(SK != 2 || (!CPA && DSS <= 2 && NSS > DSS), "dynamic tasks: register ring of < NSS stages");""")
sub("(SK ? (tl * NSS + ss0 - lo0) % DSS : ss0 % DSS)", "(SK == 1 ? (tl * NSS + ss0 - lo0) % DSS : ss0 % DSS)", 2)
sub("""      if (tl * NSS + ss0 + i - lo0 + DSS < total)""",
    """      if (SK == 2 ? (ss0 + i + DSS < NSS || has_next) : (tl * NSS + ss0 + i - lo0 + DSS < total))""")
sub("""        } else if (tl + 1 < my_nt) {""", """        } else if (has_next) {""")
# per-task barrier for dynamic tasks with KS == 1 (KS > 1 has the reduction's __syncthreads): publishes the fetched id
sub("""  if (SSQ && !GATED && ks == 0) {""", """  if (SK == 2 && KS == 1) __syncthreads();   // r13: the next-next task id written at this task's start is visible
  if (SSQ && !GATED && ks == 0) {""")
sub("template <int NW, int KS, int RB, int DSS, bool CPA = false, bool SK = false>\nDEV void phase_start(",
    "template <int NW, int KS, int RB, int DSS, bool CPA = false, int SK = 0>\nDEV void phase_start(")
sub("""  const int total = SK ? s_int[SI_SKQ] * NSS + s_int[SI_SKN] : my_nt * NSS;
  if (MOE_PF && a.pfd > 0) {""", """  const int total = SK == 1 ? s_int[SI_SKQ] * NSS + s_int[SI_SKN] : (SK == 2 ? 0x3fffffff : my_nt * NSS);
  if (MOE_PF && a.pfd > 0) {""")
sub("          int XD = 1, int XR = 0, bool SK = false>\nDEV void phase_loop(", "          int XD = 1, int XR = 0, int SK = 0>\nDEV void phase_loop(")
sub("""  for (int tl = 0; tl < my_nt; tl++) {
    const TaskInfo ti = decode_task(s_int, task_of<SK>(s_int, tl, G), NRBG);
    const __nv_bfloat16* xpn[NT8];
    if (tl + 1 < my_nt) {""", """  // r13 dynamic tasks: thread 0 fetches task tl + 3's id at the start of task tl (atomic latency hidden by a whole
  // task) and publishes task tl + 2's id (fetched one task earlier) to the smem ring; this task's end-of-task
  // __syncthreads makes it visible before anyone needs it (during task tl + 1)
  int dyn_next = 0;
  if (SK == 2 && threadIdx.x == 0) dyn_next = a.dctr ? 2 * G + atomicAdd(a.dctr, 1) : (int)blockIdx.x + 2 * G;
  for (int tl = 0; more<SK>(s_int, tl, my_nt, G); tl++) {
    if (SK == 2 && threadIdx.x == 0) {
      const_cast<int*>(s_int)[SI_DYN + (tl + 2) % 4] = dyn_next;
      dyn_next = a.dctr ? 2 * G + atomicAdd(a.dctr, 1) : (int)blockIdx.x + (tl + 3) * G;
    }
    const TaskInfo ti = decode_task(s_int, task_of<SK>(s_int, tl, G), NRBG);
    const __nv_bfloat16* xpn[NT8];
    if (more<SK>(s_int, tl + 1, my_nt, G)) {""")
sub("""  constexpr bool SK = !GATED && (DSSE / 4096) % 2;           // r12: + 4096 * sk (stream-K K2, atomic y)""",
    """  constexpr int SK = (!GATED && (DSSE / 4096) % 2) ? 1 : ((DSSE / 8192) % 2 ? 2 : 0);   // r12 sk / r13 dyn""")
sub("""  if constexpr (SK) {   // full waves round robin""", """  if constexpr (SK == 1) {   // full waves round robin""")
sub("""  if (my_nt == 0) {
    MOE_TIM_END
    return;
  }""", """  if (my_nt == 0) {
    if (SK == 2) dyn_done(a.dctr);
    MOE_TIM_END
    return;
  }""")
sub("""  if (MOE_FUSE && !GATED && a.fuse) fused_tail<NW>(a, s_int, s_ids8, s_tok, s_flag, s_fred, my_nt, NRBG);
  MOE_TIM_END
}""", """  if (MOE_FUSE && !GATED && a.fuse) fused_tail<NW>(a, s_int, s_ids8, s_tok, s_flag, s_fred, my_nt, NRBG);
  if (SK == 2) dyn_done(a.dctr);
  MOE_TIM_END
}""")
# host
sub("""int num_variants() { return moe::NVAR; }""", """static int* g_dyn = nullptr;   // r13: prepare-owned int32[4] counters (K1: [0,1], K2: [2,3])
void set_dyn(int64_t p) { g_dyn = reinterpret_cast<int*>(p); }

int num_variants() { return moe::NVAR; }""")
sub("""  a.tim = g_tim;
""", """  a.tim = g_tim;
  a.dctr = g_dyn ? g_dyn + (v.gated ? 0 : 2) : nullptr;
""")
sub("""  a.yz = nullptr;
  m.g2 = a;""", """  a.yz = nullptr;
  a.dctr = nullptr;
  m.g2 = a;""")
sub('''m.def("combine", &combine);''', '''m.def("combine", &combine);
m.def("set_dyn", &set_dyn);''')
open(sys.argv[2], "w").write(src)
print("wrote", sys.argv[2])
