"""moe_cuda_src_r15.py = r14 + PT (dss + 2097152): CTA-wide weight stage ring filled by a dedicated producer warp
with cp.async.bulk (TMA 1D) from the IL2 layout, full/empty mbarrier pair per stage; consumers = the existing
dequant + mma.sync warps (they only wait full -> ld.shared -> arrive empty). Every non-PT variant compiles to the
same code as r14 (PT paths are `if constexpr`; build_routing's producer-warp guard is a template flag).
usage: python r15/make_src_r15.py  (from problems/moe_w4a16)"""
src = open("moe_cuda_src_r14.py").read()


def rep(old, new, count=1):
    global src
    n = src.count(old)
    assert n == count, (n, old[:120])
    src = src.replace(old, new)


rep('griddepcontrol.wait (sm_90 SASS of r11 had them sunk below ACQBULK).\n"""',
    'griddepcontrol.wait (sm_90 SASS of r11 had them sunk below ACQBULK).\n'
    'r15: dss + 2097152 (PT) = CTA-wide weight stage ring filled by a producer warp (one extra warp, lane 0) with\n'
    'cp.async.bulk from the IL2 layout (one 18 KB copy per stage when a task covers 8 row blocks, else 2 copies per\n'
    'k-slice), full/empty mbarrier per stage; the consumer warps only wait full -> ld.shared -> arrive empty.\n"""')

# mbarrier arrive (consumer release)
rep('DEV void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }\n',
    'DEV void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }\n'
    'DEV void mbar_arrive(uint32_t a) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(a) : "memory"); }\n')

# build_routing: producer warp skips the work loops (but joins every __syncthreads)
rep('template <int NW>\nDEV void build_routing(', 'template <int NW, bool XW = false>\nDEV void build_routing(')
rep('''  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int MW = (bs + 31) >> 5;
  const int np = bs * 8;
  for (int i = tid; i < 32 * MW; i += NW * 32) s_mask[i] = 0u;
  __syncthreads();
  for (int p = tid; p < np; p += NW * 32) {''',
    '''  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int MW = (bs + 31) >> 5;
  const int np = bs * 8;
  const bool act = !XW || warp < NW;   // r15 PT: the producer warp (warp NW) only joins the barriers
  for (int i = tid; act && i < 32 * MW; i += NW * 32) s_mask[i] = 0u;
  __syncthreads();
  for (int p = tid; act && p < np; p += NW * 32) {''')
rep('''  __syncthreads();
  for (int e = warp; e < 32; e += NW) {
    int c = 0;''', '''  __syncthreads();
  for (int e = warp; act && e < 32; e += NW) {
    int c = 0;''')
rep('''  __syncthreads();
  for (int e = warp; e < 32; e += NW) {
    if (s_int[SI_CNT + e] == 0) continue;''', '''  __syncthreads();
  for (int e = warp; act && e < 32; e += NW) {
    if (s_int[SI_CNT + e] == 0) continue;''')

# LoadRing: PT members + consume
rep('''  static constexpr bool BK = (LH & 8) != 0;
  int tl, ss;''', '''  static constexpr bool BK = (LH & 8) != 0;
  static constexpr bool PT = (LH & 16) != 0;   // r15: CTA-wide stage ring, filled by the producer warp
  uint32_t pt_off, pt_soff, pt_stage;          // PT: this warp's codes / scales offset in a stage, stage bytes
  int tl, ss;''')
rep('''  DEV void consume_cpa(int slot, int lane, uint4 (&wv4)[RB][4], uint4 (&sc)[RB], bool wait = true, int use = 0) {
''', '''  DEV void consume_cpa(int slot, int lane, uint4 (&wv4)[RB][4], uint4 (&sc)[RB], bool wait = true, int use = 0) {
    if constexpr (PT) {   // r15: wait full[use % DSS] (phase use / DSS), read, release empty[use % DSS] (per thread)
      const uint32_t sl = (uint32_t)use % (uint32_t)DSS;
      mbar_wait(mbar + sl * 8u, ((uint32_t)use / (uint32_t)DSS) & 1u);
      const uint32_t base = sring + sl * pt_stage;
      const int g = lane >> 2, tig = lane & 3;
#pragma unroll
      for (int b = 0; b < RB; b++) {
#pragma unroll
        for (int j = 0; j < 4; j++) wv4[b][j] = lds128(base + pt_off + b * 2048 + j * 512 + lane * 16);
        sc[b] = lds128(base + pt_soff + b * 256 + (g * 2 + (tig >> 1)) * 16);
      }
      mbar_arrive(mbar + ((uint32_t)DSS + sl) * 8u);   // release semantics: the reads above are performed first
      return;
    }
''')

# producer
rep('''// x row pointers (lane's 8-element column offset included)''', '''// r15 PT producer (lane 0 of warp NW): this CTA's tasks in the consumers' order; stage u = (task u / NSS,
// super-step u % NSS) holds every k-slice's GB = RBG * RB row blocks as [GB x 2 KB codes][GB x 256 B scales] per k-slice.
// Source: IL2 blocks [e][rb/8][super-step][8 x 2 KB codes][8 x 256 B scales] (18 KB): GB == 8 -> one copy per k-slice.
template <int NW, int KS, int RB, int DSS>
DEV void pt_produce(const GemmArgs& a, const int* s_int, int my_nt, int NRBG, uint32_t ring, uint32_t bars) {
  constexpr int RBG = NW / KS, NSS = NSUP / KS, GB = RBG * RB;
  static_assert(GB <= 8 && 8 % GB == 0, "PT: a task's row blocks inside one IL2 group");
  constexpr uint32_t KSB = (uint32_t)GB * CPA_SLOT, STAGE = (uint32_t)KS * KSB;
  constexpr size_t BLK = 8 * CPA_SLOT;   // 18 KB
  const int G = gridDim.x;
  const char* wbase = reinterpret_cast<const char*>(a.wq);
  const size_t ngrp = (size_t)(a.nrb >> 3);
  int u = 0;
  for (int tl = 0; tl < my_nt; tl++) {
    const TaskInfo ti = decode_task(s_int, (int)blockIdx.x + tl * G, NRBG);
    const int rb0 = ti.rbg * GB;
    const char* gb = wbase + ((size_t)ti.e * ngrp + (size_t)(rb0 >> 3)) * (NSUP * BLK);
    const int j0 = rb0 & 7;
    for (int ss = 0; ss < NSS; ss++, u++) {
      const uint32_t sl = (uint32_t)u % (uint32_t)DSS;
      if (u >= DSS) mbar_wait(bars + ((uint32_t)DSS + sl) * 8u, ((uint32_t)u / (uint32_t)DSS - 1u) & 1u);
      const uint32_t full = bars + sl * 8u;
      mbar_expect_tx(full, STAGE);
      const uint32_t dst = ring + sl * STAGE;
#pragma unroll
      for (int k = 0; k < KS; k++) {
        const char* blk = gb + (size_t)(k * NSS + ss) * BLK;
        if (GB == 8) {
          bulk_g2s(dst + k * KSB, blk, (uint32_t)BLK, full);
        } else {
          bulk_g2s(dst + k * KSB, blk + j0 * 2048, (uint32_t)GB * 2048u, full);
          bulk_g2s(dst + k * KSB + GB * 2048, blk + 16384 + j0 * 256, (uint32_t)GB * 256u, full);
        }
      }
    }
  }
}

// x row pointers (lane's 8-element column offset included)''')

# task_body
rep('''  constexpr bool CX = CPA && XR == 2 && !((LH & 8) != 0);   // BK weights use mbarriers, the x ring keeps its groups''',
    '''  constexpr bool CX = CPA && XR == 2 && !((LH & 24) != 0);   // BK/PT weights use mbarriers, the x ring keeps its groups
  constexpr bool PT = (LH & 16) != 0;''')
rep('''  constexpr int UNR = (CPA && DSS > 2) ? 1 : ((U2 && !CPA) ? 2 * DSS : DSS);''',
    '''  constexpr int UNR = (CPA && (DSS > 2 || PT)) ? 1 : ((U2 && !CPA) ? 2 * DSS : DSS);''')
rep('''      if constexpr (PR == 2) {
        // lab probe: compute only (no weight loads after the prologue)
      } else if constexpr (U2 && !CPA) {''', '''      if constexpr (PR == 2) {
        // lab probe: compute only (no weight loads after the prologue)
      } else if constexpr (PT) {
        // r15: the producer warp refills the ring
      } else if constexpr (U2 && !CPA) {''')
rep('''            red[(((((ks - 1) * RBG + r) * RB + b) * NTS + n) * 4 + v) * 32 + lane] = acc[b][n][v];
    }
    __syncthreads();''', '''            red[(((((ks - 1) * RBG + r) * RB + b) * NTS + n) * 4 + v) * 32 + lane] = acc[b][n][v];
    }
    if constexpr (PT) named_bar(15, NW * 32);   // r15: the producer warp has left
    else __syncthreads();''')

# phase_start: PT consumers issue nothing
rep('''  constexpr int RBG = NW / KS, NSS = NSUP / KS;
  const int warp = threadIdx.x >> 5, r = warp % RBG, ks = warp / RBG, G = gridDim.x;
  ring.tl = 0;''', '''  constexpr int RBG = NW / KS, NSS = NSUP / KS;
  if constexpr ((LH & 16) != 0) return;   // r15 PT: the producer warp fills the ring
  const int warp = threadIdx.x >> 5, r = warp % RBG, ks = warp / RBG, G = gridDim.x;
  ring.tl = 0;''')

# phase_loop x ring slots
rep('''    constexpr int XSL = (CPA && XR == 2 && !(LH & 8)) ? DSS + 1 : (XR == 3 ? 3 : 2);''',
    '''    constexpr int XSL = (CPA && XR == 2 && !(LH & 24)) ? DSS + 1 : (XR == 3 ? 3 : 2);''')

# moe_gemm
rep('''template <int NW, int KS, int RB, int NT8, int DSSE, bool GATED, int MINB, bool SFGEN, bool ADAPT>
__global__ void __launch_bounds__(NW * 32, MINB) moe_gemm(GemmArgs a) {''',
    '''template <int NW, int KS, int RB, int NT8, int DSSE, bool GATED, int MINB, bool SFGEN, bool ADAPT>
__global__ void __launch_bounds__((NW + (DSSE / 2097152) % 2) * 32, MINB) moe_gemm(GemmArgs a) {''')
rep('''                   | (((DSSE / 1048576) % 2) << 3);   // r14: + 1048576: BK (TMA bulk weight ring, needs the CPA ring)''',
    '''                   | (((DSSE / 1048576) % 2) << 3)    // r14: + 1048576: BK (TMA bulk weight ring, needs the CPA ring)
                   | (((DSSE / 2097152) % 2) << 4);   // r15: + 2097152: PT (producer-warp TMA ring, IL2 layout)
  constexpr bool PT = (LH & 16) != 0;
  static_assert(!PT || (DSSB >= 16 && (LH & 4) && !(LH & 8)), "PT needs the stage ring (dss % 64 >= 16) and IL2, not BK");''')
rep('''  static_assert(DSS >= 1 && NSS % DSS == 0, "DSS must divide NSS");
  extern __shared__ __align__(16) unsigned char smem[];
  griddep_launch();''', '''  static_assert(DSS >= 1 && (PT || NSS % DSS == 0), "DSS must divide NSS");
  extern __shared__ __align__(16) unsigned char smem[];
  griddep_launch();''')
rep('''  build_routing<NW>(a.ids, bs, a.lstart, a.lcount, NT8, ADAPT, NRBG, s_mask, s_ids8, s_tok, s_int);
  const int T = s_int[SI_T];''', '''  build_routing<NW, PT>(a.ids, bs, a.lstart, a.lcount, NT8, ADAPT, NRBG, s_mask, s_ids8, s_tok, s_int);
  const int T = s_int[SI_T];''')
rep('''  if constexpr (CPA) {
    const size_t off = ((reinterpret_cast<size_t>(s_fred + NW * 8 + 8) - reinterpret_cast<size_t>(smem) + 15) & ~(size_t)15);
    ring.sring = (uint32_t)__cvta_generic_to_shared(smem + off) + (uint32_t)((threadIdx.x >> 5) * DSS * RB * CPA_SLOT);
  }''', '''  if constexpr (CPA) {
    const size_t off = ((reinterpret_cast<size_t>(s_fred + NW * 8 + 8) - reinterpret_cast<size_t>(smem) + 15) & ~(size_t)15);
    if constexpr (PT) ring.sring = (uint32_t)__cvta_generic_to_shared(smem + off);   // r15: one CTA-wide ring
    else
    ring.sring = (uint32_t)__cvta_generic_to_shared(smem + off) + (uint32_t)((threadIdx.x >> 5) * DSS * RB * CPA_SLOT);
  }
  if constexpr (PT) {   // r15: full[DSS] (count 1 + tx bytes) and empty[DSS] (count NW * 32) after the x ring
    constexpr int XSLB = XR == 0 ? 0 : (XR == 3 ? 3 : 2);
    size_t off = ((reinterpret_cast<size_t>(s_fred + NW * 8 + 8) - reinterpret_cast<size_t>(smem) + 15) & ~(size_t)15);
    off += (size_t)NW * DSS * RB * CPA_SLOT;
    if (XR) off = ((off + 15) & ~(size_t)15) + (size_t)(XR == 1 ? NW : KS) * XSLB * NT8 * 4096;
    off = (off + 15) & ~(size_t)15;
    ring.mbar = (uint32_t)__cvta_generic_to_shared(smem + off);
    if (threadIdx.x == 0) {
      for (int k = 0; k < DSS; k++) mbar_init(ring.mbar + 8u * k, 1u);
      for (int k = 0; k < DSS; k++) mbar_init(ring.mbar + 8u * (DSS + k), (uint32_t)(NW * 32));
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();   // barriers initialised before any wait / copy (all NW + 1 warps)
    const int w = threadIdx.x >> 5;
    if (w == NW) {
      if (lane == 0) pt_produce<NW, KS, RB, DSS>(a, s_int, my_nt, NRBG, ring.sring, ring.mbar);
      return;
    }
    constexpr int GB = RBG * RB;
    const int r = w % RBG, ks = w / RBG;
    ring.pt_stage = (uint32_t)(KS * GB * CPA_SLOT);
    ring.pt_off = (uint32_t)(ks * GB * CPA_SLOT + r * RB * 2048);
    ring.pt_soff = (uint32_t)(ks * GB * CPA_SLOT + GB * 2048 + r * RB * 256);
  }''')
rep('''    constexpr int XSLN = (CPA && XR == 2 && !(LH & 8)) ? DSS + 1 : (XR == 3 ? 3 : 2);''',
    '''    constexpr int XSLN = (CPA && XR == 2 && !(LH & 24)) ? DSS + 1 : (XR == 3 ? 3 : 2);''')
rep('''  if (MOE_FUSE && !GATED && a.fuse) fused_tail<NW>(a, s_int, s_ids8, s_tok, s_flag, s_fred, my_nt, NRBG);''',
    '''  if (MOE_FUSE && !GATED && !PT && a.fuse) fused_tail<NW>(a, s_int, s_ids8, s_tok, s_flag, s_fred, my_nt, NRBG);''')

# host
rep('''  const bool bk_ = (v.dss / 1048576) %% 2;
  const int xsl_ = (v.dss %% 64 >= 16 && xr_ == 2 && !bk_) ? (v.dss %% 64 - 16 + 1) : (xr_ == 3 ? 3 : 2);   // r14 CX: DSS + 1''',
    '''  const bool bk_ = (v.dss / 1048576) %% 2;
  const bool pt_ = (v.dss / 2097152) %% 2;
  const int xsl_ = (v.dss %% 64 >= 16 && xr_ == 2 && !bk_ && !pt_) ? (v.dss %% 64 - 16 + 1) : (xr_ == 3 ? 3 : 2);   // r14 CX: DSS + 1''')
rep('''  if (bk_) b = ((b + 15) & ~(size_t)15) + (size_t)v.nw * (v.dss %% 64 - 16) * 8;   // r14 BK mbarriers''',
    '''  if (bk_) b = ((b + 15) & ~(size_t)15) + (size_t)v.nw * (v.dss %% 64 - 16) * 8;   // r14 BK mbarriers
  if (pt_) b = ((b + 15) & ~(size_t)15) + (size_t)2 * (v.dss %% 64 - 16) * 8;      // r15 PT full + empty mbarriers''')
rep('''static void launch(const void* fn,''', '''static int nthreads(const Variant& v) { return (v.nw + (int)((v.dss / 2097152) %% 2)) * 32; }   // r15 PT: + producer warp

static void launch(const void* fn,''')
rep('''  C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, (const void*)v.fn, v.nw * 32, moe::smem_bytes(v, bs)));''',
    '''  C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, (const void*)v.fn, moe::nthreads(v), moe::smem_bytes(v, bs)));''')
rep('''  moe::launch((const void*)v.fn, (int)grid, v.nw * 32, moe::smem_bytes(v, a.bs), pdl,''',
    '''  moe::launch((const void*)v.fn, (int)grid, moe::nthreads(v), moe::smem_bytes(v, a.bs), pdl,''')

# ---------------------------------------------------------------------------------------------------------- BO
# r15 BO (dss + 4194304, LH bit 5): blocked task order -- CTA b runs tasks [b*q + min(b, rem), +my_nt) instead of
# b, b + G, b + 2G, ...: consecutive tasks of a CTA are consecutive row-block groups of the same expert tile, so the
# tile's x (8 tokens x 8 KB) is re-read from L1 instead of L2 (x L2 traffic ~0.44x the weight bytes at bs16/32)
rep("DEV TaskInfo decode_task(const int* s_int, int t, int NRBG) {",
    "// r15 BO: the CTA's tl-th task (blocked or strided order)\n"
    "template <int LH>\n"
    "DEV int task_of(const int* s_int, int tl, int G) {\n"
    "  if constexpr ((LH & 32) != 0) {\n"
    "    const int T = s_int[SI_T], b = (int)blockIdx.x;\n"
    "    const int q = T / G, rem = T - q * G;\n"
    "    return b * q + min(b, rem) + tl;\n"
    "  } else {\n"
    "    return (int)blockIdx.x + tl * G;\n"
    "  }\n"
    "}\n\n"
    "DEV TaskInfo decode_task(const int* s_int, int t, int NRBG) {")
rep("    const TaskInfo ti = decode_task(s_int, (int)blockIdx.x + tl_ * G, NRBG);",
    "    const TaskInfo ti = decode_task(s_int, task_of<LH>(s_int, tl_, G), NRBG);")
rep("    const TaskInfo ti = decode_task(s_int, (int)blockIdx.x + ptl * G, NRBG);",
    "    const TaskInfo ti = decode_task(s_int, task_of<LH>(s_int, ptl, G), NRBG);")
rep("template <int NW, int KS, int RB, int DSS>\nDEV void pt_produce(",
    "template <int NW, int KS, int RB, int DSS, int LH>\nDEV void pt_produce(")
rep("    const TaskInfo ti = decode_task(s_int, (int)blockIdx.x + tl * G, NRBG);\n    const int rb0 = ti.rbg * GB;",
    "    const TaskInfo ti = decode_task(s_int, task_of<LH>(s_int, tl, G), NRBG);\n    const int rb0 = ti.rbg * GB;")
rep("pt_produce<NW, KS, RB, DSS>(a, s_int, my_nt, NRBG, ring.sring, ring.mbar);",
    "pt_produce<NW, KS, RB, DSS, LH>(a, s_int, my_nt, NRBG, ring.sring, ring.mbar);")
rep("    const TaskInfo t0 = decode_task(s_int, (int)blockIdx.x, NRBG);",
    "    const TaskInfo t0 = decode_task(s_int, task_of<LH>(s_int, 0, G), NRBG);")
rep("    const TaskInfo ti = decode_task(s_int, (int)blockIdx.x + tl * G, NRBG);\n    const __nv_bfloat16* xpn[NT8];",
    "    const TaskInfo ti = decode_task(s_int, task_of<LH>(s_int, tl, G), NRBG);\n    const __nv_bfloat16* xpn[NT8];")
rep("      const TaskInfo tn = decode_task(s_int, (int)blockIdx.x + (tl + 1) * G, NRBG);",
    "      const TaskInfo tn = decode_task(s_int, task_of<LH>(s_int, tl + 1, G), NRBG);")
rep("                   | (((DSSE / 2097152) % 2) << 4);   // r15: + 2097152: PT (producer-warp TMA ring, IL2 layout)",
    "                   | (((DSSE / 2097152) % 2) << 4)    // r15: + 2097152: PT (producer-warp TMA ring, IL2 layout)\n"
    "                   | (((DSSE / 4194304) % 2) << 5);   // r15: + 4194304: BO (blocked task order)\n"
    "  constexpr bool BO = (LH & 32) != 0;")
rep("  const int my_nt = (T > (int)blockIdx.x) ? (T - (int)blockIdx.x + G - 1) / G : 0;",
    "  const int my_nt = BO ? (T / G + ((int)blockIdx.x < T % G ? 1 : 0))\n"
    "                       : ((T > (int)blockIdx.x) ? (T - (int)blockIdx.x + G - 1) / G : 0);")
rep("  if (MOE_FUSE && !GATED && !PT && a.fuse) fused_tail", "  if (MOE_FUSE && !GATED && !PT && !BO && a.fuse) fused_tail")

# ---------------------------------------------------------------------------------------------------------- PR 3
# r15 lab probe PR 3 (dss + 196608): weights only -- the weight stream exactly as in the kernel, no x loads / x ring
# copies (x registers stay constant), no dequant/MMA. vs PR 1 (weights + x) it prices the x path under the weight stream.
rep("      if constexpr (XR > 0) {\n        if constexpr (XR >= 2 && !CX) {",
    "      if constexpr (XR > 0 && PR != 3) {\n        if constexpr (XR >= 2 && !CX) {")
rep("""        uint4 xv[W];
        if constexpr (XR > 0) {
#pragma unroll
          for (int n = 0; n < W; n++) xv[n] = lds128(csl + n * 4096 + cc * 512);
        } else {""", """        uint4 xv[W];
        if constexpr (PR == 3) {
#pragma unroll
          for (int n = 0; n < W; n++) xv[n] = make_uint4((uint32_t)cabs, (uint32_t)cc, 0u, 0u);
        } else if constexpr (XR > 0) {
#pragma unroll
          for (int n = 0; n < W; n++) xv[n] = lds128(csl + n * 4096 + cc * 512);
        } else {""")
rep("""        if (XR > 0) {
        } else if (cc + XD < 8 || !last_ss) {""", """        if (XR > 0 || PR == 3) {
        } else if (cc + XD < 8 || !last_ss) {""")
rep("        if constexpr (PR == 1) {   // lab probe: loads only",
    "        if constexpr (PR == 1 || PR == 3) {   // lab probe: loads only")

# ---------------------------------------------------------------------------------------------------------- BR
# r15 BR (dss + 8388608 * br, br 1..3 -> R = 2/4/8; LH bits 6-7): R-interleaved task order -- rounds of G*R tasks, CTA b
# runs tasks round*G*R + b*R + 0..R-1 (R consecutive row-block groups of one expert tile back to back: x re-read from
# L1 R-1 times out of R) while the GPU's concurrent window stays G*R consecutive tasks; the last partial round is
# strided as before (same tail as the default order)
rep("""  if constexpr ((LH & 32) != 0) {
    const int T = s_int[SI_T], b = (int)blockIdx.x;
    const int q = T / G, rem = T - q * G;
    return b * q + min(b, rem) + tl;
  } else {""", """  constexpr int BRS = (LH >> 6) & 3;
  if constexpr (BRS != 0) {
    constexpr int R = 1 << BRS;
    const int T = s_int[SI_T], b = (int)blockIdx.x;
    const int NR = T / (G * R);
    if (tl < NR * R) return (tl / R) * G * R + b * R + (tl % R);
    return NR * G * R + b + (tl - NR * R) * G;
  } else if constexpr ((LH & 32) != 0) {
    const int T = s_int[SI_T], b = (int)blockIdx.x;
    const int q = T / G, rem = T - q * G;
    return b * q + min(b, rem) + tl;
  } else {""")
rep("""                   | (((DSSE / 4194304) % 2) << 5);   // r15: + 4194304: BO (blocked task order)
  constexpr bool BO = (LH & 32) != 0;""", """                   | (((DSSE / 4194304) % 2) << 5)    // r15: + 4194304: BO (blocked task order)
                   | (((DSSE / 8388608) % 4) << 6);   // r15: + 8388608 * br: BR (R = 2^br interleaved task order)
  constexpr int BRS = (LH >> 6) & 3;
  constexpr bool BO = (LH & 32) != 0 || BRS != 0;
  static_assert(!((LH & 32) != 0 && BRS != 0), "BO or BR, not both");""")
rep("""  const int my_nt = BO ? (T / G + ((int)blockIdx.x < T % G ? 1 : 0))
                       : ((T > (int)blockIdx.x) ? (T - (int)blockIdx.x + G - 1) / G : 0);""",
    """  int my_nt = (LH & 32) ? (T / G + ((int)blockIdx.x < T % G ? 1 : 0))
                        : ((T > (int)blockIdx.x) ? (T - (int)blockIdx.x + G - 1) / G : 0);
  if constexpr (BRS != 0) {
    constexpr int R = 1 << BRS;
    const int NR = T / (G * R), T2 = T - NR * G * R;
    my_nt = NR * R + ((T2 > (int)blockIdx.x) ? (T2 - (int)blockIdx.x + G - 1) / G : 0);
  }""")

# ---------------------------------------------------------------------------------------------------------- LAB
# r15 lab stream kernel (MOE_LAB, default off): plain contiguous streaming read of the active experts' packed codes
# (C CTAs per expert, each a contiguous 1/C slice; 256 threads x U x 16 B in flight per CTA) = the reference DRAM rate
# for the exact bytes K1/K2 read
rep("#ifndef MOE_FUSE\n", "#ifndef MOE_LAB\n#define MOE_LAB 0     // lab only: contiguous streaming reference kernel\n#endif\n#ifndef MOE_FUSE\n")
rep("""}  // namespace moe
\"\"\"

# Host side""", """#if MOE_LAB
template <int U>
__global__ void __launch_bounds__(256) lab_stream_k(const uint4* __restrict__ w, const int* __restrict__ el, int C,
                                                    long long ev, unsigned* out) {
  const int e = __ldg(el + blockIdx.x / C), c = blockIdx.x % C;
  const long long per = ev / C;
  const uint4* p = w + (long long)e * ev + (long long)c * per;
  uint32_t acc = 0;
  for (long long i = threadIdx.x; i < per; i += 256LL * U) {
    uint4 v[U];
#pragma unroll
    for (int k = 0; k < U; k++) v[k] = (i + 256LL * k < per) ? ldg_w(p + i + 256LL * k) : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
    for (int k = 0; k < U; k++) acc ^= v[k].x ^ v[k].y ^ v[k].z ^ v[k].w;
  }
  if (acc == 0x9e3779b9u) out[0] = acc;
}
#endif
}  // namespace moe
\"\"\"

# Host side""")
rep("""void combine(torch::Tensor ids, torch::Tensor topw,""", """#if MOE_LAB
void lab_stream(torch::Tensor w, torch::Tensor el, int64_t ev, int64_t C, int64_t u, torch::Tensor out) {
  const uint4* wp = reinterpret_cast<const uint4*>(w.data_ptr());
  const int* ep = el.data_ptr<int>();
  unsigned* op = reinterpret_cast<unsigned*>(out.data_ptr());
  const int grid = (int)(el.size(0) * C);
  auto st = at::cuda::getCurrentCUDAStream();
  if (u == 4) moe::lab_stream_k<4><<<grid, 256, 0, st>>>(wp, ep, (int)C, (long long)ev, op);
  else if (u == 8) moe::lab_stream_k<8><<<grid, 256, 0, st>>>(wp, ep, (int)C, (long long)ev, op);
  else moe::lab_stream_k<16><<<grid, 256, 0, st>>>(wp, ep, (int)C, (long long)ev, op);
  C10_CUDA_CHECK(cudaGetLastError());
}
#endif

void combine(torch::Tensor ids, torch::Tensor topw,""")
rep('''m.def("mega", &mega);''', '''m.def("mega", &mega);
#if MOE_LAB
m.def("lab_stream", &lab_stream);
#endif''')

open("moe_cuda_src_r15.py", "w").write(src)
print("wrote moe_cuda_src_r15.py")
