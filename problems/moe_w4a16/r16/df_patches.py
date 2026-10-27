# r16 DF patch list: executed by r16/make_src_r16.py apply() with rep(old, new, count=1) in scope
rep('module only while developing; the candidates inline it before a check).\n',
    'module only while developing; the candidates inline it before a check).\n'
    'r16 DF (a.dflow): K1 releases per-expert counters, K2 acquire-polls them per task instead of\n'
    'griddepcontrol.wait, K3 resets them (DESIGN_r9 S3-lite).\n', count=-1)

# ---- args
rep('  unsigned long long* tim;   // MOE_TIM: [grid][4] start, end, tasks, smid\n};',
    '  unsigned long long* tim;   // MOE_TIM: [grid][4] start, end, tasks, smid\n'
    '  int* rdy;                  // r16 DF: [32] per-local-expert counters of finished K1 tasks (zero between calls)\n'
    '  int dflow;                 // r16 DF: bit 0 on; bit 1 K1 releases per warp (else per task group)\n'
    '  int k1nt8, k1adapt, k1nrbg; // r16 DF (K2): K1 tiling -> releases each expert gets\n'
    '  int dfl;                   // r16 DFz (K1): lazy flush window (the last dfl tasks of a CTA flush its pending counts)\n};')

# ---- release / acquire helpers
rep('DEV float4 ld_dep_f4(const float4* p) {',
    '''// r16 DF: release (K1, after a task's inter stores) / acquire (K2, before its first inter load of a task)
DEV void red_release_add(int* p, int v) {
  asm volatile("red.release.gpu.global.add.s32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
DEV void red_relaxed_add(int* p, int v) {
  asm volatile("red.relaxed.gpu.global.add.s32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
DEV void fence_acq_rel_gpu() { asm volatile("fence.acq_rel.gpu;" ::: "memory"); }
DEV int ld_acquire_gpu(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
DEV int ld_relaxed_gpu(const int* p) {
  int v;
  asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
// every lane: returns once *p >= need, through an acquire load that read such a value (the counter only grows
// within a call). Spins with relaxed loads (no L1 invalidation per iteration), one acquire at the end.
DEV void wait_ready(const int* p, int need) {
#if defined(MOE_DFNOPOLL) && MOE_DFNOPOLL
  return;   // local negative control only: no wait (the slow-producer test must then fail)
#endif
  if (ld_acquire_gpu(p) >= need) return;
#if defined(MOE_DFDBG) && MOE_DFDBG
  long long it = 0;
#endif
  do {
    __nanosleep(128);
#if defined(MOE_DFDBG) && MOE_DFDBG
    if (++it > (1ll << 24)) __trap();   // local debug build: a lost release traps instead of hanging
#endif
  } while (ld_relaxed_gpu(p) < need);
  (void)ld_acquire_gpu(p);
}
DEV float4 ld_dep_f4(const float4* p) {''')

rep('struct TaskInfo { int e, rbg, tt, tb, cnt, w; };',
    '''struct TaskInfo { int e, rbg, tt, tb, cnt, w; };

// r16 DF (K2): K1 releases expert e gets = its K1 tile count (K1's NT8 / adaptive width rule) x K1 row-block groups
DEV int k1_need(const GemmArgs& a, const int* s_int, int e) {
  const int c = s_int[SI_CNT + e];
  int w = a.k1nt8;
  if (a.k1adapt) w = min(w, c <= 8 ? 1 : (c <= 16 ? 2 : 4));
  return ((c + 8 * w - 1) / (8 * w)) * a.k1nrbg;
}''')

# ---- task_body: poll the next task's expert before its first (cross-task) inter load
rep('''      if constexpr (PR == 2) {
        // lab probe: compute only (no weight loads after the prologue)''', '''      if (DF && GATED && rel_e >= 0 && ss0 + i == 1) {
        // r16 DF REL2 (a.dflow & 8): the previous task's per-warp release, deferred to super-step 1 of this task (its
        // stage consumed, the next not yet issued, the previous epilogue's stores acknowledged by now) so the release's
        // MEMBAR waits on little beyond what the warp waits for anyway
        __syncwarp();
        if (lane == 0) red_release_add(a.rdy + rel_e, 1);
      }
      if constexpr (PR == 2) {
        // lab probe: compute only (no weight loads after the prologue)''')
rep('''      constexpr int XSL = CX ? DSS + 1 : (XR == 3 ? 3 : 2);   // x ring slots (lookahead XSL - 1 super-steps)
''', '''      constexpr int XSL = CX ? DSS + 1 : (XR == 3 ? 3 : 2);   // x ring slots (lookahead XSL - 1 super-steps)
      if (DF && !GATED && a.dflow && tl + 1 < my_nt) {   // r16 DF: the next task's inter rows are read from here on
        const bool first_x = (XR > 0 && PR != 3) ? (ss0 + i + XSL - 1 == NSS) : last_ss;
        if (first_x) {
          const int pe = decode_task(s_int, task_of<LH>(s_int, tl + 1, G), NRBG).e;
          if (pe != ti.e) wait_ready(a.rdy + pe, k1_need(a, s_int, pe));   // same expert: acquired already
        }
      }
''')

# ---- phase_loop: first task's poll, next task's expert, K1 release
rep('''  uint4 xc[XD][NT8];
  if constexpr (XR > 0) {   // x ring: super-steps 0 .. XSL-2 of the first task into slots 0 .. XSL-2 (NSS >= 2)''',
    '''  if (DF && !GATED && a.dflow) {   // r16 DF: the x prologue below reads the first task's inter rows
    const TaskInfo t0 = decode_task(s_int, task_of<LH>(s_int, 0, G), NRBG);
    wait_ready(a.rdy + t0.e, k1_need(a, s_int, t0.e));
  }
  uint4 xc[XD][NT8];
  if constexpr (XR > 0) {   // x ring: super-steps 0 .. XSL-2 of the first task into slots 0 .. XSL-2 (NSS >= 2)''')
rep('''    const __nv_bfloat16* xpn[NT8];
    if (tl + 1 < my_nt) {
      const TaskInfo tn = decode_task(s_int, task_of<LH>(s_int, tl + 1, G), NRBG);
      setup_xp<NT8, GATED>(a, s_tok, tn, lane, xpn);
    } else {''', '''    const __nv_bfloat16* xpn[NT8];
    if (tl + 1 < my_nt) {
      const TaskInfo tn = decode_task(s_int, task_of<LH>(s_int, tl + 1, G), NRBG);
      setup_xp<NT8, GATED>(a, s_tok, tn, lane, xpn);
    } else {''')
rep('''#pragma unroll
    for (int n = 0; n < NT8; n++) xp[n] = xpn[n];
    if (MOE_W2PF && GATED && tl == pf_after) prefetch_next_gemm<NW>(a, s_int);''',
    '''#pragma unroll
    for (int n = 0; n < NT8; n++) xp[n] = xpn[n];
    if (MOE_W2PF && GATED && tl == pf_after) prefetch_next_gemm<NW>(a, s_int);''')

rep('''  for (int tl = 0; tl < my_nt; tl++) {
    const TaskInfo ti = decode_task(s_int, task_of<LH>(s_int, tl, G), NRBG);
    const __nv_bfloat16* xpn[NT8];''', '''  int rel_e = -1;   // r16 DF REL2: this warp's pending (deferred) release (ks == 0 warps)
  for (int tl = 0; tl < my_nt; tl++) {
    const TaskInfo ti = decode_task(s_int, task_of<LH>(s_int, tl, G), NRBG);
#if defined(MOE_DFSLOW) && MOE_DFSLOW
    if (DF && GATED && a.dflow && (blockIdx.x % 5) == 2) __nanosleep(40000);   // local test only: slow producer CTAs
#endif
    const __nv_bfloat16* xpn[NT8];''')

# ---- K2: no griddepcontrol.wait in DF mode
rep('  if (a.pdl) griddep_wait();\n', '  if (a.pdl && !(DFC && !GATED && a.dflow)) griddep_wait();   // r16 DF: K2 polls per task instead\n')

# ---- K3: reset the counters after its PDL wait (K2 complete => every K1 release happened)
rep('__nv_bfloat16* __restrict__ out, int lstart, int lcount) {',
    '__nv_bfloat16* __restrict__ out, int lstart, int lcount,\n'
    '                                                   int* __restrict__ rdy) {')
rep('  if (PDLWAIT) griddep_wait();\n  float z[8][8];',
    '  if (PDLWAIT) griddep_wait();\n'
    '  if (rdy != nullptr && t == 0 && tid < 32) rdy[tid] = 0;   // r16 DF: counters back to zero for the next call\n'
    '  float z[8][8];')

# ---- host
rep('''          torch::Tensor fout) {
  const moe::Variant& v = moe::VARIANTS[vi];''', '''          torch::Tensor fout, int64_t dflow, torch::Tensor rdy, int64_t k1nt8, int64_t k1adapt, int64_t k1nrbg,
          int64_t dfl) {
  const moe::Variant& v = moe::VARIANTS[vi];''')
rep('  a.tim = g_tim;\n', '  a.tim = g_tim;\n'
    '  a.dflow = (int)dflow;\n'
    '  a.rdy = dflow ? rdy.data_ptr<int>() : nullptr;\n'
    '  a.k1nt8 = (int)k1nt8;\n  a.k1adapt = (int)k1adapt;\n  a.k1nrbg = (int)k1nrbg;\n  a.dfl = (int)dfl;\n')
rep('  a.tim = nullptr;\n', '  a.tim = nullptr;\n  a.dflow = 0;\n  a.rdy = nullptr;\n  a.k1nt8 = a.k1adapt = a.k1nrbg = a.dfl = 0;\n')
rep('int64_t lstart, int64_t lcount, bool pdl) {', 'int64_t lstart, int64_t lcount, bool pdl, torch::Tensor rdy, int64_t nrdy) {')
rep('void* args[] = {(void*)&ip, (void*)&tp, (void*)&yp, (void*)&np_, (void*)&op, &ls, &lc};',
    'int* rp = nrdy ? rdy.data_ptr<int>() : nullptr;\n'
    '  void* args[] = {(void*)&ip, (void*)&tp, (void*)&yp, (void*)&np_, (void*)&op, &ls, &lc, (void*)&rp};')



rep('''    if (MOE_W2PF && GATED && tl == pf_after) prefetch_next_gemm<NW>(a, s_int);
  }
}''', '''    if (MOE_W2PF && GATED && tl == pf_after) prefetch_next_gemm<NW>(a, s_int);
  }
  if (DF && GATED && rel_e >= 0) {   // r16 DF REL2: the last task's deferred release
    __syncwarp();
    if (lane == 0) red_release_add(a.rdy + rel_e, 1);
  }
}''')

# ---- DF code only in DF-capable builds of a variant: dss + 33554432 (template DF of task_body / phase_loop)
rep('''          bool CPA = false, int XD = 1, int XR = 0, int U2 = 0, int LH = 0, int PR = 0>
DEV void task_body(''', '''          bool CPA = false, int XD = 1, int XR = 0, int U2 = 0, int LH = 0, int PR = 0, int DF = 0>
DEV void task_body(''')
rep('const __nv_bfloat16* const (&xpn)[NTS], uint4 (&xc)[XD][NTS], uint32_t xring = 0) {',
    'const __nv_bfloat16* const (&xpn)[NTS], uint4 (&xc)[XD][NTS], uint32_t xring = 0,\n'
    '                   int rel_e = -1) {')
rep('''          int XD = 1, int XR = 0, int U2 = 0, int LH = 0, int PR = 0>
DEV void phase_loop(''', '''          int XD = 1, int XR = 0, int U2 = 0, int LH = 0, int PR = 0, int DF = 0>
DEV void phase_loop(''')
rep('U2, LH, PR>(a, s_int, s_tok, s_red, s_lut, ring, ti, tl, my_nt, G, NRBG, r, ks, lane, xp, xpn, xc, xring);',
    'U2, LH, PR, DF>(a, s_int, s_tok, s_red, s_lut, ring, ti, tl, my_nt, G, NRBG, r, ks, lane, xp, xpn, xc, xring, rel_e);', count=4)
rep('  constexpr int PR = (DSSE / 65536) % 4;                     // r14 lab probe: + 65536 loads only, + 131072 compute only\n',
    '  constexpr int PR = (DSSE / 65536) % 4;                     // r14 lab probe: + 65536 loads only, + 131072 compute only\n'
    '  constexpr int DFC = (DSSE / 33554432) % 2;   // r16: + 33554432 = DF-capable build (a.dflow honoured; else compiled out)\n')
rep('phase_loop<NW, KS, RB, NT8, DSS, GATED, SFGEN, ADAPT, XLD, false, CPA, XD, XR, U2, LH, PR>(',
    'phase_loop<NW, KS, RB, NT8, DSS, GATED, SFGEN, ADAPT, XLD, false, CPA, XD, XR, U2, LH, PR, DFC>(')

# ---- the release at task_body's tail (after the epilogue stores: accumulators dead, low register pressure);
# task_body returns the expert whose release is deferred (REL2), else -1
rep('DEV void task_body(const GemmArgs& a,', 'DEV int task_body(const GemmArgs& a,')
rep('''  }
}

template <int NW, int KS, int RB, int DSS, bool CPA = false, bool PRE = false, int LH = 0>
DEV void phase_start(''', '''  }
  if (DF && GATED && a.dflow && ks == 0) {   // r16 DF: this warp stored its part of the task's inter rows
    if (a.dflow & 16) {
      // r16 DFz: lazy flush. Warp 0 counts finished tasks per expert in shared memory (the fused-combine flag area,
      // unused in K1); only in the CTA's last a.dfl tasks does it release: one fence.acq_rel.gpu by warp 0, then a
      // relaxed add of every pending count (lane = local expert). Experts finished early are needed by K2 only after
      // K2 CTAs start (in K1's tail), so one flush ~a.dfl tasks before the CTA's end keeps them in time.
      named_bar(14, RBG * 32);   // every ks == 0 warp's inter stores of this task precede warp 0's fence below
      if (threadIdx.x < 32) {
        int* s_pend = reinterpret_cast<int*>(
            (reinterpret_cast<size_t>(reinterpret_cast<const uint8_t*>(s_tok + ((a.bs * 8 + 7) & ~7)) + a.bs * 8) + 15) & ~(size_t)15);
        if (lane == 0) s_pend[ti.e] += 1;
        if (tl >= my_nt - max(a.dfl, 1)) {   // the last task always flushes
          __syncwarp();
          const int c = s_pend[lane];
          fence_acq_rel_gpu();
          if (c) {
            red_relaxed_add(a.rdy + lane, c);
            s_pend[lane] = 0;
          }
        }
        __syncwarp();
      }
      return -1;
    }
    if (a.dflow & 8) return ti.e;           // REL2: released in super-step 1 of the next task (or after the loop)
    if (a.dflow & 2) {
      __syncwarp();
      if (lane == 0) red_release_add(a.rdy + ti.e, 1);
    } else {
      named_bar(14, RBG * 32);
      if (threadIdx.x == 0) red_release_add(a.rdy + ti.e, 1);
    }
  }
  return -1;
}

template <int NW, int KS, int RB, int DSS, bool CPA = false, bool PRE = false, int LH = 0>
DEV void phase_start(''')
rep('      task_body<NT8, NT8, NW,', '      rel_e = task_body<NT8, NT8, NW,')
rep('      task_body<1, NT8, NW,', '      rel_e = task_body<1, NT8, NW,')
rep('      task_body<(NT8 >= 4 ? 4 : 1), NT8, NW,', '      rel_e = task_body<(NT8 >= 4 ? 4 : 1), NT8, NW,')
rep('      task_body<(NT8 >= 2 ? 2 : 1), NT8, NW,', '      rel_e = task_body<(NT8 >= 2 ? 2 : 1), NT8, NW,')

# ---- DFz: zero warp 0's pending counts (s_flag area, unused in K1) before the first task
rep('''  const int T = s_int[SI_T];
  const int G = gridDim.x;''', '''  const int T = s_int[SI_T];
  const int G = gridDim.x;
  if (DFC && GATED && threadIdx.x < 32) s_flag[threadIdx.x] = 0;   // r16 DFz pending counts (warp 0 only uses them)''')
