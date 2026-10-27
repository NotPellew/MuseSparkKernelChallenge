# r16 DQ patch list (on top of DF): K2 dynamic task queue (a.dflow bit 2, only with DF bit 0). Task 0 of CTA b = b
# (static), every later task comes from a global counter (rdy[32], zeroed by K3 with the DF counters) in expert-major
# order, grabbed two tasks ahead (the ring and the cross-task x prefetch need task tl + 1 during task tl): thread 0
# issues the atomic at the start of task tl and publishes the id for tl + 2 at its end (one __syncthreads per task).
# Executed by r16/make_src_r16.py apply(..., dq=True) with rep(old, new, count=1) in scope.
rep('constexpr int SI_CNT = 0, SI_TOKB = 32, SI_ACTE = 65, SI_ACTTB = 97, SI_NACT = 130, SI_T = 131, SI_ACTW = 132, SI_N = 164;',
    'constexpr int SI_CNT = 0, SI_TOKB = 32, SI_ACTE = 65, SI_ACTTB = 97, SI_NACT = 130, SI_T = 131, SI_ACTW = 132;\n'
    'constexpr int SI_DQ = 164, SI_TQ = 165, SI_N = 172;   // r16 DQ: dynamic-queue flag, task ids of tl % 4 (+ pad)')

rep('''  } else {
    return (int)blockIdx.x + tl * G;
  }
}''', '''  } else {
    if (s_int[SI_DQ]) return s_int[SI_TQ + (tl & 3)];   // r16 DQ (K2): published task ids
    return (int)blockIdx.x + tl * G;
  }
}''')

rep('''  init_lut<SFGEN>(s_lut, NW * 32);
  build_routing<NW, PT>(''', '''  init_lut<SFGEN>(s_lut, NW * 32);
  const bool dq = DFC && !GATED && (a.dflow & 5) == 5 && !PT && !BO && DSS <= NSS;   // r16 DQ: K2 dynamic task queue (with DF; ring <= 1 task ahead)
  if (threadIdx.x == 0) {   // visible after build_routing's barriers
    s_int[SI_DQ] = dq ? 1 : 0;
    s_int[SI_TQ] = (int)blockIdx.x;
  }
  build_routing<NW, PT>(''')
rep('''  int my_nt = (LH & 32) ? (T / G + ((int)blockIdx.x < T % G ? 1 : 0))
                        : ((T > (int)blockIdx.x) ? (T - (int)blockIdx.x + G - 1) / G : 0);''',
    '''  int my_nt = (LH & 32) ? (T / G + ((int)blockIdx.x < T % G ? 1 : 0))
                        : ((T > (int)blockIdx.x) ? (T - (int)blockIdx.x + G - 1) / G : 0);
  if (dq) my_nt = (T > (int)blockIdx.x) ? 1 : 0;   // r16 DQ: the rest is grabbed in phase_loop''')

# phase_loop: first grab (task 1) before the first-task poll; per task: grab tl + 2 at the start, publish at the end
rep('''  if (DF && !GATED && a.dflow) {   // r16 DF: the x prologue below reads the first task's inter rows''',
    '''  const bool dq = DF && !GATED && s_int[SI_DQ];
  if (dq) {   // r16 DQ: task 1 now (one atomic round trip per CTA), later ones two tasks ahead
    if (threadIdx.x == 0) {
      const int t1 = atomicAdd(a.rdy + 32, 1) + G;
      const_cast<int*>(s_int)[SI_TQ + 1] = t1 < s_int[SI_T] ? t1 : -1;
    }
    __syncthreads();
    if (s_int[SI_TQ + 1] >= 0) my_nt = 2;
  }
  if (DF && !GATED && a.dflow) {   // r16 DF: the x prologue below reads the first task's inter rows''')
rep('''  for (int tl = 0; tl < my_nt; tl++) {
    const TaskInfo ti = decode_task(s_int, task_of<LH>(s_int, tl, G), NRBG);
#if defined(MOE_DFSLOW)''',
    '''  for (int tl = 0; tl < my_nt; tl++) {
    const TaskInfo ti = decode_task(s_int, task_of<LH>(s_int, tl, G), NRBG);
    int dq_next = -1;   // r16 DQ: task tl + 2 (atomic issued now, its value used after this task)
    if (dq && threadIdx.x == 0 && tl + 1 < my_nt) dq_next = atomicAdd(a.rdy + 32, 1) + G;
#if defined(MOE_DFSLOW)''')
rep('''#pragma unroll
    for (int n = 0; n < NT8; n++) xp[n] = xpn[n];
    if (MOE_W2PF && GATED && tl == pf_after) prefetch_next_gemm<NW>(a, s_int);''',
    '''    if (dq) {   // r16 DQ: publish task tl + 2 (read by the ring / x prefetch during task tl + 1)
      if (threadIdx.x == 0) const_cast<int*>(s_int)[SI_TQ + ((tl + 2) & 3)] = (dq_next >= 0 && dq_next < s_int[SI_T]) ? dq_next : -1;
      __syncthreads();
      if (s_int[SI_TQ + ((tl + 2) & 3)] >= 0) my_nt = tl + 3;
    }
#pragma unroll
    for (int n = 0; n < NT8; n++) xp[n] = xpn[n];
    if (MOE_W2PF && GATED && tl == pf_after) prefetch_next_gemm<NW>(a, s_int);''')

# K3 zeroes the queue counter too
rep('  if (rdy != nullptr && t == 0 && tid < 32) rdy[tid] = 0;', '  if (rdy != nullptr && t == 0 && tid < 33) rdy[tid] = 0;   // + r16 DQ queue counter rdy[32]')
