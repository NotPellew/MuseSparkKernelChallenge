# r17 DFL = lean DFz build (dss + 2 * 33554432 -> template DF == 2), applied on top of moe_cuda_src_r16.py by
# r17/make_src_r17.py with rep(old, new, count=1) in scope. DF == 2 compiles only the lazy-flush release into K1:
# - no REL2 test / rel_e register in the K1 super-step loop (DF == 1 only);
# - no per-task code in K1 outside the CTA's last a.dfl tasks;
# - warp 0 precomputes, before the task loop, the per-expert task counts each flush releases (lane = local expert;
#   flush 0 = tasks 0 .. t_first, flush k = task t_first + k) into the K1-unused fused-combine flag area;
# - in each flush task (CTA-uniform), after task_body: __syncthreads (every warp's inter stores of this and all
#   earlier tasks before warp 0's fence; placed in phase_loop by all warps, the placement that keeps the sm_90 K1
#   register allocation equal to the board's: no spill in the super-step loop), warp 0: one fence.acq_rel.gpu,
#   relaxed adds of its precomputed counts.
# K2 / K3 code is the same as DF == 1 (acquire-poll per expert change, K3 reset).

rep('  constexpr int DFC = (DSSE / 33554432) % 2;   // r16: + 33554432 = DF-capable build (a.dflow honoured; else compiled out)\n',
    '  constexpr int DFC = (DSSE / 33554432) % 4;   // r16: + 33554432 = DF-capable build (a.dflow honoured; else compiled out)\n'
    '                                               // r17: + 2 * 33554432 = lean DFz-only build (DF == 2)\n'
    '  static_assert(DFC <= 3 && !(DFC >= 2 && PT), "DF build flavour (DFL needs every warp in phase_loop)");\n'
    '  // r17 DFE (DF == 3, dss + 3 * 33554432): DFL with an unbounded flush window (FL may exceed NW): flush 0 releases\n'
    '  // the precomputed counts of tasks 0 .. t_first, each later flush recomputes its own task\'s expert\n')
rep('      if (DF && GATED && rel_e >= 0 && ss0 + i == 1) {', '      if (DF == 1 && GATED && rel_e >= 0 && ss0 + i == 1) {')
rep('  if (DF && GATED && a.dflow && ks == 0) {   // r16 DF: this warp stored its part of the task\'s inter rows\n',
    '  if (DF == 1 && GATED && a.dflow && ks == 0) {   // r16 DF: this warp stored its part of the task\'s inter rows\n')
rep('''  if (DF && GATED && rel_e >= 0) {   // r16 DF REL2: the last task's deferred release''',
    '''  if (DF == 1 && GATED && rel_e >= 0) {   // r16 DF REL2: the last task's deferred release''')
rep('''#pragma unroll
    for (int n = 0; n < NT8; n++) xp[n] = xpn[n];
    if (MOE_W2PF && GATED && tl == pf_after) prefetch_next_gemm<NW>(a, s_int);
  }''', '''#pragma unroll
    for (int n = 0; n < NT8; n++) xp[n] = xpn[n];
    if (MOE_W2PF && GATED && tl == pf_after) prefetch_next_gemm<NW>(a, s_int);
    if (DF == 2 && GATED && a.dflow) {   // r17 DFL: lazy flush in the CTA's last a.dfl tasks (CTA-uniform)
      const int t_first = max(my_nt - min(max(a.dfl, 1), NW), 0);
      if (tl >= t_first) {
        __syncthreads();   // every warp's inter stores of tasks 0 .. tl precede warp 0's fence
        if (threadIdx.x < 32) {
          const int* s_cnt = reinterpret_cast<const int*>(
              (reinterpret_cast<size_t>(reinterpret_cast<const uint8_t*>(s_tok + ((a.bs * 8 + 7) & ~7)) + a.bs * 8) + 15) & ~(size_t)15);
          const int c = s_cnt[(tl - t_first) * 32 + lane];
          fence_acq_rel_gpu();
          if (c) red_relaxed_add(a.rdy + lane, c);
        }
      }
    }
    if (DF == 3 && GATED && a.dflow) {
      // r17 DFE: flush window FL = a.dfl & 255 (unbounded: >= my_nt = from the first task), stride ST = a.dfl >> 8
      // (>= 1): flushes at t_first, t_first + ST, ... and the last task; each releases the tasks since the previous one
      const int st = max(a.dfl >> 8, 1);
      const int t_first = max(my_nt - max(a.dfl & 255, 1), 0);
      if (tl >= t_first && ((tl - t_first) % st == 0 || tl == my_nt - 1)) {
        __syncthreads();   // every warp's inter stores of tasks 0 .. tl precede warp 0's fence
        if (threadIdx.x < 32) {
          int c = 0;
          if (tl == t_first) {
            const int* s_cnt = reinterpret_cast<const int*>(
                (reinterpret_cast<size_t>(reinterpret_cast<const uint8_t*>(s_tok + ((a.bs * 8 + 7) & ~7)) + a.bs * 8) + 15) & ~(size_t)15);
            c = s_cnt[lane];
          } else {
            const int prev = t_first + st * ((tl - 1 - t_first) / st);   // the previous flush
            for (int t = prev + 1; t <= tl; t++)
              c += (decode_task(s_int, task_of<LH>(s_int, t, G), NRBG).e == lane) ? 1 : 0;
          }
          fence_acq_rel_gpu();
          if (c) red_relaxed_add(a.rdy + lane, c);
        }
      }
    }
  }''')
rep('  if (DFC && GATED && threadIdx.x < 32) s_flag[threadIdx.x] = 0;   // r16 DFz pending counts (warp 0 only uses them)\n',
    '  if (DFC == 1 && GATED && threadIdx.x < 32) s_flag[threadIdx.x] = 0;   // r16 DFz pending counts (warp 0 only uses them)\n')
rep('''    my_nt = NR * R + ((T2 > (int)blockIdx.x) ? (T2 - (int)blockIdx.x + G - 1) / G : 0);
  }
''', '''    my_nt = NR * R + ((T2 > (int)blockIdx.x) ? (T2 - (int)blockIdx.x + G - 1) / G : 0);
  }
  if (DFC == 3 && GATED && a.dflow && threadIdx.x < 32) {
    // r17 DFE: lane = local expert: this CTA's tasks 0 .. t_first of that expert (released by the first flush)
    const int t_first = max(my_nt - max(a.dfl & 255, 1), 0);
    int c = 0;
    for (int t = 0; t <= t_first && t < my_nt; t++)
      c += (decode_task(s_int, task_of<LH>(s_int, t, G), NRBG).e == (int)threadIdx.x) ? 1 : 0;
    s_flag[threadIdx.x] = c;
  }
  if (DFC == 2 && GATED && a.dflow && threadIdx.x < 32) {
    // r17 DFL: lane = local expert: per flush k (k < NW, inside the NW * 32 + 4 flag ints) the number of this CTA's
    // tasks of that expert it releases (k = 0: tasks 0 .. t_first; k > 0: task t_first + k). Read by warp 0 only.
    const int t_first = max(my_nt - min(max(a.dfl, 1), NW), 0);
    int c = 0;
    for (int t = 0; t <= t_first && t < my_nt; t++)
      c += (decode_task(s_int, task_of<LH>(s_int, t, G), NRBG).e == (int)threadIdx.x) ? 1 : 0;
    s_flag[threadIdx.x] = c;
    for (int t = t_first + 1; t < my_nt; t++)
      s_flag[(t - t_first) * 32 + threadIdx.x] = (decode_task(s_int, task_of<LH>(s_int, t, G), NRBG).e == (int)threadIdx.x) ? 1 : 0;
  }
''')
