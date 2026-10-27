# r17 DFX (lab only, on top of r17 DFL/DFE): DF == 3 becomes "DFL + K2 poll elision".
# - K1 (DF == 3, the DFE flush with stride 1 = DFL semantics): each CTA's last flush also adds 1 to rdy[32] (covered
#   by the same fence); CTAs without tasks add 1 at start. rdy[32] == K1's grid => every K1 store is released.
# - K2 (DF == 3): a thread that once acquired rdy[32] >= a.k1grid skips every later per-expert poll (per-thread flag
#   in the fused-combine flag area, unused in DF mode); until then it acquires rdy[32] first, then the expert counter.
# - K3 zeroes rdy[0..63] (rdy is allocated with 64 ints).
rep('  int dfl;                   // r16 DFz (K1): lazy flush window (the last dfl tasks of a CTA flush its pending counts)\n',
    '  int dfl;                   // r16 DFz (K1): lazy flush window (the last dfl tasks of a CTA flush its pending counts)\n'
    '  int k1grid;                // r17 DFX (K2): K1 grid size = rdy[32] once every K1 CTA released all its tasks\n')
rep('''DEV float4 ld_dep_f4(const float4* p) {''', '''// r17 DFX (K2): per-thread elision of the per-expert poll once every K1 CTA has released its last task
DEV void wait_ready_x(const int* rdy, int e, int need, int k1grid, int* sd) {
  if (*sd) return;
  if (ld_acquire_gpu(rdy + 32) >= k1grid) {
    *sd = 1;
    return;
  }
  wait_ready(rdy + e, need);
}
DEV int* dfx_flag(const uint16_t* s_tok, int bs) {   // this thread's slot in the flag area (NW * 32 + 4 ints)
  return reinterpret_cast<int*>(
             (reinterpret_cast<size_t>(reinterpret_cast<const uint8_t*>(s_tok + ((bs * 8 + 7) & ~7)) + bs * 8) + 15) & ~(size_t)15) +
         threadIdx.x;
}
DEV float4 ld_dep_f4(const float4* p) {''')
rep('''          if (pe != ti.e) wait_ready(a.rdy + pe, k1_need(a, s_int, pe));   // same expert: acquired already''',
    '''          if (pe != ti.e) {   // same expert: acquired already
            if (DF == 3) wait_ready_x(a.rdy, pe, k1_need(a, s_int, pe), a.k1grid, dfx_flag(s_tok, a.bs));
            else wait_ready(a.rdy + pe, k1_need(a, s_int, pe));
          }''')
rep('''    const TaskInfo t0 = decode_task(s_int, task_of<LH>(s_int, 0, G), NRBG);
    wait_ready(a.rdy + t0.e, k1_need(a, s_int, t0.e));''', '''    const TaskInfo t0 = decode_task(s_int, task_of<LH>(s_int, 0, G), NRBG);
    if (DF == 3) wait_ready_x(a.rdy, t0.e, k1_need(a, s_int, t0.e), a.k1grid, dfx_flag(s_tok, a.bs));
    else wait_ready(a.rdy + t0.e, k1_need(a, s_int, t0.e));''')
# K1 DF3: done counter at the last flush
rep('''          fence_acq_rel_gpu();
          if (c) red_relaxed_add(a.rdy + lane, c);
        }
      }
    }
  }''', '''          fence_acq_rel_gpu();
          if (c) red_relaxed_add(a.rdy + lane, c);
          if (tl == my_nt - 1 && lane == 0) red_relaxed_add(a.rdy + 32, 1);   // r17 DFX: this CTA is done
        }
      }
    }
  }''')
rep('''    s_flag[threadIdx.x] = c;
  }
  if (DFC == 2''', '''    s_flag[threadIdx.x] = c;
    if (my_nt == 0 && threadIdx.x == 0) red_relaxed_add(a.rdy + 32, 1);   // r17 DFX: no tasks, done at once
  }
  if (DFC == 3 && !GATED && a.dflow) s_flag[threadIdx.x] = 0;   // r17 DFX: per-thread elision flags (K2)
  if (DFC == 2''')
rep('  if (rdy != nullptr && t == 0 && tid < 32) rdy[tid] = 0;   // r16 DF: counters back to zero for the next call',
    '  if (rdy != nullptr && t == 0 && tid < 64) rdy[tid] = 0;   // r16 DF (+ r17 DFX rdy[32]): counters back to zero')
# host: k1grid argument
rep('''          int64_t dfl) {''', '''          int64_t dfl, int64_t k1grid) {''')
rep('  a.dfl = (int)dfl;\n', '  a.dfl = (int)dfl;\n  a.k1grid = (int)k1grid;\n')
rep('  a.k1nt8 = a.k1adapt = a.k1nrbg = a.dfl = 0;\n', '  a.k1nt8 = a.k1adapt = a.k1nrbg = a.dfl = a.k1grid = 0;\n')
