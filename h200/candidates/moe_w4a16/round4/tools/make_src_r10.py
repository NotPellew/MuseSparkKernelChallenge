"""moe_cuda_src_r10.py = moe_cuda_src_r9.py + (a) K2 inter-load flavor per variant (DSSE = dss + 64*xsel + 256*xld;
xld 0 = ld.global.nc (r9), 1 = ld.global.cg, 2 = plain ld.global (L1-cached, coherent under the PTX memory model after
griddepcontrol.wait)); K1 (x = hidden_states, an input) keeps nc; (b) MOE_TIM: optional per-CTA globaltimer record
(start, end, tasks, smid) for lab tail diagnostics, compiled out by default. Variants with xld 0 / TIM 0 are r9."""
import sys
src = open(sys.argv[1]).read()
def sub(old, new, n=1):
    global src
    assert src.count(old) == n, (old[:80], src.count(old))
    src = src.replace(old, new)

sub("""#ifndef MOE_FUSE""", """#ifndef MOE_TIM
#define MOE_TIM 0     // lab only: per-CTA globaltimer record into a.tim
#endif
#ifndef MOE_FUSE""")
sub("""  const __nv_bfloat16* nwb;  // [HD] post_norm_w as given (BF16; 1 + w formed in FP32 in-kernel)
};""", """  const __nv_bfloat16* nwb;  // [HD] post_norm_w as given (BF16; 1 + w formed in FP32 in-kernel)
  unsigned long long* tim;   // MOE_TIM: [grid][4] start, end, tasks, smid
};""")
sub("""template <bool CG>
DEV uint4 ldg_xx(const void* p) {
  uint4 r;
  if (CG)
    asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  else
    asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}""", """// x loads: CG 0 = ld.global.nc (read-only inputs: K1's hidden_states), 1 = ld.global.cg (L2), 2 = plain ld.global
// (L1-cached weak load). K2 reads inter, written by K1 in the PDL chain: only after griddepcontrol.wait, through
// volatile asm with a memory clobber (never hoisted above the wait), and not through the non-coherent nc path.
template <int CG>
DEV uint4 ldg_xx(const void* p) {
  uint4 r;
  if (CG == 1)
    asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p) : "memory");
  else if (CG == 2)
    asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p) : "memory");
  else
    asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}""")
sub("""template <int W, int NTS, int NW, int KS, int RB, int DSS, bool GATED, bool SFGEN, bool XCG = false, bool SSQ = false,""",
    """template <int W, int NTS, int NW, int KS, int RB, int DSS, bool GATED, bool SFGEN, int XCG = 0, bool SSQ = false,""")
sub("""template <int NW, int KS, int RB, int NT8, int DSS, bool GATED, bool SFGEN, bool ADAPT, bool XCG, bool SSQ, bool CPA = false,""",
    """template <int NW, int KS, int RB, int NT8, int DSS, bool GATED, bool SFGEN, bool ADAPT, int XCG, bool SSQ, bool CPA = false,""")
sub("""  constexpr int DSSB = DSSE % 64, XSEL = DSSE / 64;   // r9: DSSE = dss + 64 * xsel (x prefetch depth choice)""",
    """  constexpr int DSSB = DSSE % 64, XSEL = (DSSE / 64) % 4;   // r9: DSSE = dss + 64 * xsel (x prefetch depth choice)
  constexpr int XLD = GATED ? 0 : DSSE / 256;                // r10: + 256 * xld (K2 inter-load flavor)""")
sub("""  extern __shared__ __align__(16) unsigned char smem[];
  griddep_launch();
  const int bs = a.bs;
  const int MW = (bs + 31) >> 5;
  int* s_int = reinterpret_cast<int*>(smem);
  uint32_t* s_lut""", """  extern __shared__ __align__(16) unsigned char smem[];
  griddep_launch();
#if MOE_TIM
  unsigned long long t_start = 0;
  if (threadIdx.x == 0) asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_start));
#endif
  const int bs = a.bs;
  const int MW = (bs + 31) >> 5;
  int* s_int = reinterpret_cast<int*>(smem);
  uint32_t* s_lut""")
sub("""  if (my_nt == 0) return;
  const int lane = threadIdx.x & 31;
  LoadRing<KS, RB, DSS, CPA> ring;""", """#if MOE_TIM
#define MOE_TIM_END                                                                                      \\
  if (a.tim) {                                                                                            \\
    __syncthreads();                                                                                      \\
    if (threadIdx.x == 0) {                                                                               \\
      unsigned long long t_end;                                                                           \\
      unsigned smid;                                                                                      \\
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_end));                                           \\
      asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));                                                   \\
      a.tim[blockIdx.x * 4 + 0] = t_start;                                                                \\
      a.tim[blockIdx.x * 4 + 1] = t_end;                                                                  \\
      a.tim[blockIdx.x * 4 + 2] = (unsigned long long)my_nt;                                              \\
      a.tim[blockIdx.x * 4 + 3] = smid;                                                                   \\
    }                                                                                                     \\
  }
#else
#define MOE_TIM_END
#endif
  if (my_nt == 0) {
    MOE_TIM_END
    return;
  }
  const int lane = threadIdx.x & 31;
  LoadRing<KS, RB, DSS, CPA> ring;""")
sub("""  phase_loop<NW, KS, RB, NT8, DSS, GATED, SFGEN, ADAPT, false, false, CPA, XD>(ring, a, s_int, s_tok, s_red, s_lut, my_nt, NRBG, lane,
                                                                      pf_after);
  if (MOE_FUSE && !GATED && a.fuse) fused_tail<NW>(a, s_int, s_ids8, s_tok, s_flag, s_fred, my_nt, NRBG);
}""", """  phase_loop<NW, KS, RB, NT8, DSS, GATED, SFGEN, ADAPT, XLD, false, CPA, XD>(ring, a, s_int, s_tok, s_red, s_lut, my_nt, NRBG, lane,
                                                                      pf_after);
  if (MOE_FUSE && !GATED && a.fuse) fused_tail<NW>(a, s_int, s_ids8, s_tok, s_flag, s_fred, my_nt, NRBG);
  MOE_TIM_END
}""")
# host: tim pointer (set once per lab experiment, nullptr otherwise)
sub("""int num_variants() { return moe::NVAR; }""", """static unsigned long long* g_tim = nullptr;
void set_tim(int64_t p) { g_tim = reinterpret_cast<unsigned long long*>(p); }

int num_variants() { return moe::NVAR; }""")
sub("""  a.fout = fz2 ? reinterpret_cast<__nv_bfloat16*>(fout.data_ptr()) : nullptr;
  void* args[] = {&a};""", """  a.fout = fz2 ? reinterpret_cast<__nv_bfloat16*>(fout.data_ptr()) : nullptr;
  a.tim = g_tim;
  void* args[] = {&a};""")
sub("""  a.nwb = nullptr;
  m.g2 = a;""", """  a.nwb = nullptr;
  a.tim = nullptr;
  m.g2 = a;""")
sub('''m.def("combine", &combine);''', '''m.def("combine", &combine);
m.def("set_tim", &set_tim);''')
open(sys.argv[2], "w").write(src)
print("wrote", sys.argv[2])
