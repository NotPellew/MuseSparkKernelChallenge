# r17 WL: weight-load flavour (dss + 134217728 * wl -> LH bits 8-9). The r17d U2 rider streamed our codes 5% faster
# with plain ld.global.v4 than with ld.global.nc.L1::no_allocate (every weight / scale load of the GEMM rings).
# wl 0 = .nc.L1::no_allocate (board), 1 = plain ld.global (weak, L1 allocate), 2 = ld.global.L1::no_allocate (weak),
# 3 = ld.global.nc (L1 allocate)
rep('''template <int LH = 0>
DEV uint4 ldg_w(const uint4* p) {
  uint4 r;
  if (LH & 1)''', '''template <int F>
DEV uint4 ldg_f(const uint4* p) {
  uint4 r;
  if (F == 1)
    asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  else if (F == 2)
    asm volatile("ld.global.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  else if (F == 3)
    asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  else
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
template <int LH = 0>
DEV uint4 ldg_w(const uint4* p) {
  if constexpr (((LH >> 8) & 3) != 0) return ldg_f<(LH >> 8) & 3>(p);   // r17 WL flavour
  uint4 r;
  if (LH & 1)''')
rep('''                   | (((DSSE / 8388608) % 4) << 6);   // r15: + 8388608 * br: BR (R = 2^br interleaved task order)''',
    '''                   | (((DSSE / 8388608) % 4) << 6)    // r15: + 8388608 * br: BR (R = 2^br interleaved task order)
                   | (((DSSE / 134217728) % 4) << 8);   // r17: + 134217728 * wl: weight-load flavour (ldg_w)''')
