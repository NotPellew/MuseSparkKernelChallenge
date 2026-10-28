#ifndef NEW
#define NEW 0
#endif
__global__ void __launch_bounds__(128) k(const float* __restrict__ g, float* __restrict__ o,
                                        const unsigned long long* __restrict__ p, int iters) {
  __shared__ __align__(128) float s[128];
  __shared__ __align__(8) unsigned long long barrier;
  unsigned mb = (unsigned)__cvta_generic_to_shared(&barrier);
  unsigned sp = (unsigned)__cvta_generic_to_shared(&s[0]);
  unsigned u = (unsigned)p[threadIdx.x];
  float a = g[threadIdx.x], b = g[threadIdx.x + 128];
  if (threadIdx.x == 0) { asm volatile("mbarrier.init.shared::cta.b64 [%0], 128;" :: "r"(mb) : "memory"); }
  __syncthreads();
  for (int it = 0; it < iters; ++it) {
    s[threadIdx.x] = a;
    __syncthreads();
    a += s[(threadIdx.x + 1) & 127];
    {
  unsigned phase = it & 1;
  asm volatile("{ .reg .pred done; .reg .pred report; .reg .b8 rv; .reg .b32 rv32; W: mbarrier.try_wait.parity.phase_type::primary.acquire.cta.shared::cta.b64 done|report, rv, [%0], %1; @!done bra W; cvt.u32.u8 rv32, rv; selp.b32 %2, 1, 0, report; add.u32 %2, %2, rv32; }" : "=r"(u) : "r"(mb), "r"(phase) : "memory");
}
    __syncthreads();
  }
  o[threadIdx.x] = a + b * 0.0f + (float)u;
}
