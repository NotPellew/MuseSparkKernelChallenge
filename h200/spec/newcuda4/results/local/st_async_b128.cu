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
    if (threadIdx.x == 0) {
 asm volatile("{ .reg .b128 v; mov.b128 v, {%1, %1, %1, %1}; st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.b128 [%0], v, [%2]; }" :: "r"(sp), "r"(u), "r"(mb) : "memory");
}
    __syncthreads();
  }
  o[threadIdx.x] = a + b * 0.0f + (float)u;
}
