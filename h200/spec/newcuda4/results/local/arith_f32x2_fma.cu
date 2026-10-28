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
    unsigned long long x = ((unsigned long long)__float_as_uint(b) << 32) | __float_as_uint(a);
unsigned long long y = ((unsigned long long)__float_as_uint(a) << 32) | __float_as_uint(b);
unsigned long long q = p[threadIdx.x];
unsigned long long z;
asm volatile("fma.f32x2 %0, %1, %2, %3;" : "=l"(z) : "l"(x), "l"(y), "l"(q));
a += __uint_as_float((unsigned)z) + __uint_as_float((unsigned)(z >> 32));
    __syncthreads();
  }
  o[threadIdx.x] = a + b * 0.0f + (float)u;
}
