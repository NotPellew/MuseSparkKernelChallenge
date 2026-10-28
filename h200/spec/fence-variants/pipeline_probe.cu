// pipelined pattern: producer TMA-refills stage, consumers LDS-read it, fence, arrive on empty
__global__ void k(const float* __restrict__ g, float* o, int iters){
  __shared__ __align__(128) float st[2][1024]; __shared__ unsigned long long full[2], empty[2];
  unsigned fb = (unsigned)__cvta_generic_to_shared(&full[0]), eb = (unsigned)__cvta_generic_to_shared(&empty[0]);
  if (threadIdx.x == 0) for (int i = 0; i < 2; ++i) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(fb + 8*i));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 128;" :: "r"(eb + 8*i)); }
  __syncthreads();
  float acc = 0.f;
  for (int it = 0; it < iters; ++it) {
    int s = it & 1; unsigned ph = (it >> 1) & 1;
    if (threadIdx.x == 0) {
      if (it >= 2) asm volatile("{ .reg .pred p; W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1; @!p bra W; }" :: "r"(eb + 8*s), "r"(ph ^ 1) : "memory");
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], 4096;" :: "r"(fb + 8*s) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], 4096, [%2];"
                   :: "r"((unsigned)__cvta_generic_to_shared(&st[s][0])), "l"(g + it * 1024), "r"(fb + 8*s) : "memory"); }
    asm volatile("{ .reg .pred p; W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1; @!p bra W; }" :: "r"(fb + 8*s), "r"(ph) : "memory");
    #pragma unroll
    for (int j = 0; j < 8; ++j) acc += st[s][threadIdx.x * 8 + j];
    asm volatile(FENCE ::: "memory");
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(eb + 8*s) : "memory");
  }
  o[blockIdx.x * blockDim.x + threadIdx.x] = acc;
}
