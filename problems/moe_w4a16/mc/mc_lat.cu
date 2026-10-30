// mc_lat.cu: latency of one cp.async.bulk (plain vs .multicast::cluster mask 0b01 / 0b11) on this GPU, 2-CTA cluster.
#include <cstdio>
#include <cstdint>
#include <cuda_runtime.h>
__device__ __forceinline__ uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__global__ void __cluster_dims__(2, 1, 1) lat(const unsigned char* g, int mode, int bytes, long long* out) {
  extern __shared__ __align__(128) unsigned char buf[];
  __shared__ __align__(8) uint64_t bar;
  uint32_t rank; asm("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
  if (threadIdx.x == 0) { asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(su32(&bar))); asm volatile("fence.mbarrier_init.release.cluster;"); }
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
  if (threadIdx.x == 0) {
    const int tot = (mode == 2) ? 2 * bytes : bytes;  // mode 2: both CTAs multicast `bytes` to both -> 2*bytes land per CTA
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(su32(&bar)), "r"(tot) : "memory");
    long long t0 = clock64();
    if (mode == 0) asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(su32(buf)), "l"(g + blockIdx.x * 65536), "r"(bytes), "r"(su32(&bar)) : "memory");
    else if (mode == 1) asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1], %2, [%3], %4;" ::"r"(su32(buf)), "l"(g + blockIdx.x * 65536), "r"(bytes), "r"(su32(&bar)), "h"((uint16_t)(1u << rank)) : "memory");
    else asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1], %2, [%3], %4;" ::"r"(su32(buf + rank * bytes)), "l"(g + blockIdx.x * 65536), "r"(bytes), "r"(su32(&bar)), "h"((uint16_t)3) : "memory");
    asm volatile("{\n .reg .pred p;\n W_%=:\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0;\n @!p bra W_%=;\n}\n" ::"r"(su32(&bar)) : "memory");
    out[blockIdx.x] = clock64() - t0;
  }
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}
int main() {
  unsigned char* g; long long* o; cudaMalloc(&g, 64 << 20); cudaMalloc(&o, 64 * 8); cudaMemset(g, 1, 64 << 20);
  cudaFuncSetAttribute(lat, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
  for (int bytes : {1024, 4096, 18432}) for (int mode = 0; mode < 3; ++mode) {
    long long h[2]; long long best = 1LL << 60;
    for (int r = 0; r < 5; ++r) { lat<<<2, 32, 65536>>>(g, mode, bytes, o); cudaDeviceSynchronize(); cudaMemcpy(h, o, 16, cudaMemcpyDeviceToHost); best = h[0] < best ? h[0] : best; }
    printf("bytes=%d mode=%s cycles=%lld err=%s\n", bytes, mode == 0 ? "plain" : mode == 1 ? "mc_self" : "mc_both", best, cudaGetErrorString(cudaGetLastError()));
  }
}
