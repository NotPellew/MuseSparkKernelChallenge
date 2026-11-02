"""Writes role_barrier_repro_v2.cu: hard3's role-split segment protocol (inlined role copies, per-role named barriers,
warp shuffles after the CTA barrier, mbarrier-free) with the CTA barrier taken verbatim from a candidate file:
  v0  __syncthreads()                          (hard3 / pf / pf2 pattern)
  v1  the candidate's cta_sync_nonaligned()    (pf3 fix), cut out of the candidate's CUDA source
Usage: python3 -I make_role_barrier_repro_v2.py <cand_hard3_pf3.py> <out.cu>
"""
import re
import sys

src = open(sys.argv[1], encoding="utf-8").read()
m = re.search(r"__device__ __forceinline__ void cta_sync_nonaligned\(\) \{[^\n]*\}\n", src)
helper = m.group(0)
cu = r'''#include <cstdio>
#include <cstdint>
constexpr int NT = 256, NP = 128, NSEG = 6;
''' + helper + r'''
template <int V> __device__ __forceinline__ void ctabar() { if constexpr (V == 0) __syncthreads(); else cta_sync_nonaligned(); }
// one segment, inlined separately per role (ROLE 1 producer warps, ROLE 2 consumer warps), as segment<.., ROLE>
template <int V, int ROLE>
__device__ __forceinline__ void segment(int* buf, int* scratch, int s, int* bad) {
  ctabar<V>();                                             // segment start (both roles' copies)
  if constexpr (ROLE == 1) {
    for (int i = threadIdx.x - NT; i < 1024; i += NP) buf[i] = s * 100000 + i;
    asm volatile("bar.sync 2, %0;" ::"n"(NP) : "memory");   // producers-only named barrier
    ctabar<V>();                                           // producer segment end
  } else {
    const int w = __shfl_sync(0xffffffffu, threadIdx.x >> 5, 0);   // OKC_UWARP-style broadcast after the barrier
    asm volatile("bar.sync 1, %0;" ::"n"(NT) : "memory");   // consumers-only named barrier
    scratch[threadIdx.x] = w;
    ctabar<V>();                                           // consumer segment end: producer data visible
    int acc = 0;
    for (int i = threadIdx.x; i < 1024; i += NT) acc += (buf[i] != s * 100000 + i);
    for (int o = 16; o; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if ((threadIdx.x & 31) == 0 && acc) atomicAdd(bad, acc);
  }
}
template <int V>
__global__ void __launch_bounds__(NT + NP) k(int* bad) {
  __shared__ int buf[1024];
  __shared__ int scratch[NT];
  if (threadIdx.x >= NT) { for (int s = 0; s < NSEG; ++s) segment<V, 1>(buf, scratch, s, bad); }
  else { for (int s = 0; s < NSEG; ++s) segment<V, 2>(buf, scratch, s, bad); }
}
int main(int argc, char** argv) {
  const int v = argc > 1 ? argv[1][0] - '0' : -1;
  int* bad;
  cudaMalloc(&bad, 2 * sizeof(int));
  cudaMemset(bad, 0, 2 * sizeof(int));
  if (v < 0 || v == 0) k<0><<<16, NT + NP>>>(bad + 0);
  if (v < 0 || v == 1) k<1><<<16, NT + NP>>>(bad + 1);
  cudaError_t e = cudaDeviceSynchronize();
  int h[2];
  cudaMemcpy(h, bad, sizeof(h), cudaMemcpyDeviceToHost);
  printf("variant %d status %s; data mismatches v0 %d v1 %d\n", v, cudaGetErrorString(e), h[0], h[1]);
  return 0;
}
'''
open(sys.argv[2], "w").write(cu)
print("wrote", sys.argv[2], "helper:", helper.strip())
