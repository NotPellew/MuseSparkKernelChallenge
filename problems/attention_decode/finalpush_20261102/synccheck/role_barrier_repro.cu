// Minimal model of hard3's flat warp-specialized segment protocol (attn_kernel<8, true, 0>): producer warps
// (tid >= NT) and consumer warps (tid < NT) each run their own inlined copy of segment(), and both copies contain
// a CTA-wide __syncthreads() at segment start and end (cand_vj_hard3.py:1958 / 2157 / 4165). Arrival counts match
// per segment; only the PCs differ. Variants:
//   0  role-split __syncthreads at different PCs (hard3's pattern)
//   1  same work, one shared __syncthreads call site for both roles (control: same PC)
//   2  role-split, non-aligned `barrier.sync 0` (PTX: threads may execute different barrier instructions)
// Each variant checks the data handed across the barriers (producer writes smem, consumers read after the barrier).
#include <cstdio>
#include <cstdint>

constexpr int NT = 256, NP = 128, NSEG = 4;

__device__ __forceinline__ void bar0_nonaligned() { asm volatile("barrier.sync 0;" ::: "memory"); }

template <int V>
__device__ __noinline__ void producer_segment(int* buf, int s) {
  if constexpr (V == 2) bar0_nonaligned(); else __syncthreads();      // segment start
  for (int i = threadIdx.x - NT; i < 1024; i += NP) buf[i] = s * 100000 + i;
  if constexpr (V == 2) bar0_nonaligned(); else __syncthreads();      // segment end (data published)
}

template <int V>
__device__ __noinline__ void consumer_segment(const int* buf, int s, int* bad) {
  if constexpr (V == 2) bar0_nonaligned(); else __syncthreads();      // segment start
  if constexpr (V == 2) bar0_nonaligned(); else __syncthreads();      // segment end
  for (int i = threadIdx.x; i < 1024; i += NT)
    if (buf[i] != s * 100000 + i) atomicAdd(bad, 1);
}

__device__ __noinline__ void shared_segment(int* buf, int s, int* bad) {   // variant 1: one call site for both roles
  const bool prod = threadIdx.x >= NT;
  __syncthreads();
  if (prod) for (int i = threadIdx.x - NT; i < 1024; i += NP) buf[i] = s * 100000 + i;
  __syncthreads();
  if (!prod) for (int i = threadIdx.x; i < 1024; i += NT) if (buf[i] != s * 100000 + i) atomicAdd(bad, 1);
}

template <int V>
__global__ void __launch_bounds__(NT + NP) k(int* bad) {
  __shared__ int buf[1024];
  for (int s = 0; s < NSEG; ++s) {
    if constexpr (V == 1) {
      shared_segment(buf, s, bad);
    } else {
      if (threadIdx.x >= NT) producer_segment<V>(buf, s);
      else consumer_segment<V>(buf, s, bad);
    }
    // (consumers read buf before the next segment's start barrier; producers only write after it)
  }
}

int main() {
  int* bad;
  cudaMalloc(&bad, 3 * sizeof(int));
  cudaMemset(bad, 0, 3 * sizeof(int));
  k<0><<<8, NT + NP>>>(bad + 0);
  k<1><<<8, NT + NP>>>(bad + 1);
  k<2><<<8, NT + NP>>>(bad + 2);
  cudaError_t e = cudaDeviceSynchronize();
  int h[3];
  cudaMemcpy(h, bad, sizeof(h), cudaMemcpyDeviceToHost);
  printf("status %s; data mismatches: v0 role-split __syncthreads %d, v1 shared call site %d, v2 barrier.sync %d\n",
         cudaGetErrorString(e), h[0], h[1], h[2]);
  return 0;
}
