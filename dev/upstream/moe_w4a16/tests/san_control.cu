// compute-sanitizer positive controls (tiny kernels with one intentional bug each): argv[1] = sync (divergent __syncthreads),
// mem (out-of-bounds global write), race (shared-memory read-after-write race without a barrier). Same controls as the pre-submit review.
#include <cstdio>
#include <cstring>
__global__ void k_sync(int* o) {
  __shared__ int s[256];
  s[threadIdx.x] = threadIdx.x;
  if ((threadIdx.x & 31) < 16) __syncthreads();
  o[threadIdx.x] = s[threadIdx.x];
}
__global__ void k_mem(int* o) { o[threadIdx.x + 256] = 1; }
__global__ void k_race(int* o) {
  __shared__ int s[256];
  s[threadIdx.x] = threadIdx.x;
  o[threadIdx.x] = s[(threadIdx.x + 64) & 255];
}
int main(int argc, char** argv) {
  int* d;
  cudaMalloc(&d, 256 * sizeof(int));
  if (!strcmp(argv[1], "sync")) k_sync<<<1, 256>>>(d);
  if (!strcmp(argv[1], "mem")) k_mem<<<1, 256>>>(d);
  if (!strcmp(argv[1], "race")) k_race<<<1, 256>>>(d);
  printf("%s: %s\n", argv[1], cudaGetErrorString(cudaDeviceSynchronize()));
  return 0;
}
