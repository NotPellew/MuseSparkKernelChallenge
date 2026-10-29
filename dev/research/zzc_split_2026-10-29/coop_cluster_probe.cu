#include <cstdio>
#include <cooperative_groups.h>
namespace cg = cooperative_groups;
__global__ void k(int* out) {
  cg::grid_group g = cg::this_grid(); cg::cluster_group c = cg::this_cluster();
  if (threadIdx.x == 0) atomicAdd(out, 1);
  g.sync(); c.sync();
  if (blockIdx.x == 0 && threadIdx.x == 0) out[1] = c.num_blocks();
}
int main() {
  int dev = 0, sms; cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
  int* d; cudaMalloc(&d, 8); cudaMemset(d, 0, 8);
  cudaLaunchConfig_t cfg = {}; cfg.blockDim = dim3(576); cfg.dynamicSmemBytes = SMEM; cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
  cudaLaunchAttribute at[2]; at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = 2; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  at[1].id = cudaLaunchAttributeCooperative; at[1].val.cooperative = 1; cfg.attrs = at; cfg.numAttrs = 2;
  int ncl = 0; cfg.gridDim = dim3(2); cudaError_t e0 = cudaOccupancyMaxActiveClusters(&ncl, k, &cfg);
  printf("SMs %d, max active clusters of 2 (576 thr): %d (%s)\n", sms, ncl, cudaGetErrorString(e0));
  int grid = (2 * ncl < sms ? 2 * ncl : sms) & ~1; cfg.gridDim = dim3(grid);
  cudaError_t e = cudaLaunchKernelEx(&cfg, k, d); cudaError_t s = cudaDeviceSynchronize();
  int h[2]; cudaMemcpy(h, d, 8, cudaMemcpyDeviceToHost);
  printf("coop+cluster2 launch grid %d: launch %s, sync %s, blocks %d, cluster size %d\n", grid, cudaGetErrorString(e), cudaGetErrorString(s), h[0], h[1]);
}
