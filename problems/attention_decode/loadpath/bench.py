"""Research-only KV streaming; never a submission. See run.py for controls."""
from pathlib import Path

CUDA_SRC = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cstdint>
__device__ __forceinline__ unsigned sa(void* p) { return (unsigned)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void waitbar(unsigned b, int phase) {
  int done;
  do { asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.b32 %0, 1, 0, p; }" : "=r"(done) : "r"(b), "r"(phase) : "memory"); } while (!done);
}
template<int D, int MODE, int GROUP=1>
__global__ __launch_bounds__(128) void stream_kv(const uint8_t* K, const uint8_t* V,
    const int* pt, const int4* tiles, int ntile, unsigned* sink, int consume) {
  extern __shared__ __align__(128) uint8_t sm[];
  __shared__ unsigned long long bars[D];
  int t=threadIdx.x;
  int first=(long long)ntile*blockIdx.x/gridDim.x;
  int last=(long long)ntile*(blockIdx.x+1)/gridDim.x;
  unsigned acc=0;
  // Cache the request descriptor across its tiles. A global descriptor load
  // on every tile would add an artificial dependent pointer chase.
  int4 current=first<last?tiles[first]:make_int4(0,0,0,0);
  auto next_desc = [&](int x) {
    if(x>=last) return make_int4(0,0,0,0);
    int4 a=current;
    current.y+=64;
    if(current.y>=current.w) {
      if(x+1<last) current=tiles[x+1];
    } else current.z=min(64,current.w-current.y);
    return a;
  };
  if constexpr (MODE==2) {
    if(t<D) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(sa(&bars[t])) : "memory");
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();
  }
  if constexpr (MODE==0) {
    // An explicit register window: eight vector loads per thread per tile.
    for(int base=first;base<last;base+=D) {
      uint4 reg[D][8];
      #pragma unroll
      for(int d=0;d<D;d++) {
        int x=base+d; int4 a=next_desc(x);
        #pragma unroll
        for(int j=0;j<4;j++) {
          int row=t/8+16*j, col=(t%8)*16;
          bool valid=x<last && row<a.z;
          int page=valid?__ldg(pt+a.x+a.y+row):0;
          if(valid) {
            asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(reg[d][2*j].x),"=r"(reg[d][2*j].y),"=r"(reg[d][2*j].z),"=r"(reg[d][2*j].w) : "l"(K+(size_t)page*128+col));
            asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(reg[d][2*j+1].x),"=r"(reg[d][2*j+1].y),"=r"(reg[d][2*j+1].z),"=r"(reg[d][2*j+1].w) : "l"(V+(size_t)page*128+col));
          } else reg[d][2*j]=reg[d][2*j+1]=make_uint4(0,0,0,0);
        }
      }
      #pragma unroll
      for(int d=0;d<D;d++) {
        #pragma unroll
        for(int j=0;j<8;j++) {
          // Volatile read/write operands prevent early checksum reduction from
          // collapsing the intended register window into a serial load chain.
          asm volatile("" : "+r"(reg[d][j].x), "+r"(reg[d][j].y), "+r"(reg[d][j].z), "+r"(reg[d][j].w));
          acc += reg[d][j].x+reg[d][j].y+reg[d][j].z+reg[d][j].w;
        }
      }
    }
  } else {
    __shared__ int valid_rows[D];
    auto issue = [&](int x, int slot) {
      int4 a=next_desc(x);
      if(t==0) valid_rows[slot]=a.z;
      if constexpr (MODE==1) {
        int pages[4];
        #pragma unroll
        for(int j=0;j<4;j++) {
          int row=t/8+16*j;
          bool valid=x<last && row<a.z;
          pages[j]=valid?__ldg(pt+a.x+a.y+row):0;
        }
        #pragma unroll
        for(int j=0;j<4;j++) {
          int row=t/8+16*j, col=(t%8)*16;
          bool valid=x<last && row<a.z;
          unsigned dst=sa(sm+slot*16384+row*128+col);
          int bytes=valid?16:0;
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(K+(size_t)pages[j]*128+col), "r"(bytes) : "memory");
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst+8192), "l"(V+(size_t)pages[j]*128+col), "r"(bytes) : "memory");
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
      } else {
        if(t==0) asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(sa(&bars[slot])), "r"(a.z*256) : "memory");
        __syncthreads();
        if constexpr(GROUP==0) {
          if(t==0) for(int row=0;row<a.z;row++) {
            int page=__ldg(pt+a.x+a.y+row);
            unsigned dst=sa(sm+slot*16384+row*128), bar=sa(&bars[slot]);
            asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], 128, [%2];" :: "r"(dst), "l"(K+(size_t)page*128), "r"(bar) : "memory");
            asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], 128, [%2];" :: "r"(dst+8192), "l"(V+(size_t)page*128), "r"(bar) : "memory");
          }
        } else if(t<64/GROUP && t*GROUP<a.z) {
          int row=t*GROUP; int page=__ldg(pt+a.x+a.y+row);
          int bytes=min(GROUP,a.z-row)*128;
          unsigned dst=sa(sm+slot*16384+row*128), bar=sa(&bars[slot]);
          asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" :: "r"(dst), "l"(K+(size_t)page*128), "r"(bytes), "r"(bar) : "memory");
          asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" :: "r"(dst+8192), "l"(V+(size_t)page*128), "r"(bytes), "r"(bar) : "memory");
        }
      }
    };
    #pragma unroll
    for(int d=0;d<D;d++) issue(first+d,d);
    for(int x=first;x<last;x++) {
      int slot=(x-first)%D;
      if constexpr (MODE==1) asm volatile("cp.async.wait_group %0;" :: "n"(D-1) : "memory");
      else waitbar(sa(&bars[slot]),((x-first)/D)&1);
      __syncthreads();
      if(consume) {
        int n=valid_rows[slot];
        #pragma unroll
        for(int j=0;j<8;j++) {
          int vec=t+j*128, row=(vec%512)/8;
          if(row<n) { uint4 v=*((uint4*)(sm+slot*16384)+vec); acc+=v.x+v.y+v.z+v.w; }
        }
      }
      if constexpr(MODE==2) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      __syncthreads();
      issue(x+D,slot);
    }
    if constexpr(MODE==1) asm volatile("cp.async.wait_group 0;" ::: "memory");
    else { // Wait for empty refill stages too before CTA completion.
      for(int d=0;d<D;d++) {
        int issued=(last-first+D-1-d)/D;
        waitbar(sa(&bars[d]),issued&1);
      }
    }
  }
  sink[blockIdx.x*128+t]=acc;
}
template<int D,int M,int G=1> int launch(torch::Tensor k,torch::Tensor v,torch::Tensor pt,torch::Tensor tiles,torch::Tensor out,int grid,int pad,int consume,bool query){
  int bytes=std::max(pad,M==0?0:D*16384), active=0;
  auto f=stream_kv<D,M,G>;
  // Keep the attribute fixed while graphs with different padding coexist.
  cudaError_t e=cudaFuncSetAttribute(f,cudaFuncAttributeMaxDynamicSharedMemorySize,226*1024);
  TORCH_CHECK(e==cudaSuccess,cudaGetErrorString(e));
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active,f,128,bytes);
  if(!query) f<<<grid,128,bytes,at::cuda::getCurrentCUDAStream()>>>((uint8_t*)k.data_ptr(),(uint8_t*)v.data_ptr(),pt.data_ptr<int>(),(int4*)tiles.data_ptr<int>(),tiles.size(0),(unsigned*)out.data_ptr<int>(),consume);
  return active;
}
int run(torch::Tensor k,torch::Tensor v,torch::Tensor pt,torch::Tensor tiles,torch::Tensor out,int64_t mode,int64_t depth,int64_t grid,int64_t pad,int64_t consume,bool query){
  #define GO(D) if(depth==D){if(mode==0)return launch<D,0>(k,v,pt,tiles,out,grid,pad,consume,query); if(mode==1)return launch<D,1>(k,v,pt,tiles,out,grid,pad,consume,query); if(mode==2)return launch<D,2>(k,v,pt,tiles,out,grid,pad,consume,query); if(mode==3)return launch<D,2,4>(k,v,pt,tiles,out,grid,pad,consume,query); if(mode==4)return launch<D,2,16>(k,v,pt,tiles,out,grid,pad,consume,query); if(mode==5)return launch<D,2,0>(k,v,pt,tiles,out,grid,pad,consume,query);}
  GO(1) GO(2) GO(4) GO(5) GO(6) GO(8)
  TORCH_CHECK(false,"invalid configuration");
}
'''
CPP_SRC = '''int run(torch::Tensor k,torch::Tensor v,torch::Tensor pt,torch::Tensor tiles,torch::Tensor out,int64_t mode,int64_t depth,int64_t grid,int64_t pad,int64_t consume,bool query);'''
_MOD = None
def _module():
    global _MOD
    if _MOD is None:
        from torch.utils.cpp_extension import load_inline
        _MOD = load_inline(name="attn_loadpath_20261028_v6",cpp_sources=CPP_SRC,cuda_sources=CUDA_SRC,functions=["run"],extra_cuda_cflags=["-O3","-gencode=arch=compute_90a,code=sm_90a","-lineinfo"],verbose=False)
    return _MOD

def kernel_fn(data):
    """Research entry point for compile-only preflight; not attention output."""
    return _module().run(**data)

if __name__ == "__main__":
    _module()
    print("LOADPATH_BUILD_OK")
