#include <cmath>
#include <math.h>
// Local microbench (sm_120): boundary-like kernel (2 row reductions over 8192 cols) as 1 CTA vs 8/16-CTA cluster (DSMEM).
// Graph = [L2 flush, producer (PDL trigger), boundary variant]. Cold L2 each replay. Not H200: ratios only.
#include <cstdio>
#include <algorithm>
#include <cuda_bf16.h>
#include <cstdlib>
#include <vector>
#include <cuda_runtime.h>
#include <cooperative_groups.h>
namespace cg = cooperative_groups;
#define CK(x) do{cudaError_t e=(x); if(e){printf("err %s @%d\n",cudaGetErrorString(e),__LINE__);exit(1);}}while(0)
constexpr int H = 8192;
struct Args { const float* P; const float* s1; const float* gp; const float* gn; const float* a2; const float* b2;
              float* s2; __nv_bfloat16* out; int S; int T; };
__device__ __forceinline__ void gdc_wait(){ asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void gdc_launch(){ asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }

// producer: writes P (S*T*H floats) with 128 CTAs, then signals
__global__ void producer(float* P, int n, float v){
  gdc_launch();
  for (int i = blockIdx.x*blockDim.x+threadIdx.x; i < n; i += gridDim.x*blockDim.x) P[i] = v + (i & 7)*0.01f;
}
__global__ void flush_kernel(const float4* buf, size_t n, float* sink){
  float acc = 0; for (size_t i = blockIdx.x*(size_t)blockDim.x+threadIdx.x; i < n; i += (size_t)gridDim.x*blockDim.x){ float4 v = buf[i]; acc += v.x+v.y+v.z+v.w; }
  if (acc == 1.2345f) sink[0] = acc;
}
__device__ __forceinline__ float warp_sum(float x){ for(int d=16;d;d>>=1) x += __shfl_xor_sync(0xffffffffu,x,d); return x; }

// V0/V1: one CTA per token, NTH threads, EPT = H/NTH elements per thread
template<int NTH>
__global__ void __launch_bounds__(NTH) bnd_single(Args a){
  constexpr int EPT = H/NTH; __shared__ float red[2][NTH/32];
  int t = blockIdx.x, tid = threadIdx.x; int base = tid*EPT;
  float gp[EPT], gn[EPT], a2[EPT], b2[EPT], s1[EPT], f[EPT];
  #pragma unroll
  for(int i=0;i<EPT;i++){ int c=base+i; gp[i]=1.f+a.gp[c]; gn[i]=1.f+a.gn[c]; a2[i]=a.a2[c]; b2[i]=a.b2[c]; s1[i]=a.s1[(size_t)t*H+c]; }
  gdc_launch(); gdc_wait();
  #pragma unroll
  for(int i=0;i<EPT;i++) f[i]=0.f;
  for(int s=0;s<a.S;s++){
    #pragma unroll
    for(int i=0;i<EPT;i++) f[i]+=a.P[((size_t)s*a.T+t)*H+base+i];
  }
  float q=0;
  #pragma unroll
  for(int i=0;i<EPT;i++){ f[i]*=gp[i]; q+=f[i]*f[i]; }
  q=warp_sum(q); if((tid&31)==0) red[0][tid>>5]=q; __syncthreads();
  float tot=0; for(int w=0;w<NTH/32;w++) tot+=red[0][w];
  float r1=rsqrtf(tot/8192.f+1e-8f);
  float q2=0;
  #pragma unroll
  for(int i=0;i<EPT;i++){ f[i]=a2[i]*s1[i]+b2[i]*(f[i]*r1); q2+=f[i]*f[i]; a.s2[(size_t)t*H+base+i]=f[i]; }
  q2=warp_sum(q2); if((tid&31)==0) red[1][tid>>5]=q2; __syncthreads();
  tot=0; for(int w=0;w<NTH/32;w++) tot+=red[1][w];
  float r2=rsqrtf(tot/8192.f+1e-5f);
  #pragma unroll
  for(int i=0;i<EPT;i++) a.out[(size_t)t*H+base+i]=__float2bfloat16(f[i]*r2*gn[i]);
}
// V2/V3: cluster of R CTAs x 128 threads per token; each CTA owns H/R columns, EPT=H/R/128
template<int R>
__global__ void __launch_bounds__(128) bnd_cluster(Args a){
  constexpr int NTH=128, EPT=H/R/NTH; __shared__ float part[2][R][4]; __shared__ float red4[2][4];
  cg::cluster_group cl = cg::this_cluster(); int rank = cl.block_rank(); int t = blockIdx.x / R; int tid=threadIdx.x;
  int base = rank*(H/R) + tid*EPT;
  float gp[EPT], gn[EPT], a2[EPT], b2[EPT], s1[EPT], f[EPT];
  #pragma unroll
  for(int i=0;i<EPT;i++){ int c=base+i; gp[i]=1.f+a.gp[c]; gn[i]=1.f+a.gn[c]; a2[i]=a.a2[c]; b2[i]=a.b2[c]; s1[i]=a.s1[(size_t)t*H+c]; }
  cl.sync();                      // destinations exist before first remote store (pre-wait)
  gdc_launch(); gdc_wait();
  #pragma unroll
  for(int i=0;i<EPT;i++) f[i]=0.f;
  for(int s=0;s<a.S;s++){
    #pragma unroll
    for(int i=0;i<EPT;i++) f[i]+=a.P[((size_t)s*a.T+t)*H+base+i];
  }
  float q=0;
  #pragma unroll
  for(int i=0;i<EPT;i++){ f[i]*=gp[i]; q+=f[i]*f[i]; }
  q=warp_sum(q); if((tid&31)==0) red4[0][tid>>5]=q; __syncthreads();
  if(tid<R){ float v=red4[0][0]+red4[0][1]+red4[0][2]+red4[0][3]; float* d=cl.map_shared_rank(&part[0][rank][0],tid); d[0]=v; }
  cl.sync();
  float tot=0; for(int r=0;r<R;r++) tot+=part[0][r][0];
  float r1=rsqrtf(tot/8192.f+1e-8f);
  float q2=0;
  #pragma unroll
  for(int i=0;i<EPT;i++){ f[i]=a2[i]*s1[i]+b2[i]*(f[i]*r1); q2+=f[i]*f[i]; a.s2[(size_t)t*H+base+i]=f[i]; }
  q2=warp_sum(q2); if((tid&31)==0) red4[1][tid>>5]=q2; __syncthreads();
  if(tid<R){ float v=red4[1][0]+red4[1][1]+red4[1][2]+red4[1][3]; float* d=cl.map_shared_rank(&part[1][rank][0],tid); d[0]=v; }
  cl.sync();
  tot=0; for(int r=0;r<R;r++) tot+=part[1][r][0];
  float r2=rsqrtf(tot/8192.f+1e-5f);
  #pragma unroll
  for(int i=0;i<EPT;i++) a.out[(size_t)t*H+base+i]=__float2bfloat16(f[i]*r2*gn[i]);
}
__global__ void bnd_empty(Args a){ gdc_launch(); gdc_wait(); if(a.S<0) a.s2[0]=1.f; }

template<typename K> void launch(K kern, dim3 grid, dim3 block, int cluster, Args a, cudaStream_t s, bool pdl){
  cudaLaunchConfig_t cfg{}; cfg.gridDim=grid; cfg.blockDim=block; cfg.stream=s; cudaLaunchAttribute at[2]; int n=0;
  if(pdl){ at[n].id=cudaLaunchAttributeProgrammaticStreamSerialization; at[n].val.programmaticStreamSerializationAllowed=1; n++; }
  if(cluster>1){ at[n].id=cudaLaunchAttributeClusterDimension; at[n].val.clusterDim={ (unsigned)cluster,1,1}; n++; }
  cfg.attrs=at; cfg.numAttrs=n; CK(cudaLaunchKernelEx(&cfg,kern,a));
}
int main(int argc,char**argv){
  int T = argc>1?atoi(argv[1]):1; int S = argc>2?atoi(argv[2]):2; int reps=argc>3?atoi(argv[3]):300;
  size_t nP=(size_t)S*T*H; float *P,*s1,*gp,*gn,*a2,*b2,*s2,*sink; __nv_bfloat16* out; float4* fb; size_t fbytes=192ull<<20;
  CK(cudaMalloc(&P,nP*4)); CK(cudaMalloc(&s1,(size_t)T*H*4)); CK(cudaMalloc(&gp,H*4)); CK(cudaMalloc(&gn,H*4)); CK(cudaMalloc(&a2,H*4)); CK(cudaMalloc(&b2,H*4));
  CK(cudaMalloc(&s2,(size_t)T*H*4)); CK(cudaMalloc(&out,(size_t)T*H*2)); CK(cudaMalloc(&sink,16)); CK(cudaMalloc(&fb,fbytes)); CK(cudaMemset(fb,0,fbytes));
  std::vector<float> h(H); for(int i=0;i<H;i++) h[i]=0.001f*(i%17)-0.01f;
  CK(cudaMemcpy(gp,h.data(),H*4,cudaMemcpyHostToDevice)); CK(cudaMemcpy(gn,h.data(),H*4,cudaMemcpyHostToDevice));
  for(int i=0;i<H;i++) h[i]=0.9f+0.001f*(i%5); CK(cudaMemcpy(a2,h.data(),H*4,cudaMemcpyHostToDevice)); for(int i=0;i<H;i++) h[i]=0.3f; CK(cudaMemcpy(b2,h.data(),H*4,cudaMemcpyHostToDevice));
  std::vector<float> hs((size_t)T*H); for(size_t i=0;i<hs.size();i++) hs[i]=((i*2654435761u)%1000)*0.001f-0.5f; CK(cudaMemcpy(s1,hs.data(),hs.size()*4,cudaMemcpyHostToDevice));
  Args a{P,s1,gp,gn,a2,b2,s2,out,S,T};
  cudaStream_t st; CK(cudaStreamCreate(&st));
  CK(cudaFuncSetAttribute(bnd_cluster<16>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
  const char* names[]={"none(prod only)","empty(wait only)","single512","single1024","single256","cluster4x128","cluster8x128","cluster16x128"};
  std::vector<float> res;
  std::vector<std::vector<float>> outs;
  for(int v=0;v<8;v++){
    cudaGraph_t g; cudaGraphExec_t ge;
    CK(cudaStreamBeginCapture(st,cudaStreamCaptureModeGlobal));
    flush_kernel<<<528,1024,0,st>>>(fb,fbytes/16,sink);
    { cudaLaunchConfig_t cfg{}; cfg.gridDim=128; cfg.blockDim=256; cfg.stream=st; CK(cudaLaunchKernelEx(&cfg,producer,P,(int)nP,0.5f)); }
    switch(v){
      case 1: launch(bnd_empty,dim3(T),dim3(128),1,a,st,true); break;
      case 2: launch(bnd_single<512>,dim3(T),dim3(512),1,a,st,true); break;
      case 3: launch(bnd_single<1024>,dim3(T),dim3(1024),1,a,st,true); break;
      case 4: launch(bnd_single<256>,dim3(T),dim3(256),1,a,st,true); break;
      case 5: launch(bnd_cluster<4>,dim3(T*4),dim3(128),4,a,st,true); break;
      case 6: launch(bnd_cluster<8>,dim3(T*8),dim3(128),8,a,st,true); break;
      case 7: launch(bnd_cluster<16>,dim3(T*16),dim3(128),16,a,st,true); break;
    }
    CK(cudaStreamEndCapture(st,&g)); CK(cudaGraphInstantiate(&ge,g,0));
    for(int i=0;i<20;i++) CK(cudaGraphLaunch(ge,st)); CK(cudaStreamSynchronize(st));
    cudaEvent_t e0,e1; cudaEventCreate(&e0); cudaEventCreate(&e1); std::vector<float> ms;
    for(int rep=0;rep<5;rep++){ cudaEventRecord(e0,st); for(int i=0;i<reps;i++) CK(cudaGraphLaunch(ge,st)); cudaEventRecord(e1,st); CK(cudaEventSynchronize(e1)); float m; cudaEventElapsedTime(&m,e0,e1); ms.push_back(m*1000.f/reps); }
    std::sort(ms.begin(),ms.end()); res.push_back(ms[2]);
    std::vector<float> o((size_t)T*H); CK(cudaMemcpy(o.data(),s2,o.size()*4,cudaMemcpyDeviceToHost)); outs.push_back(o);
    printf("%-18s median graph us = %8.2f  (min %.2f max %.2f)\n",names[v],ms[2],ms[0],ms[4]);
  }
  for(int v=2;v<8;v++){ double md=0; for(size_t i=0;i<outs[v].size();i++) md=fmax(md,fabs(outs[v][i]-outs[2][i])); printf("maxdiff s2 %s vs single512: %g\n",names[v],md); }
  for(int v=2;v<8;v++) printf("marginal vs producer-only  %-16s %+7.2f us   vs wait-only %+7.2f us\n",names[v],res[v]-res[0],res[v]-res[1]);
  return 0;
}
