#!/usr/bin/env python3
"""k12probe: P1 + P2 of dev/research/GROKBOT_answer_2026-10-29r_12bit_plan.md. Measurement only (H200, no okc).

P1, m = 128, on the real c12 planes of pooler [4096 x 8192] and unpooler [8192 x 4096] (reference weights, seed 5151).
One kernel family k12p<ARM, CN, PF, WAIT> on the D1 grid: R = 128 weight rows per CTA (2 consumer warpgroups x 64
rows), all 128 tokens on wgmma N, split-K over S CTAs of a cluster, x multicast over CN row tiles (cluster = CN x S,
rank = n_sub * S + s), a 6-stage x TMA ring fed by a producer warpgroup (384 threads, setmaxnreg 40 / 232, 1 CTA / SM).
  arm 1  LDG the 12-bit planes into registers (PF k-blocks deep, v18 m32w loader), XOR into a sink   -> weight TB/s
  arm 2  + dec() + escape patch (v18 m32w code)                                                       -> TB/s
  arm 3  + x TMA ring, CN = 1 / 2 / 4 (multicast), consumers wait, then release; no MMA               -> TB/s, x L2->SM
  arm 4  + RS wgmma m64n128k16 (A = decoded planes in registers), wait_group 0 vs 1 (A double-buffered),
         DSMEM split-K reduce, BF16 store: the full D1 kernel, output checked against the reference
  cublas torch.mm in the same harness (judge medians of our board kernels: 20.53 / 18.91 us).
P2, m = 32 (d32 qkv_gate / pooler): v18 m32w_gemm<32,64,1,2,2,true,1> split 8 as-is (wait_group 0, Q 2) vs the same
kernel with wait_group 1 + double-buffered A at Q 4, and wait_group 0 at Q 4 (separates the ring depth from the wait).
Timing: one launch per CUDA graph, cold L2 (256 MB flush before every replay), every config of a shape interleaved in
rotating order, K12_ROUNDS rounds (default 25), median.

  python3 -u dev/k12probe/k12probe.py run [OUTDIR]   (repo root; H200)
  python3 -u dev/k12probe/k12probe.py ncu            (one launch per selected config inside cudaProfilerStart / Stop)
  python3 -u dev/k12probe/k12probe.py warm           (build only; localwarm)
  python3 -u dev/k12probe/k12probe.py smoke          (this PC's sm_120: arms 1-3 only, no wgmma; hang / fault check)
  python3 dev/k12probe/k12probe.py source [hopper|smoke] > k12.cu
"""
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
import k12_v18 as v18  # noqa: E402  (verbatim v18 pieces, MIT, see k12_v18.py)

P1_SHAPES = {"pooler": (4096, 8192), "unpooler": (8192, 4096)}
P1_M = 128
P1_S = (2, 4)
JUDGE_US = {"pooler": 20.53, "unpooler": 18.91}  # v16 judge medians of the board kernels (29r, board job 9217ec59)
P2_SHAPES = {"qkv_gate": (2304, 8192), "pooler": (4096, 8192)}
P2_M = 32
P2_SPLIT = 8
LEAD2_US = {"qkv_gate": (13.84, 11.94), "pooler": (18.32, 16.14)}  # 0571: m32w as-is vs board (judge_replica, Grok)
ROUNDS = int(os.environ.get("K12_ROUNDS", "25"))


def p1_instances(hopper=True):
    """(ARM, CN, PF, WAIT). Arms 1 / 2 never touch x: CN 1 (cluster = S)."""
    out = []
    for pf in (2, 4):
        out += [(1, 1, pf, 0), (2, 1, pf, 0)] + [(3, cn, pf, 0) for cn in (1, 2, 4)]
        if hopper:
            out += [(4, cn, pf, w) for cn in (1, 2) for w in (0, 1)]
    return out


# (BN, R, WK, PF, Q, C12, CAP, WAIT); WAIT -1 = v18 m32w_gemm verbatim (the d32 config of tt_mw_CONFIGS, split 8)
P2_INST = [(32, 64, 1, 2, 2, True, 1, -1), (32, 64, 1, 2, 4, True, 1, 0), (32, 64, 1, 2, 4, True, 1, 1)]


def mma_src(n, wait, name):
    """v18 tt_mw_mma with the wait_group depth as a parameter (wait 0 reproduces v18's text exactly)."""
    nr = n // 2
    regs = ','.join((f'%{i}' for i in range(nr)))
    outs = ','.join((f'"+f"(d[{i}])' for i in range(nr)))
    inputs = ','.join([f'"r"(a[{i}])' for i in range(16)] + [f'"l"(b+{2 * i})' for i in range(4)])
    ops = ['wgmma.fence.sync.aligned;']
    for kk in range(4):
        ar = ','.join((f'%{nr + 4 * kk + i}' for i in range(4)))
        ops.append(f'wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, {{{ar}}}, %{nr + 16 + kk}, 1, 1, 1, 0;')
    ops.append(f'wgmma.commit_group.sync.aligned; wgmma.wait_group.sync.aligned {wait};')
    return f'D void {name}(float* d,uint32_t* a,uint64_t b) {{asm volatile("' + ' '.join(ops) + f'" : {outs} : {inputs} : "memory");}}'


for _n in (16, 32, 64):
    assert mma_src(_n, 0, f"mma{_n}") == v18.tt_mw_mma(_n), _n

MMA_DISPATCH = r'''
template<int W> D void mma128w(float* d,uint32_t* a,uint64_t b) {
  if constexpr(W==0)mma128_w0(d,a,b); else mma128_w1(d,a,b);
}
template<int BN,int W> D void mmaw(float* d,uint32_t* a,uint64_t b) {
  if constexpr(W==0) {
    if constexpr(BN==16)mma16(d,a,b);
    if constexpr(BN==32)mma32(d,a,b);
    if constexpr(BN==64)mma64(d,a,b);
  } else {
    if constexpr(BN==16)mma16_w1(d,a,b);
    if constexpr(BN==32)mma32_w1(d,a,b);
    if constexpr(BN==64)mma64_w1(d,a,b);
  }
}
'''


def m32v_core():
    """v18 m32w_gemm -> m32v_gemm<..., WAIT>: wait_group WAIT after each k-block's 4 wgmmas, A double-buffered (a2[p & 1]),
    the x slot of block i - 1 refilled after block i's wait_group 1, a final wait_group 0. Five exact text edits."""
    c = v18.tt_mw_CUDA_CORE
    reps = [
        ("template<int BN,int R,int WK,int PF,int Q,bool C12,int CAP>\n__global__ __launch_bounds__(128*WK,CAP) void m32w_gemm(",
         "template<int BN,int R,int WK,int PF,int Q,bool C12,int CAP,int WAIT>\n__global__ __launch_bounds__(128*WK,CAP) void m32v_gemm("),
        ("  #pragma unroll 1\n  for(int ib=0;ib<nkb;ib+=PF) {",
         "  static_assert(WAIT==0 || PF%2==0,\"PF even: the A buffer is p&1\");\n  uint32_t a2[2][16];\n"
         "  #pragma unroll 1\n  for(int ib=0;ib<nkb;ib+=PF) {"),
        ("      uint32_t a[16];\n", "      uint32_t* a=a2[WAIT?(p&1):0];\n"),
        ("      if constexpr(BN==16)mma16(acc,a,desc(base+s*SB));\n      if constexpr(BN==32)mma32(acc,a,desc(base+s*SB));\n"
         "      if constexpr(BN==64)mma64(acc,a,desc(base+s*SB));\n",
         "      mmaw<BN,WAIT>(acc,a,desc(base+s*SB));\n"),
        ("      loadx(i+Q);\n", "      if constexpr(WAIT==0)loadx(i+Q); else if(i>0)loadx(i-1+Q);\n"),
        ("  __syncthreads();\n  if(tid%128==0) {\n    for(int s=0;s<Q;s++)asm volatile(\"mbarrier.inval",
         "  if constexpr(WAIT>0) {\n    asm volatile(\"wgmma.wait_group.sync.aligned 0;\" ::: \"memory\");\n    #pragma unroll\n"
         "    for(int j=0;j<BN/2;j++)asm volatile(\"\":\"+f\"(acc[j])::\"memory\");\n  }\n"
         "  __syncthreads();\n  if(tid%128==0) {\n    for(int s=0;s<Q;s++)asm volatile(\"mbarrier.inval"),
    ]
    for a, b in reps:
        assert c.count(a) == 1, a[:70]
        c = c.replace(a, b)
    return c


K12_CUDA = r'''
// ================= k12probe (Opus #1, 2026-10-29): the D1 kernel family, arms 1-4 =================
D uint32_t k_mapa(uint32_t a,int r) {uint32_t o;asm volatile("mapa.shared::cluster.u32 %0,%1,%2;":"=r"(o):"r"(a),"r"(r));return o;}
D void k_arrive_remote(uint32_t a) {asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _,[%0];"::"r"(a):"memory");}
// cluster-scope acquire (these barriers get remote arrivals / multicast bytes) and a 1 us suspend-time hint, as in zg v4:
// without it the multicast arms ran ~10^4x slow on this PC's sm_120 (a waiter not woken by a remote completion sleeps
// for the system limit); on sm_90 a completed phase wakes the waiter either way
D bool k_try(uint32_t b,uint32_t ph) {
  uint32_t ok;
  asm volatile("{.reg .pred p; mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p,[%1],%2,%3; selp.u32 %0,1,0,p;}"
               :"=r"(ok):"r"(b),"r"(ph),"r"(1000):"memory");
  return ok!=0;
}
// v18's spin, plus a ~1 s clock64 bound after the first failed try: a probe bug sets *err and skips the remaining waits
// instead of hanging the box job
D void k_wait(uint32_t b,uint32_t ph,uint32_t* err,bool& dead) {
  if(dead||k_try(b,ph))return;
  const long long t0=clock64();
  while(!k_try(b,ph)) {
    if(clock64()-t0>(1ll<<31)) {dead=true;atomicOr(err,1u);return;}
  }
}
// x rows [row, row + KBN / CN) multicast into the same smem offset of every CTA in mask (each CTA's full barrier there
// receives the bytes)
D void k_tma_mc(uint32_t d,const void* map,int k,int row,uint32_t b,uint16_t mask,uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster.L2::cache_hint"
               " [%0],[%1,{%2,%3}],[%4],%5,%6;"
               ::"r"(d),"l"(map),"r"(k),"r"(row),"r"(b),"h"(mask),"l"(pol):"memory");
}
constexpr int KR=128,KBN=128,KQ=6,KSB=KBN*128,KRP=KR+4,KNT=256;
constexpr int K12_SMEM=(KQ*KSB>KBN*KRP*4?KQ*KSB:KBN*KRP*4)+1024;
// planes: [n / 128][k / 64][8 warps][3 x 32 lanes] uint4 (v18's per-16-row c12 unit, 1536 B); escapes: 64 words per
// (tile, split rank, warp), v18 entry format (k-block relative to the rank's first, lane, register, half, xor7)
// 384 threads: warpgroup 0 = producer (setmaxnreg 40; warp 0 lane 0 drives the x ring), warpgroups 1-2 = consumers
// (setmaxnreg 232). A lone producer warp would put 3 warps on one SM sub-partition and cap every thread at 168 regs.
template<int ARM,int CN,int PF,int WAIT>
__global__ __launch_bounds__(384,1) void k12p(const __grid_constant__ CUtensorMap tx,const uint4* __restrict__ w,
    const uint32_t* __restrict__ esc,__nv_bfloat16* __restrict__ out,uint32_t* __restrict__ sinkp,int m,int n,int k,
    int S,uint32_t t0,uint32_t t1) {
  static_assert(PF%2==0,"PF even: the A double buffer is a[p&1]");
  extern __shared__ uint8_t kraw[];
  __shared__ __align__(8) uint64_t kbars[2*KQ];
  const uint32_t sraw=addr(kraw),sbase=(sraw+1023u)&~1023u;
  float* part=reinterpret_cast<float*>(kraw+(sbase-sraw));
  const int tid=threadIdx.x,warp=tid>>5,lane=tid&31;
  const int CS=CN*S,cid=blockIdx.x/CS,crank=blockIdx.x-cid*CS,n_sub=crank/S,rank=crank-n_sub*S,tile=cid*CN+n_sub;
  const int nkt=k/64,kb0=nkt*rank/S,nk=nkt*(rank+1)/S-kb0;
  const uint32_t full0=addr(&kbars[0]),empty0=addr(&kbars[KQ]);
  bool dead=false;
  if constexpr(ARM>=3) {
    if(tid==0) {
      for(int s=0;s<KQ;s++) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" :: "r"(full0+8*s) : "memory");
        asm volatile("mbarrier.init.shared::cta.b64 [%0],%1;" :: "r"(empty0+8*s),"r"(8*CN) : "memory");
      }
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    if(CS>1)cluster_sync();  // every barrier of the cluster exists before any multicast or remote arrive
  }
  uint32_t sink=0;
  if(warp<4) {  // producer warpgroup: warp 0 lane 0 drives the x ring
#if K12_HOPPER
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");
#endif
    if constexpr(ARM>=3) {
      if(tid==0) {
        uint64_t px;asm volatile("createpolicy.fractional.L2::evict_last.b64 %0,1.0;":"=l"(px));
        uint16_t mask=0;
        for(int z=0;z<CN;z++)mask|=uint16_t(1u<<(z*S+rank));
        int s=0;uint32_t ph=0;
        for(int i=0;i<nk;i++) {
          k_wait(empty0+8*s,ph^1u,sinkp,dead);
          asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;" :: "r"(full0+8*s),"r"(KSB) : "memory");
#if K12_NOMC  // smoke diagnostic only: same cross-CTA ring protocol, every CTA loads its whole tile (no multicast)
          if constexpr(true) { (void)mask; asm volatile("" ::: "memory"); }
          tma(sbase+s*KSB,&tx,(kb0+i)*64,0,full0+8*s,px);
          if constexpr(false)
#else
          if constexpr(CN==1)tma(sbase+s*KSB,&tx,(kb0+i)*64,0,full0+8*s,px);
          else
#endif
          k_tma_mc(sbase+s*KSB+n_sub*(KSB/CN),&tx,(kb0+i)*64,n_sub*(KBN/CN),full0+8*s,mask,px);
          if(++s==KQ){s=0;ph^=1u;}
        }
      }
      __syncwarp();
      if(CS>1)cluster_sync();  // arm 3: final; arm 4: partial tiles written
      if(ARM==4 && CS>1)cluster_sync();  // arm 4: peers done reading
    }
  } else {  // consumer warps 4-11: warp cw = warp - 4 owns weight rows 16 cw .. 16 cw + 15 of the tile (warpgroup cw / 4)
#if K12_HOPPER
    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;" ::: "memory");
#endif
    const int cw=warp-4;
    uint64_t pw;asm volatile("createpolicy.fractional.L2::evict_first.b64 %0,1.0;":"=l"(pw));
    uint32_t e0=0xffffffffu,e1=0xffffffffu,nxt=0xffffffffu;int ep=0;
    if constexpr(ARM>=2) {
      const uint32_t* el=esc+((size_t)(tile*S+rank)*8+cw)*64;
      e0=el[lane];e1=el[lane+32];nxt=__shfl_sync(0xffffffffu,e0,0);
    }
    const uint4* wsrc=w+((size_t)(tile*nkt+kb0)*8+cw)*96+lane;
    uint4 raw[PF][3];
    auto load=[&](int slot,int i) {
      if(i<nk) {
        const uint4* src=wsrc+(size_t)i*768;
        #pragma unroll
        for(int l=0;l<3;l++)raw[slot][l]=ldw(src+l*32,pw);
      }
    };
    #pragma unroll
    for(int p=0;p<PF;p++)load(p,p);
    float acc[KBN/2];
    #pragma unroll
    for(int j=0;j<KBN/2;j++)asm volatile("mov.b32 %0,0;":"=f"(acc[j]));
    uint32_t a[2][16];
    auto release=[&](int st) {  // one arrival per consumer warp on the stage's empty barrier of every CTA sharing it
      if(lane==0) {
        if constexpr(CN==1)arrive(empty0+8*st);
        else {
          #pragma unroll
          for(int z=0;z<CN;z++)k_arrive_remote(k_mapa(empty0+8*st,z*S+rank));
        }
      }
    };
    int s=0,ps=0;uint32_t ph=0;
    #pragma unroll 1
    for(int ib=0;ib<nk;ib+=PF) {
      #pragma unroll
      for(int p=0;p<PF;p++) {
        const int i=ib+p;if(i>=nk)break;
        uint32_t* A=a[p&1];
        if constexpr(ARM==1) {
          #pragma unroll
          for(int l=0;l<3;l++)sink^=raw[p][l].x^raw[p][l].y^raw[p][l].z^raw[p][l].w;
        } else {
          dec(raw[p][0].x,raw[p][0].y,raw[p][2].x,t0,t1,A);
          dec(raw[p][0].z,raw[p][0].w,raw[p][2].y,t0,t1,A+4);
          dec(raw[p][1].x,raw[p][1].y,raw[p][2].z,t0,t1,A+8);
          dec(raw[p][1].z,raw[p][1].w,raw[p][2].w,t0,t1,A+12);
        }
        load(p,i+PF);
        if constexpr(ARM>=2) {
          while((nxt>>18)==uint32_t(i)) {
            if(lane==int((nxt>>13)&31u))patch(A,nxt);
            ++ep;
            uint32_t ev=ep<32?e0:e1;
            nxt=__shfl_sync(0xffffffffu,ev,ep&31);
            if(ep>=64)nxt=0xffffffffu;
          }
        }
        if constexpr(ARM==2 || ARM==3) {  // arms 2 / 3 keep the decoded A alive through the sink
          #pragma unroll
          for(int r=0;r<16;r++)sink^=A[r];
        }
        if constexpr(ARM>=3) {
          k_wait(full0+8*s,ph,sinkp,dead);
          if constexpr(ARM==3) release(s);
          else {
#if K12_HOPPER
            #pragma unroll
            for(int j=0;j<KBN/2;j++)asm volatile("":"+f"(acc[j])::"memory");
            mma128w<WAIT>(acc,A,desc(sbase+s*KSB));
            #pragma unroll
            for(int j=0;j<KBN/2;j++)asm volatile("":"+f"(acc[j])::"memory");
#endif
            if constexpr(WAIT==0)release(s); else if(i>0)release(ps);
          }
          ps=s;if(++s==KQ){s=0;ph^=1u;}
        }
      }
    }
    if constexpr(ARM==4) {
#if K12_HOPPER
      if constexpr(WAIT>0) {
        asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
        #pragma unroll
        for(int j=0;j<KBN/2;j++)asm volatile("":"+f"(acc[j])::"memory");
      }
#endif
      asm volatile("bar.sync 1,256;" ::: "memory");  // every consumer warp's wgmma groups are done with the ring
      const int g=lane>>2,q4=lane&3,row=(cw>>2)*64+(cw&3)*16+g;
      #pragma unroll
      for(int j=0;j<KBN/8;j++) {
        const int t=8*j+2*q4;
        #pragma unroll
        for(int h=0;h<2;h++) {
          part[t*KRP+row+8*h]=acc[4*j+2*h];
          part[(t+1)*KRP+row+8*h]=acc[4*j+2*h+1];
        }
      }
      // split-K reduce over the S CTAs of this row tile (DSMEM), BF16 store
      if(CS>1)cluster_sync(); else asm volatile("bar.sync 1,256;" ::: "memory");
      const int ctid=tid-128;
      for(int q=ctid+rank*KNT;q<KBN*(KR/4);q+=KNT*S) {
        const int token=q/(KR/4),row=(q%(KR/4))*4;
        if(token>=m)continue;
        float4 sum=make_float4(0.f,0.f,0.f,0.f);
        for(int pp=0;pp<S;pp++) {
          uint32_t remote=sbase+uint32_t((token*KRP+row)*4);
          if(CS>1)remote=k_mapa(remote,n_sub*S+pp);
          float4 v;
          asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3},[%4];":"=f"(v.x),"=f"(v.y),"=f"(v.z),"=f"(v.w):"r"(remote):"memory");
          sum.x+=v.x;sum.y+=v.y;sum.z+=v.z;sum.w+=v.w;
        }
        __nv_bfloat162 lo=__floats2bfloat162_rn(sum.x,sum.y),hi=__floats2bfloat162_rn(sum.z,sum.w);
        *(uint2*)(out+(size_t)token*n+tile*KR+row)=make_uint2(*(uint32_t*)&lo,*(uint32_t*)&hi);
      }
      if(CS>1)cluster_sync();  // no CTA leaves while a peer still reads its partial tile
    } else {
      if(sink==0x9e3779b9u)sinkp[1+(tid&255)]=sink;
      // arm 3: no CTA leaves while a peer may still multicast into it or arrive on its barriers
      if(ARM==3 && CS>1)cluster_sync();
    }
  }
}
'''

HOST_T = r'''
template<int ARM,int CN,int PF,int WAIT>
static int k12_cfg(cudaLaunchConfig_t& cfg,cudaLaunchAttribute& attr,int n,int S,cudaStream_t st) {
  auto kern=k12p<ARM,CN,PF,WAIT>;
  static bool ready=false;
  if(!ready) {
    int rc=int(cudaFuncSetAttribute(kern,cudaFuncAttributeMaxDynamicSharedMemorySize,K12_SMEM));if(rc)return rc;
    rc=int(cudaFuncSetAttribute(kern,cudaFuncAttributeNonPortableClusterSizeAllowed,1));if(rc)return rc;
    ready=true;
  }
  if(n%(KR*CN) || CN*S>16 || S<1)return -2;
  cfg={};cfg.gridDim=dim3((n/KR)*S);cfg.blockDim=dim3(384);cfg.dynamicSmemBytes=K12_SMEM;cfg.stream=st;
  attr={};attr.id=cudaLaunchAttributeClusterDimension;attr.val.clusterDim.x=unsigned(CN*S);attr.val.clusterDim.y=1;attr.val.clusterDim.z=1;
  cfg.attrs=&attr;cfg.numAttrs=1;
  return 0;
}
template<int ARM,int CN,int PF,int WAIT>
int k12_launch_t(const void* x,const void* w,const void* e,void* out,void* sink,int m,int n,int k,int S,uint64_t tab,cudaStream_t st) {
  if(k%64 || k/64<S)return -3;
  CUtensorMap tx;int rc=map(&tx,x,m,k,K12_NOMC?KBN:KBN/CN);if(rc)return rc;
  cudaLaunchConfig_t cfg;cudaLaunchAttribute attr;
  rc=k12_cfg<ARM,CN,PF,WAIT>(cfg,attr,n,S,st);if(rc)return rc;
  return int(cudaLaunchKernelEx(&cfg,k12p<ARM,CN,PF,WAIT>,tx,(const uint4*)w,(const uint32_t*)e,(__nv_bfloat16*)out,
                                (uint32_t*)sink,m,n,k,S,uint32_t(tab),uint32_t(tab>>32)));
}
template<int ARM,int CN,int PF,int WAIT>
int k12_occ_t(int n,int S) {
  cudaLaunchConfig_t cfg;cudaLaunchAttribute attr;
  int rc=k12_cfg<ARM,CN,PF,WAIT>(cfg,attr,n,S,0);if(rc)return -1000+rc;
  int nc=0;rc=int(cudaOccupancyMaxActiveClusters(&nc,k12p<ARM,CN,PF,WAIT>,&cfg));
  return rc?-rc:nc;
}
'''

HOST_M32 = r'''
// v18 launch_t (tt_mw_CUDA_HOST) with the kernel chosen by WAIT: -1 = v18 m32w_gemm verbatim, else m32v_gemm
template<int BN,int R,int WK,int PF,int Q,bool C12,int CAP,int WAIT>
static auto m32_kern() {
  if constexpr(WAIT<0) return m32w_gemm<BN,R,WK,PF,Q,C12,CAP>; else return m32v_gemm<BN,R,WK,PF,Q,C12,CAP,WAIT>;
}
template<int BN,int R,int WK,int PF,int Q,bool C12,int CAP,int WAIT>
int m32_launch_t(const void* x,const void* w,const void* e,void* out,int m,int n,int k,int split,uint64_t tab,cudaStream_t st) {
  CUtensorMap tx;int rc=map(&tx,x,m,k,BN);if(rc)return rc;
  constexpr int a=WK*((Q*(BN*128+8)+1023)/1024*1024),b=WK*BN*(R+4)*4,smem=a>b?a:b;
  auto kern=m32_kern<BN,R,WK,PF,Q,C12,CAP,WAIT>();
  static bool ready=false;
  if(!ready) {
    rc=int(cudaFuncSetAttribute(kern,cudaFuncAttributeMaxDynamicSharedMemorySize,smem));if(rc)return rc;
    rc=int(cudaFuncSetAttribute(kern,cudaFuncAttributeNonPortableClusterSizeAllowed,1));if(rc)return rc;
    ready=true;
  }
  cudaLaunchConfig_t cfg={};cfg.gridDim=dim3((n/R)*split,(m+BN-1)/BN);cfg.blockDim=dim3(128*WK);cfg.dynamicSmemBytes=smem;cfg.stream=st;
  cudaLaunchAttribute attr={};attr.id=cudaLaunchAttributeClusterDimension;attr.val.clusterDim={unsigned(split),1,1};
  if(split>1){cfg.attrs=&attr;cfg.numAttrs=1;}
  return int(cudaLaunchKernelEx(&cfg,kern,tx,(const uint4*)w,(const uint32_t*)e,(__nv_bfloat16*)out,m,n,k,split,uint32_t(tab),uint32_t(tab>>32)));
}
'''

CPP = r'''
#include <pybind11/pybind11.h>
#include <stdint.h>
int launch(int,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,int,int,int,int,uint64_t,uint64_t);
int info(int);
int occ(int,int,int);
'''


def instances(hopper=True):
    """[(kind, params)], ids = list positions."""
    return [("k12", p) for p in p1_instances(hopper)] + ([("m32", p) for p in P2_INST] if hopper else [])


def dispatch(insts):
    launch, info, occ = [], [], []
    for i, (kind, p) in enumerate(insts):
        if kind == "k12":
            t = ",".join(str(v) for v in p)
            launch.append(f"case {i}: return k12_launch_t<{t}>((void*)x,(void*)w,(void*)e,(void*)out,(void*)sink,m,n,k,S,tab,(cudaStream_t)st);")
            info.append(f"case {i}: cudaFuncGetAttributes(&fa,k12p<{t}>);break;")
            occ.append(f"case {i}: return k12_occ_t<{t}>(n,S);")
        else:
            bn, r, wk, pf, q, c12, cap, wait = p
            t = f"{bn},{r},{wk},{pf},{q},{str(c12).lower()},{cap},{wait}"
            launch.append(f"case {i}: return m32_launch_t<{t}>((void*)x,(void*)w,(void*)e,(void*)out,m,n,k,S,tab,(cudaStream_t)st);")
            info.append(f"case {i}: cudaFuncGetAttributes(&fa,m32_kern<{t}>());break;")
    nl = "\n  "
    return (f"int launch(int id,uint64_t x,uint64_t w,uint64_t e,uint64_t out,uint64_t sink,int m,int n,int k,int S,uint64_t tab,uint64_t st) {{\n"
            f"  switch(id) {{\n  {nl.join(launch)}\n  }}\n  return -1;\n}}\n"
            f"int info(int id) {{cudaFuncAttributes fa={{}};switch(id) {{\n  {nl.join(info)}\n  default: return -1;}}\n"
            f"  return fa.numRegs*10000+int(fa.localSizeBytes);}}\n"
            f"int occ(int id,int n,int S) {{switch(id) {{\n  {nl.join(occ)}\n  }}\n  return -1;}}\n")


def cuda_source(hopper=True):
    insts = instances(hopper)
    parts = [v18.tt_mw_CUDA_PREFIX, f"#define K12_HOPPER {int(hopper)}\n#define K12_NOMC {int(not hopper and bool(os.environ.get('K12_NOMC')))}\n"]
    if hopper:
        parts += [v18.tt_mw_mma(n) for n in (16, 32, 64)]
        parts += [mma_src(n, 1, f"mma{n}_w1") for n in (16, 32, 64)]
        parts += [mma_src(128, 0, "mma128_w0"), mma_src(128, 1, "mma128_w1"), MMA_DISPATCH, v18.tt_mw_CUDA_CORE, m32v_core()]
    parts += [K12_CUDA, v18.tt_mw_CUDA_MAP, HOST_T]
    if hopper:
        parts.append(HOST_M32)
    parts.append(dispatch(insts))
    return "\n".join(parts)


def build(hopper=True):
    from torch.utils.cpp_extension import load_inline
    src = cuda_source(hopper)
    name = ("k12p_" if hopper else "k12s_") + hashlib.sha256(src.encode()).hexdigest()[:12]
    arch = "-gencode=arch=compute_90a,code=sm_90a" if hopper else "-gencode=arch=compute_120,code=sm_120"
    t = time.time()
    ext = load_inline(name, CPP, cuda_sources=src, functions=["launch", "info", "occ"], no_implicit_headers=True,
                      with_pytorch_error_handling=False, extra_cuda_cflags=["-O3", "-std=c++20", "-lineinfo", arch],
                      verbose=bool(os.environ.get("K12_VERBOSE")))
    print(f"K12_BUILD {name} {time.time() - t:.1f}s", flush=True)
    return ext


# ---------------------------------------------------------------- packing (v18's c12 unit, R = 128 tiles)
def k12_pack(w, S):
    """v18 tt_mw_pack_weight's c12 path for 128-row tiles (8 warps x 16 rows) and an S-way K split. Same unit bytes,
    same escape entries; payload [n / 128][k / 64][8][1536 B], escapes grouped per (tile, rank, warp)."""
    import torch
    n, k = w.shape
    rw, total = 8, S
    assert w.dtype == torch.bfloat16 and n % 128 == 0 and k % 64 == 0 and k // 64 >= total
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 65535
    v = bits.view(n // 16, 2, 8, k // 64, 4, 2, 4, 2).permute(0, 3, 2, 6, 4, 5, 1, 7).reshape(n // 16, k // 64, 32, 32)
    esc = torch.full((n // 128 * total * rw, 64), -1, dtype=torch.int32, device=w.device)
    data, b, entries = v18.tt_mw_sm_c12_bytes(v)
    assert torch.equal(v18.tt_mw_sm_c12_unpack(data, b, entries), v), "c12 pack not exact"
    table = v18.tt_mw_sm_table(b) & 18446744073709551615
    er, ec, el, ev, xor7 = entries
    escapes, max_esc = er.numel(), 0
    if escapes:
        boundaries = torch.tensor([k // 64 * s // total for s in range(1, total)], device=w.device)
        rank = torch.bucketize(ec, boundaries, right=True)
        seq = ec - k // 64 * rank // total
        group = (er // rw * total + rank) * rw + er % rw
        max_esc = int(torch.bincount(group, minlength=esc.shape[0]).max())
        assert max_esc <= 64 and int(seq.max()) < (1 << 14) - 1, (max_esc, int(seq.max()))
        order = torch.argsort(group * (1 << 14) + seq)
        gs, ss = group[order], seq[order]
        pos = torch.arange(len(gs), device=w.device) - torch.searchsorted(gs, gs)
        entry = ss.long() << 18 | el[order].long() << 13 | (ev[order] // 2).long() << 8 | (ev[order] % 2).long() << 7 | xor7[order].long()
        esc[gs, pos] = v18.tt_mw__to_i32(entry)
    payload = data.view(n // 128, rw, k // 64, -1).permute(0, 2, 1, 3).contiguous().view(-1)
    return dict(w=payload, esc=esc, table=table, n=n, k=k, S=S, escapes=escapes, max_esc=max_esc, base=b)


# ---------------------------------------------------------------- timing
def graph_of(fn):
    import torch
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()
    return g


def time_graphs(graphs, flush, rounds):
    import torch
    names = list(graphs)
    times = {a: [] for a in names}
    for r in range(rounds):
        order = names[r % len(names):] + names[:r % len(names)]
        for a in order:
            flush.add_(1)
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            graphs[a].replay()
            e1.record()
            torch.cuda.synchronize()
            times[a].append(e0.elapsed_time(e1) * 1000.0)
    return times


def stats(v):
    q = statistics.quantiles(v, n=4)
    return {"med": round(statistics.median(v), 3), "iqr": round(q[2] - q[0], 3), "min": round(min(v), 3)}


def label(arm, cn, pf, wait, S):
    return f"a{arm}_cn{cn}_pf{pf}" + (f"_w{wait}" if arm == 4 else "") + f"_S{S}"


def p1_configs(ext, insts, hopper, shapes=P1_SHAPES):
    """[(layer, label, id, S, meta)] for every P1 instance x S that fits a cluster of <= 8."""
    out = []
    for layer in shapes:
        for S in P1_S:
            for i, (kind, p) in enumerate(insts):
                if kind != "k12":
                    continue
                arm, cn, pf, wait = p
                if cn * S > 8:
                    continue
                out.append((layer, label(arm, cn, pf, wait, S), i, S, dict(arm=arm, cn=cn, pf=pf, wait=wait, S=S)))
    return out


def run(outdir, hopper=True):
    import torch
    import reference
    os.makedirs(outdir, exist_ok=True)
    try:
        clk = subprocess.run(["nvidia-smi", "--query-gpu=name,clocks.sm,clocks.max.sm", "--format=csv,noheader"],
                             capture_output=True, text=True).stdout.strip()
    except Exception as ex:  # noqa: BLE001
        clk = f"n/a ({ex})"
    print(f"K12_GPU {clk}", flush=True)
    ext = build(hopper)
    insts = instances(hopper)
    res = {"gpu": clk, "rounds": ROUNDS, "hopper": hopper, "instances": {}, "p1": {}, "p2": {}}
    for i, (kind, p) in enumerate(insts):
        v = ext.info(i)
        res["instances"][i] = {"kind": kind, "params": list(p), "regs": v // 10000, "local_bytes": v % 10000}
        print(f"K12_INST {i} {kind} {p} regs {v // 10000} local {v % 10000}", flush=True)
    weights = reference.generate_weights(reference.WEIGHTS_SEED, device="cuda")
    flush = torch.empty(64 * 1024 * 1024, dtype=torch.int32, device="cuda")
    sink = torch.zeros(1024, dtype=torch.int32, device="cuda")
    stream = lambda: torch.cuda.current_stream().cuda_stream  # noqa: E731  (the capture stream inside a graph)
    keep = []
    for layer, (n, k) in P1_SHAPES.items():
        W = weights[layer]
        data = reference.generate_input(P1_M, layer, seed=4242 + P1_M, device="cuda")
        x = data["x"]
        assert tuple(x.shape) == (P1_M, k) and data["config"]["n"] == n
        packs = {S: k12_pack(W, S) for S in P1_S}
        for S, pk in packs.items():
            print(f"K12_PACK {layer} S{S} escapes {pk['escapes']} ({pk['escapes'] / (n * k):.2e}/w) max/group {pk['max_esc']} "
                  f"base {pk['base']} bytes {pk['w'].numel() * pk['w'].element_size()}", flush=True)
        graphs, meta = {}, {}
        for lay, lab, i, S, m_ in p1_configs(ext, insts, hopper, {layer: None}):
            pk = packs[S]
            out = torch.zeros((P1_M, n), dtype=torch.bfloat16, device="cuda")
            keep.append(out)
            fn = (lambda i=i, pk=pk, out=out, S=S: ext.launch(i, x.data_ptr(), pk["w"].data_ptr(), pk["esc"].data_ptr(),
                                                             out.data_ptr(), sink.data_ptr(), P1_M, n, k, S, pk["table"], stream()))
            sink.zero_()
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            rc = fn()
            e1.record()
            torch.cuda.synchronize()
            err = int(sink[0].item())
            eager_us = e0.elapsed_time(e1) * 1000.0
            row = dict(m_, rc=rc, err=err, eager_us=round(eager_us, 1), occ_clusters=ext.occ(i, n, S), grid=(n // 128) * S,
                       cluster=m_["cn"] * S)
            if not rc and eager_us > 2000:  # a stalled barrier protocol: skip instead of timing 25 rounds of it
                err = row["err"] = 2
            if rc or err:
                print(f"K12_FAIL {layer} {lab} rc {rc} err {err}", flush=True)
                res["p1"].setdefault(layer, {})[lab] = row
                continue
            if m_["arm"] == 4:
                ok, msg = reference.check_implementation(data, out, weights)
                row["check"] = bool(ok)
                row["check_msg"] = msg
                row["maxdiff_vs_mm"] = float((out.float() - (x @ W.T).float()).abs().max())
                print(f"K12_CHECK {layer} {lab} {'OK' if ok else 'BAD'} {msg}", flush=True)
                if not ok:
                    res["p1"].setdefault(layer, {})[lab] = row
                    continue
            graphs[lab] = graph_of(fn)
            meta[lab] = row
        oc = torch.empty((P1_M, n), dtype=torch.bfloat16, device="cuda")
        keep.append(oc)
        graphs["cublas"] = graph_of(lambda: torch.mm(x, W.t(), out=oc))
        meta["cublas"] = {"arm": "cublas"}
        times = time_graphs(graphs, flush, ROUNDS)
        wbytes = n * k * 1.5
        for lab, v in times.items():
            row = meta[lab]
            row.update(stats(v))
            t = row["med"]
            if lab != "cublas":
                row["w_tbps"] = round(wbytes / t / 1e6, 3)
                if row["arm"] >= 3:
                    row["x_l2_mb"] = round(n * k * 2 / row["cn"] / 1e6, 1)
                    row["l2sm_tbps"] = round((wbytes + n * k * 2 / row["cn"]) / t / 1e6, 3)
            row["tflops"] = round(2 * P1_M * n * k / t / 1e6, 1)
            res["p1"].setdefault(layer, {})[lab] = row
        for lab, row in sorted(res["p1"][layer].items(), key=lambda kv: kv[1].get("med", 1e9)):
            print(f"K12_T {layer:9s} {lab:22s} med {row.get('med', -1):8.2f} us iqr {row.get('iqr', -1):5.2f}  "
                  f"W {row.get('w_tbps', 0):5.2f} TB/s  L2->SM {row.get('l2sm_tbps', 0):5.2f} TB/s  occ {row.get('occ_clusters', '-')}"
                  f"/{row.get('grid', 0) // max(1, row.get('cluster', 1))} clusters", flush=True)
        del graphs
        torch.cuda.synchronize()
    if hopper:
        run_p2(ext, insts, weights, flush, sink, stream, res, keep)
    res["decision"] = decide(res)
    for line in res["decision"]["lines"]:
        print("K12_DECIDE " + line, flush=True)
    path = os.path.join(outdir, "k12probe.json" if hopper else "k12smoke.json")
    with open(path, "w") as f:
        json.dump(res, f, indent=1)
    print(f"K12_DONE {path}", flush=True)


def run_p2(ext, insts, weights, flush, sink, stream, res, keep):
    import torch
    import reference
    for layer, (n, k) in P2_SHAPES.items():
        W = weights[layer]
        data = reference.generate_input(P2_M, layer, seed=4242 + P2_M, device="cuda")
        x = data["x"]
        pk = v18.tt_mw_pack_weight(W, 64, 1, P2_SPLIT)
        assert pk is not None, layer
        print(f"K12_P2PACK {layer} escapes {pk['escapes']} max/group {pk['max_esc']}", flush=True)
        graphs, meta = {}, {}
        for i, (kind, p) in enumerate(insts):
            if kind != "m32":
                continue
            lab = {-1: "m32w_asis_q2", 0: "m32v_w0_q4", 1: "m32v_w1_q4"}[p[7]] if p[4] in (2, 4) else f"m32_{p}"
            out = torch.zeros((P2_M, n), dtype=torch.bfloat16, device="cuda")
            keep.append(out)
            fn = (lambda i=i, out=out: ext.launch(i, x.data_ptr(), pk["w"].data_ptr(), pk["esc"].data_ptr(), out.data_ptr(), 0,
                                                  P2_M, n, k, P2_SPLIT, pk["table"], stream()))
            rc = fn()
            torch.cuda.synchronize()
            ok, msg = reference.check_implementation(data, out, weights) if rc == 0 else (False, f"rc {rc}")
            print(f"K12_P2CHECK {layer} {lab} {'OK' if ok else 'BAD'} {msg}", flush=True)
            meta[lab] = {"params": list(p), "rc": rc, "check": bool(ok), "check_msg": msg}
            if ok:
                graphs[lab] = graph_of(fn)
        oc = torch.empty((P2_M, n), dtype=torch.bfloat16, device="cuda")
        keep.append(oc)
        graphs["cublas"] = graph_of(lambda: torch.mm(x, W.t(), out=oc))
        meta["cublas"] = {}
        times = time_graphs(graphs, flush, ROUNDS)
        for lab, v in times.items():
            meta[lab].update(stats(v))
        res["p2"][layer] = meta
        for lab, row in meta.items():
            print(f"K12_P2T {layer:9s} {lab:14s} med {row.get('med', -1):8.2f} us iqr {row.get('iqr', -1):5.2f}", flush=True)
        del graphs


def decide(res):
    """The 29r decision rules, applied to the medians (best config per arm; rules quoted in the lines)."""
    lines, out = [], {"p1": {}, "p2": {}}
    for layer, rows in res["p1"].items():
        ok = {lab: r for lab, r in rows.items() if "med" in r}

        def best(pred):
            c = [(r["med"], lab) for lab, r in ok.items() if lab != "cublas" and pred(r)]
            return min(c) if c else (None, None)
        b2 = best(lambda r: r["arm"] == 2)
        b1 = best(lambda r: r["arm"] == 1)
        b3 = {cn: best(lambda r, cn=cn: r["arm"] == 3 and r["cn"] == cn) for cn in (1, 2, 4)}
        b4 = {w: best(lambda r, w=w: r["arm"] == 4 and r["wait"] == w) for w in (0, 1)}
        wb = P1_SHAPES[layer][0] * P1_SHAPES[layer][1] * 1.5
        tb = lambda t: wb / t / 1e6 if t else 0.0  # noqa: E731
        d = {"arm1": b1, "arm2": b2, "arm3": b3, "arm4": b4, "cublas": ok.get("cublas", {}).get("med")}
        out["p1"][layer] = d
        lines.append(f"{layer}: arm1 best {b1[1]} {b1[0]} us = {tb(b1[0]):.2f} TB/s; arm2 best {b2[1]} {b2[0]} us = {tb(b2[0]):.2f} TB/s "
                     f"(rule (ii): >= 4.0 hides, < 3.6 stop)")
        for cn in (1, 2, 4):
            t3 = b3[cn][0]
            if t3:
                drop = (t3 / b2[0] - 1) * 100 if b2[0] else 0
                lines.append(f"{layer}: arm3 CN{cn} best {b3[cn][1]} {t3} us = {tb(t3):.2f} TB/s, {drop:+.1f}% vs arm2 "
                             f"(rule (iii): CN2 >= 3.8 OK; > 15% drop = L2 limits)")
        for w in (0, 1):
            t4 = b4[w][0]
            if t4:
                lines.append(f"{layer}: arm4 wait{w} best {b4[w][1]} {t4} us = {tb(t4):.2f} TB/s; in-harness cublas {d['cublas']} us; "
                             f"judge {JUDGE_US[layer]} us")
        if b4[1][0] and b3[2][0]:
            lab = b4[1][1]
            r4 = ok[lab]
            same3 = ok.get(label(3, r4["cn"], r4["pf"], 0, r4["S"]), {}).get("med")
            rel = (b4[1][0] / same3 - 1) * 100 if same3 else None
            lines.append(f"{layer}: rule (iv): wait1 {b4[1][0]} us vs its own arm3 config {same3} us ({rel if rel is None else round(rel, 1)}%; "
                         f"go needs <= +10% and pooler < 16 us); wait1 vs wait0 {b4[1][0]} vs {b4[0][0]} us")
    for layer, rows in res["p2"].items():
        a, w1 = rows.get("m32w_asis_q2", {}).get("med"), rows.get("m32v_w1_q4", {}).get("med")
        if a and w1:
            gain = a - w1
            need = LEAD2_US[layer][0] - LEAD2_US[layer][1]
            lines.append(f"P2 {layer}: m32w as-is {a} us, wait1 Q4 {w1} us, wait0 Q4 {rows.get('m32v_w0_q4', {}).get('med')} us: "
                         f"gain {gain:.2f} us; needs > {need:.2f} (+0.5 to keep) to beat the board (0571)")
            out["p2"][layer] = {"asis": a, "w1": w1, "gain": gain, "need": need}
    out["lines"] = lines
    return out


# ---------------------------------------------------------------- ncu driver
NCU_P1 = [("pooler", 4), ("unpooler", 2)]
NCU_ARMS = [(2, 1, 4, 0), (3, 1, 4, 0), (3, 2, 4, 0), (4, 1, 4, 1), (4, 2, 4, 0), (4, 2, 4, 1)]


def ncu():
    import torch
    import reference
    ext = build(True)
    insts = instances(True)
    idx = {p: i for i, (kind, p) in enumerate(insts) if kind == "k12"}
    weights = reference.generate_weights(reference.WEIGHTS_SEED, device="cuda")
    sink = torch.zeros(1024, dtype=torch.int32, device="cuda")
    st = torch.cuda.current_stream().cuda_stream
    calls = []
    for layer, S in NCU_P1:
        n, k = P1_SHAPES[layer]
        W = weights[layer]
        x = reference.generate_input(P1_M, layer, seed=4242 + P1_M, device="cuda")["x"]
        pk = k12_pack(W, S)
        out = torch.zeros((P1_M, n), dtype=torch.bfloat16, device="cuda")
        for p in NCU_ARMS:
            i = idx[p]
            calls.append((f"{layer} {label(*p, S)}", lambda i=i, pk=pk, out=out, x=x, n=n, k=k, S=S: ext.launch(
                i, x.data_ptr(), pk["w"].data_ptr(), pk["esc"].data_ptr(), out.data_ptr(), sink.data_ptr(), P1_M, n, k, S, pk["table"], st)))
        oc = torch.empty((P1_M, n), dtype=torch.bfloat16, device="cuda")
        calls.append((f"{layer} cublas", lambda x=x, W=W, oc=oc: torch.mm(x, W.t(), out=oc)))
    for c in calls:  # warm (outside the profiled range)
        c[1]()
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    for j, (lab, fn) in enumerate(calls):
        print(f"K12_NCU_CALL {j} {lab}", flush=True)
        fn()
        torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()
    print("K12_NCU_DONE", flush=True)


def smoke():
    """This PC (sm_120): arms 1-3 only (no wgmma). Catches hangs (err flag), faults and pack bugs before the box."""
    os.environ.setdefault("TORCH_EXTENSIONS_DIR", "/tmp/k12_ext")
    run(os.path.join(HERE, "results"), hopper=False)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "run"
    if mode == "run":
        run(sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "h200/results/k12probe"))
    elif mode == "ncu":
        ncu()
    elif mode == "warm":
        build(True)
        print("K12_WARM_OK", flush=True)
    elif mode == "smoke":
        smoke()
    elif mode == "source":
        print(cuda_source(len(sys.argv) < 3 or sys.argv[2] != "smoke"))
    else:
        sys.exit(f"unknown mode {mode}")
