"""LAB: multi-CTA / shorter-chain glue kernels at T <= 32 (orchestrator 2026-10-28 ~18:00 UTC; ablation 0236 / 0251 /
0253: each glue kernel's work is 1.8–4.0 µs per call at T <= 32, +2.0–2.2 % score each if it vanished).

lab/v_glue.py = cand_vj_np2b.py (md5-checked; np2c is unsafe, fence stress 0393) + a CUDA extension with three kernels,
switched per kernel by env NP_GLUE (comma list of b1, rt, b2; unset or empty = np2b exactly):
  np_b1   _boundary1 at T <= 32: grid (8, T), a cluster of 8 CTAs per token, 1024 columns each (128 threads x 8).
          Its two dependent 8192-wide sums (Σa² of the o projection row, Σs1²) are a warp / CTA sum each plus a
          DSMEM all-gather of the 8 partials and one cluster barrier; every rank adds the 8 partials in rank order
          (identical totals). Gate alpha / beta, the input stream row and the norm weight load before
          griddepcontrol.wait, as in the Triton kernel; launch_dependents at entry.
  np_b2   _boundary2 the same way (the unpooler row has NU = 1024 or 8192 columns; f = P * (1 + post-FFN norm)).
  np_route _route_split at T <= 32: one CTA per token, 4 warps. Warp 0 does the top-8 of 256 (8 logits per lane,
          redux.sync max of an order-preserving key, then min index among the tied lanes = tl.argmax; the same code as
          np2g's prologue, unit-tested by lab/r2m_unit.py) while all 4 warps form the 4096-wide pre-expert norm.
Same launch position, same PDL rule (_pdl(T)); the Triton kernels remain the fallback for anything else (T > 32,
S != 1, fp32 partials, permuted x, non-contiguous inputs).
usage: python3 problems/decode_layer/rebase/lab/make_glue.py"""
import hashlib
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
NP2B_MD5 = "37a338910e963c3c0c5640f288f0051c"
s = (HERE.parent / "cand_vj_np2b.py").read_text()
if hashlib.md5(s.encode()).hexdigest() != NP2B_MD5:
    sys.exit("cand_vj_np2b.py is not the np2b this generator was written for")


def sub(old, new, count=1):
    global s
    c = s.count(old)
    if c != count:
        sys.exit(f"{c}x (want {count}): {old[:110]!r}")
    s = s.replace(old, new)


GLUE_CUDA = r'''
#include <cuda_bf16.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

namespace npg {
constexpr int C = 8;       // cluster CTAs per token row (1024 columns each)
constexpr int TPB = 128;   // threads per CTA, 8 columns each

__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ unsigned cl_rank() { unsigned r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r; }
__device__ __forceinline__ void cl_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
__device__ __forceinline__ void cl_arrive() { asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory"); }
__device__ __forceinline__ void cl_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }
// v into peer CTA `rank`'s copy of this CTA's shared slot
__device__ __forceinline__ void st_peer(float* slot, unsigned rank, float v) {
  const unsigned la = (unsigned)__cvta_generic_to_shared(slot);
  unsigned ra;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(la), "r"(rank));
  asm volatile("st.shared::cluster.f32 [%0], %1;" :: "r"(ra), "f"(v) : "memory");
}
// sum over the CTA's TPB threads (every thread gets it); sw is reusable after the caller's next __syncthreads
__device__ __forceinline__ float cta_sum(float v, float* sw) {
#pragma unroll
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  if ((threadIdx.x & 31) == 0) sw[threadIdx.x >> 5] = v;
  __syncthreads();
  float s = 0.f;
#pragma unroll
  for (int i = 0; i < TPB / 32; ++i) s += sw[i];
  return s;
}
// the cluster's total of one partial per CTA: all-gather into every rank's slots[], one cluster barrier, rank order
__device__ __forceinline__ float cl_total(float part, float* slots, unsigned r) {
  if (threadIdx.x < C) st_peer(slots + r, threadIdx.x, part);
  cl_arrive();
  cl_wait();
  float s = 0.f;
#pragma unroll
  for (int i = 0; i < C; ++i) s += slots[i];
  return s;
}
__device__ __forceinline__ void unpack8(uint4 q, float* f) {
  const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&q);
#pragma unroll
  for (int i = 0; i < 4; ++i) { const float2 v = __bfloat1622float2(h[i]); f[2 * i] = v.x; f[2 * i + 1] = v.y; }
}
__device__ __forceinline__ uint4 pack8(const float* f) {
  uint4 q;
  __nv_bfloat162* h = reinterpret_cast<__nv_bfloat162*>(&q);
#pragma unroll
  for (int i = 0; i < 4; ++i) h[i] = __floats2bfloat162_rn(f[2 * i], f[2 * i + 1]);
  return q;
}
// alpha, beta of a residual gate from its BF16 weight (Triton _gate_ab)
__device__ __forceinline__ void gate_ab(uint4 q, float* al, float* be) {
  float w[8];
  unpack8(q, w);
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const float x = w[j] / 0.3f;
    be[j] = 1.f / (1.f + __expf(-x));
    al[j] = sqrtf(fmaxf((1.f / (1.f + __expf(x))) * (1.f + be[j]), 1e-3f));
  }
}

// _boundary1: s1 = alpha * stream + beta * rms(P) (eps 1e-8); h = bf16(rms(s1) (eps 1e-5) * (1 + g))
__global__ void __launch_bounds__(TPB) b1_kernel(const __nv_bfloat16* __restrict__ P, const float* __restrict__ stream,
                                                 const __nv_bfloat16* __restrict__ gate, const __nv_bfloat16* __restrict__ g,
                                                 float* __restrict__ s1o, __nv_bfloat16* __restrict__ ho, int pdl) {
  __shared__ float sw[TPB / 32];
  __shared__ float slots[2][C];
  const unsigned r = cl_rank();
  const int t = blockIdx.y, col = (int)r * (8192 / C) + threadIdx.x * 8;
  cl_arrive_relaxed();   // the peers' shared memory is ours once every CTA arrived (waited before the first store)
  if (pdl) pdl_trigger();
  float al[8], be[8], st[8], gw[8];
  gate_ab(__ldg(reinterpret_cast<const uint4*>(gate + col)), al, be);
  {
    const float4 a = __ldg(reinterpret_cast<const float4*>(stream + (size_t)t * 8192 + col));
    const float4 b = __ldg(reinterpret_cast<const float4*>(stream + (size_t)t * 8192 + col + 4));
    st[0] = a.x; st[1] = a.y; st[2] = a.z; st[3] = a.w; st[4] = b.x; st[5] = b.y; st[6] = b.z; st[7] = b.w;
  }
  unpack8(__ldg(reinterpret_cast<const uint4*>(g + col)), gw);
#pragma unroll
  for (int j = 0; j < 8; ++j) gw[j] = 1.f + gw[j];
  if (pdl) pdl_wait();   // P (the o projection) is the producer's output
  float a[8];
  unpack8(__ldcg(reinterpret_cast<const uint4*>(P + (size_t)t * 8192 + col)), a);
  float p = 0.f;
#pragma unroll
  for (int j = 0; j < 8; ++j) p += a[j] * a[j];
  p = cta_sum(p, sw);
  cl_wait();   // (every CTA of the cluster is running)
  const float rn = rsqrtf(cl_total(p, slots[0], r) / 8192.f + 1e-8f);
  float s1[8];
  float q = 0.f;
#pragma unroll
  for (int j = 0; j < 8; ++j) { s1[j] = al[j] * st[j] + be[j] * (a[j] * rn); q += s1[j] * s1[j]; }
  float* so = s1o + (size_t)t * 8192 + col;
  *reinterpret_cast<float4*>(so) = make_float4(s1[0], s1[1], s1[2], s1[3]);
  *reinterpret_cast<float4*>(so + 4) = make_float4(s1[4], s1[5], s1[6], s1[7]);
  __syncthreads();
  q = cta_sum(q, sw);
  const float rh = rsqrtf(cl_total(q, slots[1], r) / 8192.f + 1e-5f);
  float hh[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) hh[j] = s1[j] * rh * gw[j];
  *reinterpret_cast<uint4*>(ho + (size_t)t * 8192 + col) = pack8(hh);
}

// _boundary2: f = P * (1 + gpost) (P has NU columns, zero beyond); s2 = alpha * s1 + beta * rms(f) (eps 1e-8);
// out = bf16(rms(s2) (eps 1e-5) * (1 + gnext))
__global__ void __launch_bounds__(TPB) b2_kernel(const __nv_bfloat16* __restrict__ P, int NU, const float* __restrict__ s1,
                                                 const __nv_bfloat16* __restrict__ gate, const __nv_bfloat16* __restrict__ gpost,
                                                 const __nv_bfloat16* __restrict__ gnext, float* __restrict__ s2o,
                                                 __nv_bfloat16* __restrict__ ho, int pdl) {
  __shared__ float sw[TPB / 32];
  __shared__ float slots[2][C];
  const unsigned r = cl_rank();
  const int t = blockIdx.y, col = (int)r * (8192 / C) + threadIdx.x * 8;
  cl_arrive_relaxed();
  if (pdl) pdl_trigger();
  float al[8], be[8], sv[8], gp[8], gn[8];
  gate_ab(__ldg(reinterpret_cast<const uint4*>(gate + col)), al, be);
  unpack8(__ldg(reinterpret_cast<const uint4*>(gpost + col)), gp);
  unpack8(__ldg(reinterpret_cast<const uint4*>(gnext + col)), gn);
  {   // s1 from _boundary1: every kernel since triggered only after its own wait, so it completed long ago
    const float4 a = __ldcg(reinterpret_cast<const float4*>(s1 + (size_t)t * 8192 + col));
    const float4 b = __ldcg(reinterpret_cast<const float4*>(s1 + (size_t)t * 8192 + col + 4));
    sv[0] = a.x; sv[1] = a.y; sv[2] = a.z; sv[3] = a.w; sv[4] = b.x; sv[5] = b.y; sv[6] = b.z; sv[7] = b.w;
  }
  if (pdl) pdl_wait();   // P (the unpooler) is the producer's output
  float f[8];
  if (col < NU) unpack8(__ldcg(reinterpret_cast<const uint4*>(P + (size_t)t * NU + col)), f);
  else {
#pragma unroll
    for (int j = 0; j < 8; ++j) f[j] = 0.f;
  }
  float p = 0.f;
#pragma unroll
  for (int j = 0; j < 8; ++j) { f[j] = f[j] * (1.f + gp[j]); p += f[j] * f[j]; }
  p = cta_sum(p, sw);
  cl_wait();
  const float rn = rsqrtf(cl_total(p, slots[0], r) / 8192.f + 1e-8f);
  float s2[8];
  float q = 0.f;
#pragma unroll
  for (int j = 0; j < 8; ++j) { s2[j] = al[j] * sv[j] + be[j] * (f[j] * rn); q += s2[j] * s2[j]; }
  float* so = s2o + (size_t)t * 8192 + col;
  *reinterpret_cast<float4*>(so) = make_float4(s2[0], s2[1], s2[2], s2[3]);
  *reinterpret_cast<float4*>(so + 4) = make_float4(s2[4], s2[5], s2[6], s2[7]);
  __syncthreads();
  q = cta_sum(q, sw);
  const float rh = rsqrtf(cl_total(q, slots[1], r) / 8192.f + 1e-5f);
  float hh[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) hh[j] = s2[j] * rh * (1.f + gn[j]);
  *reinterpret_cast<uint4*>(ho + (size_t)t * 8192 + col) = pack8(hh);
}

__device__ __forceinline__ unsigned rkey(float v) {
  const unsigned u = __float_as_uint(v);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
// _route_split: top-8 of sigmoid(logit / sqrt(32)) + bias (lowest id on ties), weights over the 8, local ids,
// x = bf16(pooled * rms(pooled) (eps 1e-5) * (1 + gpre)); one CTA per token
__global__ void __launch_bounds__(TPB) route_kernel(const __nv_bfloat16* __restrict__ pooled, const float* __restrict__ logits,
                                                    const float* __restrict__ bias, const __nv_bfloat16* __restrict__ gpre,
                                                    int* __restrict__ ids, float* __restrict__ wts, __nv_bfloat16* __restrict__ xo,
                                                    const int* __restrict__ lsp, int* __restrict__ lids, int pdl) {
  __shared__ float sw[TPB / 32];
  const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  if (pdl) pdl_trigger();
  float bs[8];
  if (warp == 0) {
#pragma unroll
    for (int j = 0; j < 8; ++j) bs[j] = __ldg(bias + j * 32 + lane);
  }
  float gq[32];
#pragma unroll
  for (int u = 0; u < 4; ++u) unpack8(__ldg(reinterpret_cast<const uint4*>(gpre + tid * 32 + u * 8)), gq + 8 * u);
  const int ls = __ldg(lsp);
  if (pdl) pdl_wait();   // pooled / logits are the producer's output
  float pv[32];
#pragma unroll
  for (int u = 0; u < 4; ++u) unpack8(__ldcg(reinterpret_cast<const uint4*>(pooled + (size_t)t * 4096 + tid * 32 + u * 8)), pv + 8 * u);
  if (warp == 0) {   // top-8, warp 0 (the other warps go straight to the norm's partial sums)
    float sc[8];
    unsigned k[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float l = __ldcg(logits + (size_t)t * 256 + j * 32 + lane);
      sc[j] = 1.f / (1.f + __expf(-l * 0.1767766952966369f));
      k[j] = rkey(sc[j] + bs[j]);
    }
    int myid = 0;
    float myw = 0.f;
#pragma unroll 1
    for (int kk = 0; kk < 8; ++kk) {
      unsigned b = k[0];
      int jb = 0;
#pragma unroll
      for (int j = 1; j < 8; ++j) if (k[j] > b) { b = k[j]; jb = j; }
      const unsigned m = __reduce_max_sync(0xffffffffu, b);
      const unsigned e = __reduce_min_sync(0xffffffffu, b == m ? (unsigned)(jb * 32 + lane) : 0xffffu);
      float sv = 0.f;
#pragma unroll
      for (int j = 0; j < 8; ++j) if (j == jb) sv = sc[j];
      const float val = __shfl_sync(0xffffffffu, sv, (int)(e & 31u));
#pragma unroll
      for (int j = 0; j < 8; ++j) if ((unsigned)(j * 32 + lane) == e) k[j] = 0u;
      if (lane == kk) { myid = (int)e; myw = val; }
    }
    float ws = lane < 8 ? myw : 0.f;
#pragma unroll
    for (int o = 4; o; o >>= 1) ws += __shfl_xor_sync(0xffffffffu, ws, o);
    if (lane < 8) {
      const int lid = (myid - ls + 256) & 255;
      ids[t * 8 + lane] = myid;
      lids[t * 8 + lane] = lid < 32 ? lid : -1;
      wts[t * 8 + lane] = myw / (ws + 1e-15f);
    }
  }
  float p = 0.f;
#pragma unroll
  for (int j = 0; j < 32; ++j) p += pv[j] * pv[j];
  const float rs = rsqrtf(cta_sum(p, sw) / 4096.f + 1e-5f);
  float xv[32];
#pragma unroll
  for (int j = 0; j < 32; ++j) xv[j] = pv[j] * rs * (1.f + gq[j]);
#pragma unroll
  for (int u = 0; u < 4; ++u) *reinterpret_cast<uint4*>(xo + (size_t)t * 4096 + tid * 32 + u * 8) = pack8(xv + 8 * u);
}
}  // namespace npg

static void glue_launch(void* fn, dim3 grid, bool cluster, bool pdl, void** args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = dim3(npg::TPB);
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[2];
  int na = 0;
  if (cluster) {
    at[na].id = cudaLaunchAttributeClusterDimension;
    at[na].val.clusterDim.x = npg::C; at[na].val.clusterDim.y = 1; at[na].val.clusterDim.z = 1;
    ++na;
  }
  if (pdl) {
    at[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[na].val.programmaticStreamSerializationAllowed = 1;
    ++na;
  }
  cfg.attrs = at;
  cfg.numAttrs = na;
  C10_CUDA_CHECK(cudaLaunchKernelExC(&cfg, fn, args));
}

void np_b1(torch::Tensor P, torch::Tensor stream, torch::Tensor gate, torch::Tensor g, torch::Tensor s1, torch::Tensor h,
           int64_t T, int64_t pdl) {
  const __nv_bfloat16* a0 = (const __nv_bfloat16*)P.data_ptr(); const float* a1 = stream.data_ptr<float>();
  const __nv_bfloat16* a2 = (const __nv_bfloat16*)gate.data_ptr(); const __nv_bfloat16* a3 = (const __nv_bfloat16*)g.data_ptr();
  float* a4 = s1.data_ptr<float>(); __nv_bfloat16* a5 = (__nv_bfloat16*)h.data_ptr(); int a6 = (int)pdl;
  void* args[] = {&a0, &a1, &a2, &a3, &a4, &a5, &a6};
  glue_launch((void*)npg::b1_kernel, dim3(npg::C, (unsigned)T), true, pdl != 0, args);
}
void np_b2(torch::Tensor P, int64_t NU, torch::Tensor s1, torch::Tensor gate, torch::Tensor gpost, torch::Tensor gnext,
           torch::Tensor s2, torch::Tensor h, int64_t T, int64_t pdl) {
  const __nv_bfloat16* a0 = (const __nv_bfloat16*)P.data_ptr(); int a1 = (int)NU; const float* a2 = s1.data_ptr<float>();
  const __nv_bfloat16* a3 = (const __nv_bfloat16*)gate.data_ptr(); const __nv_bfloat16* a4 = (const __nv_bfloat16*)gpost.data_ptr();
  const __nv_bfloat16* a5 = (const __nv_bfloat16*)gnext.data_ptr(); float* a6 = s2.data_ptr<float>();
  __nv_bfloat16* a7 = (__nv_bfloat16*)h.data_ptr(); int a8 = (int)pdl;
  void* args[] = {&a0, &a1, &a2, &a3, &a4, &a5, &a6, &a7, &a8};
  glue_launch((void*)npg::b2_kernel, dim3(npg::C, (unsigned)T), true, pdl != 0, args);
}
void np_route(torch::Tensor pooled, torch::Tensor logits, torch::Tensor bias, torch::Tensor gpre, torch::Tensor ids,
              torch::Tensor wts, torch::Tensor xm, torch::Tensor ls, torch::Tensor lids, int64_t T, int64_t pdl) {
  const __nv_bfloat16* a0 = (const __nv_bfloat16*)pooled.data_ptr(); const float* a1 = logits.data_ptr<float>();
  const float* a2 = bias.data_ptr<float>(); const __nv_bfloat16* a3 = (const __nv_bfloat16*)gpre.data_ptr();
  int* a4 = ids.data_ptr<int>(); float* a5 = wts.data_ptr<float>(); __nv_bfloat16* a6 = (__nv_bfloat16*)xm.data_ptr();
  const int* a7 = ls.data_ptr<int>(); int* a8 = lids.data_ptr<int>(); int a9 = (int)pdl;
  void* args[] = {&a0, &a1, &a2, &a3, &a4, &a5, &a6, &a7, &a8, &a9};
  glue_launch((void*)npg::route_kernel, dim3((unsigned)T), false, pdl != 0, args);
}
'''
GLUE_CPP = '''
void np_b1(torch::Tensor P, torch::Tensor stream, torch::Tensor gate, torch::Tensor g, torch::Tensor s1, torch::Tensor h,
           int64_t T, int64_t pdl);
void np_b2(torch::Tensor P, int64_t NU, torch::Tensor s1, torch::Tensor gate, torch::Tensor gpost, torch::Tensor gnext,
           torch::Tensor s2, torch::Tensor h, int64_t T, int64_t pdl);
void np_route(torch::Tensor pooled, torch::Tensor logits, torch::Tensor bias, torch::Tensor gpre, torch::Tensor ids,
              torch::Tensor wts, torch::Tensor xm, torch::Tensor ls, torch::Tensor lids, int64_t T, int64_t pdl);
'''
PY = '''
# ---- NotPellew lab (glue): multi-CTA boundaries and a warp top-k router at T <= 32 (lab/make_glue.py) -------------
NP_GLUE_CUDA_SRC = r"""''' + GLUE_CUDA + '''"""
NP_GLUE_CPP_SRC = r"""''' + GLUE_CPP + '''"""
_NP_GLUE_EXT = None
NP_GLUE_DEFAULT = ""   # NotPellew lab: the kernels on when NP_GLUE is unset (lab arms v_glue_<arm>.py set it)


def _np_glue_ext():
    global _NP_GLUE_EXT
    if _NP_GLUE_EXT is None:
        from torch.utils.cpp_extension import load_inline
        major, minor = torch.cuda.get_device_capability()
        arch = f"{major}{minor}" + ("a" if major == 9 else "")
        _NP_GLUE_EXT = load_inline(name=f"np2gl_glue_{arch}", cpp_sources=NP_GLUE_CPP_SRC, cuda_sources=NP_GLUE_CUDA_SRC,
                                   functions=["np_b1", "np_b2", "np_route"],
                                   extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}", "-lineinfo"],
                                   verbose=False)
    return _NP_GLUE_EXT


def _np_glue_on(k, T):
    import os as _g_os
    return T <= 32 and torch.cuda.get_device_capability()[0] >= 9 and k in _g_os.environ.get("NP_GLUE", NP_GLUE_DEFAULT).split(",")


def _np_glue_ok(*ts):
    return all(x.is_contiguous() for x in ts)

'''
sub('''def _after_attention(data, state, o_in, gate, T):''', PY + '''
def _after_attention(data, state, o_in, gate, T):''')
sub('''        _boundary1[(T,)](P, S, T, data["stream"], state["gate1"], state["gate1"], state["g_preffn"], s1, h,
                         num_warps=16, USE_PDL=_pdl(T), launch_pdl=_pdl(T))''', '''        if (_np_glue_on("b1", T) and S == 1 and P.dtype == torch.bfloat16 and P.shape[-1] == HIDDEN
                and _np_glue_ok(P, data["stream"], state["gate1"], state["g_preffn"])):   # NotPellew lab (glue)
            _np_glue_ext().np_b1(P, data["stream"], state["gate1"], state["g_preffn"], s1, h, T, 1 if _pdl(T) else 0)
        else:
            _boundary1[(T,)](P, S, T, data["stream"], state["gate1"], state["gate1"], state["g_preffn"], s1, h,
                             num_warps=16, USE_PDL=_pdl(T), launch_pdl=_pdl(T))''')
sub('''        _route_split[(T,)](pooled, logits, state["bias"], state["g_preexp"], ids, wts, xm,
                           data["local_start"], lids, PERMUTED=not (use_marlin or use_ma), num_warps=8, USE_PDL=_pdl(T), launch_pdl=_pdl(T))''',
    '''        if (_np_glue_on("rt", T) and (use_marlin or use_ma) and pooled.dtype == torch.bfloat16
                and logits.dtype == torch.float32 and _np_glue_ok(pooled, logits)):   # NotPellew lab (glue)
            _np_glue_ext().np_route(pooled, logits, state["bias"], state["g_preexp"], ids, wts, xm, data["local_start"],
                                    lids, T, 1 if _pdl(T) else 0)
        else:
            _route_split[(T,)](pooled, logits, state["bias"], state["g_preexp"], ids, wts, xm,
                               data["local_start"], lids, PERMUTED=not (use_marlin or use_ma), num_warps=8, USE_PDL=_pdl(T), launch_pdl=_pdl(T))''')
sub('''        _boundary2[(T,)](P, S, T, nu, s1, state["gate2"], state["gate2"], state["g_postffn"], state["g_next"],
                         s2, out, num_warps=16, USE_PDL=_pdl(T), launch_pdl=_pdl(T))''', '''        if (_np_glue_on("b2", T) and S == 1 and P.dtype == torch.bfloat16 and nu in (1024, HIDDEN)
                and _np_glue_ok(P, s1, state["gate2"], state["g_postffn"], state["g_next"])):   # NotPellew lab (glue)
            _np_glue_ext().np_b2(P, nu, s1, state["gate2"], state["g_postffn"], state["g_next"], s2, out, T,
                                 1 if _pdl(T) else 0)
        else:
            _boundary2[(T,)](P, S, T, nu, s1, state["gate2"], state["gate2"], state["g_postffn"], state["g_next"],
                             s2, out, num_warps=16, USE_PDL=_pdl(T), launch_pdl=_pdl(T))''')
(HERE / "v_glue.py").write_text(s)
print(f"wrote v_glue.py md5 {hashlib.md5(s.encode()).hexdigest()}")
for arm, val in (("all", "b1,rt,b2"), ("b1", "b1"), ("rt", "rt"), ("b2", "b2")):
    v = s.replace('NP_GLUE_DEFAULT = ""', f'NP_GLUE_DEFAULT = "{val}"', 1)
    (HERE / f"v_glue_{arm}.py").write_text(v)
    print(f"wrote v_glue_{arm}.py md5 {hashlib.md5(v.encode()).hexdigest()}")
