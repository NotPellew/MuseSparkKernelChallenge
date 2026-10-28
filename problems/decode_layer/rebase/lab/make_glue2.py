"""LAB: where the multi-CTA glue time goes (follow-up to 0431, which found every lab/v_glue.py kernel slower).
lab/v_glue2.py = cand_vj_np2b.py + a phase-timed glue extension, selected by env NP_GLUE2 (comma list):
  c1 / c2 / c8  _boundary1 at T <= 32 as CC CTAs per token with the SAME 1024 threads per token, 8 columns per thread
                (c1: one CTA of 1024 threads, no cluster; c2 / c8: clusters with a DSMEM all-gather of the row sums), so
                only the CTA count and the cross-CTA exchange change
  rt            _route_split at T <= 32 as lab/v_glue.py's np_route (warp-0 top-8, 4-warp norm)
NP_GLUE_TS=1 adds %globaltimer stamps for token 0 into a persistent int64 buffer (_NP_TS):
  b1: [rank * 8 + k], k = 0 entry, 1 after griddepcontrol.wait, 2 row loaded, 3 first total, 4 s1 stored (issued),
      5 second total, 6 h stored (issued)
  route: [64 + k], k = 0 entry, 1 after the wait, 2 top-8 written (warp 0), 3 norm total, 4 x stored (issued)
Lab only (timing), not a candidate. usage: python3 problems/decode_layer/rebase/lab/make_glue2.py"""
import hashlib
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
NP2B_MD5 = "37a338910e963c3c0c5640f288f0051c"
s = (HERE.parent / "cand_vj_np2b.py").read_text()
if hashlib.md5(s.encode()).hexdigest() != NP2B_MD5:
    sys.exit("cand_vj_np2b.py is not the np2b this generator was written for")
g1 = (HERE / "make_glue.py").read_text()
GLUE_CUDA = re.search(r"GLUE_CUDA = r'''(.*?)'''", g1, re.S).group(1)


def sub(old, new, count=1):
    global s
    c = s.count(old)
    if c != count:
        sys.exit(f"{c}x (want {count}): {old[:110]!r}")
    s = s.replace(old, new)


def gsub(src, old, new, count=1):
    c = src.count(old)
    if c != count:
        sys.exit(f"glue src {c}x (want {count}): {old[:110]!r}")
    return src.replace(old, new)


# the route kernel with stamps (from make_glue.py's source)
cu = GLUE_CUDA
cu = gsub(cu, "                                                    const int* __restrict__ lsp, int* __restrict__ lids, int pdl) {",
          "                                                    const int* __restrict__ lsp, int* __restrict__ lids, int pdl,\n"
          "                                                    unsigned long long* __restrict__ ts) {")
cu = gsub(cu, """  const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  if (pdl) pdl_trigger();""", """  const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const bool stp = ts != nullptr && t == 0;
  if (stp && tid == 0) ts[64] = gtime();
  if (pdl) pdl_trigger();""")
cu = gsub(cu, """  if (pdl) pdl_wait();   // pooled / logits are the producer's output
  float pv[32];""", """  if (pdl) pdl_wait();   // pooled / logits are the producer's output
  if (stp && tid == 0) ts[65] = gtime();
  float pv[32];""")
cu = gsub(cu, """      wts[t * 8 + lane] = myw / (ws + 1e-15f);
    }
  }""", """      wts[t * 8 + lane] = myw / (ws + 1e-15f);
    }
    if (stp && lane == 0) ts[66] = gtime();
  }""")
cu = gsub(cu, """  const float rs = rsqrtf(cta_sum(p, sw) / 4096.f + 1e-5f);""", """  const float rs = rsqrtf(cta_sum(p, sw) / 4096.f + 1e-5f);
  if (stp && tid == 0) ts[67] = gtime();""")
cu = gsub(cu, """  for (int u = 0; u < 4; ++u) *reinterpret_cast<uint4*>(xo + (size_t)t * 4096 + tid * 32 + u * 8) = pack8(xv + 8 * u);
}""", """  for (int u = 0; u < 4; ++u) *reinterpret_cast<uint4*>(xo + (size_t)t * 4096 + tid * 32 + u * 8) = pack8(xv + 8 * u);
  if (stp && tid == 0) ts[68] = gtime();
}""")
cu = gsub(cu, "namespace npg {\n", "namespace npg {\n__device__ __forceinline__ unsigned long long gtime() { unsigned long long t; "
          "asm volatile(\"mov.u64 %0, %%globaltimer;\" : \"=l\"(t)); return t; }\n")
# the CC-template boundary1 (same 1024 threads per token), with stamps
cu = gsub(cu, "}  // namespace npg\n", r'''
template <int CC>
__global__ void __launch_bounds__(1024 / CC) b1t_kernel(const __nv_bfloat16* __restrict__ P, const float* __restrict__ stream,
                                                        const __nv_bfloat16* __restrict__ gate, const __nv_bfloat16* __restrict__ g,
                                                        float* __restrict__ s1o, __nv_bfloat16* __restrict__ ho, int pdl,
                                                        unsigned long long* __restrict__ ts) {
  constexpr int TB = 1024 / CC;
  __shared__ float sw[TB / 32];
  __shared__ float slots[2][CC];
  const unsigned r = CC > 1 ? cl_rank() : 0u;
  const int t = blockIdx.y, col = (int)r * (8192 / CC) + threadIdx.x * 8;
  const bool stp = ts != nullptr && t == 0 && threadIdx.x == 0;
  if (stp) ts[r * 8 + 0] = gtime();
  if constexpr (CC > 1) cl_arrive_relaxed();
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
  if (pdl) pdl_wait();
  if (stp) ts[r * 8 + 1] = gtime();
  float a[8];
  unpack8(__ldcg(reinterpret_cast<const uint4*>(P + (size_t)t * 8192 + col)), a);
  float p = 0.f;
#pragma unroll
  for (int j = 0; j < 8; ++j) p += a[j] * a[j];
  if (stp) ts[r * 8 + 2] = gtime() + (p == 1.2345e-37f ? 1ull : 0ull);   // (after the row is in registers)
  // CTA sum over TB threads
  float v = p;
#pragma unroll
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  if ((threadIdx.x & 31) == 0) sw[threadIdx.x >> 5] = v;
  __syncthreads();
  float cs = 0.f;
#pragma unroll
  for (int i = 0; i < TB / 32; ++i) cs += sw[i];
  float tot = cs;
  if constexpr (CC > 1) {
    cl_wait();
    if (threadIdx.x < CC) st_peer(slots[0] + r, threadIdx.x, cs);
    cl_arrive(); cl_wait();
    tot = 0.f;
#pragma unroll
    for (int i = 0; i < CC; ++i) tot += slots[0][i];
  }
  if (stp) ts[r * 8 + 3] = gtime();
  const float rn = rsqrtf(tot / 8192.f + 1e-8f);
  float s1[8];
  float q = 0.f;
#pragma unroll
  for (int j = 0; j < 8; ++j) { s1[j] = al[j] * st[j] + be[j] * (a[j] * rn); q += s1[j] * s1[j]; }
  float* so = s1o + (size_t)t * 8192 + col;
  *reinterpret_cast<float4*>(so) = make_float4(s1[0], s1[1], s1[2], s1[3]);
  *reinterpret_cast<float4*>(so + 4) = make_float4(s1[4], s1[5], s1[6], s1[7]);
  if (stp) ts[r * 8 + 4] = gtime();
  __syncthreads();
  v = q;
#pragma unroll
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  if ((threadIdx.x & 31) == 0) sw[threadIdx.x >> 5] = v;
  __syncthreads();
  cs = 0.f;
#pragma unroll
  for (int i = 0; i < TB / 32; ++i) cs += sw[i];
  tot = cs;
  if constexpr (CC > 1) {
    if (threadIdx.x < CC) st_peer(slots[1] + r, threadIdx.x, cs);
    cl_arrive(); cl_wait();
    tot = 0.f;
#pragma unroll
    for (int i = 0; i < CC; ++i) tot += slots[1][i];
  }
  if (stp) ts[r * 8 + 5] = gtime();
  const float rh = rsqrtf(tot / 8192.f + 1e-5f);
  float hh[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) hh[j] = s1[j] * rh * gw[j];
  *reinterpret_cast<uint4*>(ho + (size_t)t * 8192 + col) = pack8(hh);
  if (stp) ts[r * 8 + 6] = gtime();
}
}  // namespace npg
''')
cu = gsub(cu, "static void glue_launch(void* fn, dim3 grid, bool cluster, bool pdl, void** args) {",
          "static void glue_launch(void* fn, dim3 grid, bool cluster, bool pdl, void** args, int cc = npg::C, int tpb = npg::TPB) {")
cu = gsub(cu, "  cfg.blockDim = dim3(npg::TPB);", "  cfg.blockDim = dim3(tpb);")
cu = gsub(cu, "    at[na].val.clusterDim.x = npg::C; at[na].val.clusterDim.y = 1; at[na].val.clusterDim.z = 1;",
          "    at[na].val.clusterDim.x = cc; at[na].val.clusterDim.y = 1; at[na].val.clusterDim.z = 1;")
cu = gsub(cu, """              torch::Tensor wts, torch::Tensor xm, torch::Tensor ls, torch::Tensor lids, int64_t T, int64_t pdl) {""",
          """              torch::Tensor wts, torch::Tensor xm, torch::Tensor ls, torch::Tensor lids, int64_t T, int64_t pdl,
              int64_t tsp) {""")
cu = gsub(cu, """  const int* a7 = ls.data_ptr<int>(); int* a8 = lids.data_ptr<int>(); int a9 = (int)pdl;
  void* args[] = {&a0, &a1, &a2, &a3, &a4, &a5, &a6, &a7, &a8, &a9};""", """  const int* a7 = ls.data_ptr<int>(); int* a8 = lids.data_ptr<int>(); int a9 = (int)pdl;
  unsigned long long* a10 = reinterpret_cast<unsigned long long*>(tsp);
  void* args[] = {&a0, &a1, &a2, &a3, &a4, &a5, &a6, &a7, &a8, &a9, &a10};""")
cu += r'''
void np_b1t(torch::Tensor P, torch::Tensor stream, torch::Tensor gate, torch::Tensor g, torch::Tensor s1, torch::Tensor h,
            int64_t T, int64_t pdl, int64_t cc, int64_t tsp) {
  const __nv_bfloat16* a0 = (const __nv_bfloat16*)P.data_ptr(); const float* a1 = stream.data_ptr<float>();
  const __nv_bfloat16* a2 = (const __nv_bfloat16*)gate.data_ptr(); const __nv_bfloat16* a3 = (const __nv_bfloat16*)g.data_ptr();
  float* a4 = s1.data_ptr<float>(); __nv_bfloat16* a5 = (__nv_bfloat16*)h.data_ptr(); int a6 = (int)pdl;
  unsigned long long* a7 = reinterpret_cast<unsigned long long*>(tsp);
  void* args[] = {&a0, &a1, &a2, &a3, &a4, &a5, &a6, &a7};
  if (cc == 1) glue_launch((void*)npg::b1t_kernel<1>, dim3(1, (unsigned)T), false, pdl != 0, args, 1, 1024);
  else if (cc == 2) glue_launch((void*)npg::b1t_kernel<2>, dim3(2, (unsigned)T), true, pdl != 0, args, 2, 512);
  else glue_launch((void*)npg::b1t_kernel<8>, dim3(8, (unsigned)T), true, pdl != 0, args, 8, 128);
}
'''
CPP = '''
void np_b1t(torch::Tensor P, torch::Tensor stream, torch::Tensor gate, torch::Tensor g, torch::Tensor s1, torch::Tensor h,
            int64_t T, int64_t pdl, int64_t cc, int64_t tsp);
void np_route(torch::Tensor pooled, torch::Tensor logits, torch::Tensor bias, torch::Tensor gpre, torch::Tensor ids,
              torch::Tensor wts, torch::Tensor xm, torch::Tensor ls, torch::Tensor lids, int64_t T, int64_t pdl, int64_t tsp);
'''
PY = '''
# ---- NotPellew lab (glue2): phase-timed glue kernels (lab/make_glue2.py) -----------------------------------------
NP_GLUE2_CUDA_SRC = r"""''' + cu + '''"""
NP_GLUE2_CPP_SRC = r"""''' + CPP + '''"""
_NP_GLUE2_EXT = None
_NP_TS = []


def _np_glue2_ext():
    global _NP_GLUE2_EXT
    if _NP_GLUE2_EXT is None:
        from torch.utils.cpp_extension import load_inline
        major, minor = torch.cuda.get_device_capability()
        arch = f"{major}{minor}" + ("a" if major == 9 else "")
        _NP_GLUE2_EXT = load_inline(name=f"np2gl2_glue_{arch}", cpp_sources=NP_GLUE2_CPP_SRC, cuda_sources=NP_GLUE2_CUDA_SRC,
                                    functions=["np_b1t", "np_route"],
                                    extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}", "-lineinfo"],
                                    verbose=False)
    return _NP_GLUE2_EXT


def _np_g2(k, T):
    import os as _g_os
    return T <= 32 and torch.cuda.get_device_capability()[0] >= 9 and k in _g_os.environ.get("NP_GLUE2", "").split(",")


def _np_ts_ptr(dev):
    import os as _g_os
    if _g_os.environ.get("NP_GLUE_TS", "0") != "1":
        return 0
    if not _NP_TS:
        _NP_TS.append(torch.zeros(128, dtype=torch.int64, device=dev))
    return _NP_TS[0].data_ptr()

'''
sub('''def _after_attention(data, state, o_in, gate, T):''', PY + '''
def _after_attention(data, state, o_in, gate, T):''')
sub('''        _boundary1[(T,)](P, S, T, data["stream"], state["gate1"], state["gate1"], state["g_preffn"], s1, h,
                         num_warps=16, USE_PDL=_pdl(T), launch_pdl=_pdl(T))''', '''        _cc = [c for c in (1, 2, 8) if _np_g2(f"c{c}", T)]
        if _cc and S == 1 and P.dtype == torch.bfloat16 and P.is_contiguous() and data["stream"].is_contiguous():
            _np_glue2_ext().np_b1t(P, data["stream"], state["gate1"], state["g_preffn"], s1, h, T, 1 if _pdl(T) else 0,
                                   _cc[0], _np_ts_ptr(dev))
        else:
            _boundary1[(T,)](P, S, T, data["stream"], state["gate1"], state["gate1"], state["g_preffn"], s1, h,
                             num_warps=16, USE_PDL=_pdl(T), launch_pdl=_pdl(T))''')
sub('''        _route_split[(T,)](pooled, logits, state["bias"], state["g_preexp"], ids, wts, xm,
                           data["local_start"], lids, PERMUTED=not (use_marlin or use_ma), num_warps=8, USE_PDL=_pdl(T), launch_pdl=_pdl(T))''',
    '''        if _np_g2("rt", T) and (use_marlin or use_ma) and pooled.is_contiguous() and logits.is_contiguous():
            _np_glue2_ext().np_route(pooled, logits, state["bias"], state["g_preexp"], ids, wts, xm, data["local_start"],
                                     lids, T, 1 if _pdl(T) else 0, _np_ts_ptr(dev))
        else:
            _route_split[(T,)](pooled, logits, state["bias"], state["g_preexp"], ids, wts, xm,
                               data["local_start"], lids, PERMUTED=not (use_marlin or use_ma), num_warps=8, USE_PDL=_pdl(T), launch_pdl=_pdl(T))''')
(HERE / "v_glue2.py").write_text(s)
print(f"wrote v_glue2.py md5 {hashlib.md5(s.encode()).hexdigest()}")
