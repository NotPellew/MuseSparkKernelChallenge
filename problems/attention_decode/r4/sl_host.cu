
// ------------------------------------------------------------------------------------------------ host
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

// kernel attributes only ever grow (one setting serves every smaller launch)
template <bool VER, int NW, int MB>
static cudaError_t sl_attr(int smem, int ns) {
  static int smem_set = 0;
  static bool np_set = false;
  auto k = sl::sl_kernel<VER, NW, MB>;
  cudaError_t e = cudaSuccess;
  if (smem > smem_set) {
    e = cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    if (e != cudaSuccess) return e;
    smem_set = smem;
  }
  if (ns > 8 && !np_set) {
    e = cudaFuncSetAttribute(k, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    if (e != cudaSuccess) return e;
    np_set = true;
  }
  return e;
}

static cudaLaunchConfig_t sl_cfg(int ns, int B, int smem, int nw, cudaStream_t stream, cudaLaunchAttribute* attr) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)ns, (unsigned)B, 1);
  cfg.blockDim = dim3(32 * nw, 1, 1);
  cfg.dynamicSmemBytes = (size_t)smem;
  cfg.stream = stream;
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = (unsigned)ns;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  return cfg;
}

template <bool VER, int NW, int MB>
static void sl_go(const sl::Params& p, int ns, int B, int smem, cudaStream_t stream) {
  C10_CUDA_CHECK((sl_attr<VER, NW, MB>(smem, ns)));
  cudaLaunchAttribute attr[1];
  cudaLaunchConfig_t cfg = sl_cfg(ns, B, smem, NW, stream, attr);
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, sl::sl_kernel<VER, NW, MB>, p));
}

template <bool VER, int NW, int MB>
static int sl_occ(int ns, int smem) {
  int n = 0;
  if (sl_attr<VER, NW, MB>(smem, ns) != cudaSuccess) return 0;
  cudaLaunchAttribute attr[1];
  cudaLaunchConfig_t cfg = sl_cfg(ns, 1, smem, NW, 0, attr);
  if (cudaOccupancyMaxActiveClusters(&n, sl::sl_kernel<VER, NW, MB>, &cfg) != cudaSuccess) return 0;
  return n;
}

// max co-resident clusters for (L, ns, smem, warps); 0 = cannot launch
int64_t sl_clusters(int64_t L, int64_t ns, int64_t smem, int64_t nw) {
  const int n = L == 1 ? (nw == 3 ? sl_occ<false, 8, 3>((int)ns, (int)smem) : sl_occ<false, 8, 0>((int)ns, (int)smem))
                       : (nw == 16 ? sl_occ<true, 16, 1>((int)ns, (int)smem) : sl_occ<true, 8, 0>((int)ns, (int)smem));
  cudaGetLastError();  // clear any error of the attribute calls (e.g. smem above the opt-in limit)
  return n;
}

static unsigned long long* g_sl_prof = nullptr;  // LAB builds only
void sl_prof_set(at::Tensor buf) {
  g_sl_prof = buf.numel() ? reinterpret_cast<unsigned long long*>(buf.data_ptr()) : nullptr;
}

void sl_launch(at::Tensor qkv, at::Tensor kc, at::Tensor vc, at::Tensor pt, at::Tensor seq, at::Tensor loc,
               at::Tensor ksc, at::Tensor vsc, at::Tensor invf, at::Tensor out, int64_t B, int64_t L,
               int64_t stride_tok, int64_t stride_pt, int64_t page, int64_t window, int64_t ns, int64_t smem,
               int64_t qs_off, double sm_log2, double eps, int64_t nw, at::Tensor ws, at::Tensor wsl, int64_t ncl,
               int64_t push) {
  sl::Params p;
  p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  p.kc = reinterpret_cast<uint8_t*>(kc.data_ptr());
  p.vc = reinterpret_cast<uint8_t*>(vc.data_ptr());
  p.pt = reinterpret_cast<const int*>(pt.data_ptr());
  p.seq = reinterpret_cast<const int*>(seq.data_ptr());
  p.loc = reinterpret_cast<const long long*>(loc.data_ptr());
  p.ksc = reinterpret_cast<const float*>(ksc.data_ptr());
  p.vsc = reinterpret_cast<const float*>(vsc.data_ptr());
  p.invf = reinterpret_cast<const float*>(invf.data_ptr());
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.stride_tok = (int)stride_tok;
  p.stride_pt = (int)stride_pt;
  int lg = 0;
  while ((1LL << lg) < page) lg++;
  TORCH_CHECK((1LL << lg) == page, "SL: page size must be a power of two");
  p.page_lg = lg;
  p.window = (int)window;
  p.L = (int)L;
  p.qs_off = (int)qs_off;
  p.sm_log2 = (float)sm_log2;
  p.eps = (float)eps;
  p.prof = g_sl_prof;
  p.ncl = (int)ncl;
  p.push = push ? 1 : 0;
  p.ws = ncl > 1 ? reinterpret_cast<float*>(ws.data_ptr()) : nullptr;
  p.wsl = ncl > 1 ? reinterpret_cast<float*>(wsl.data_ptr()) : nullptr;
  const int gy = (int)(B * ncl);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  if (L == 1 && nw == 3)  // decode, 8 warps, 3 CTAs/SM
    sl_go<false, 8, 3>(p, (int)ns, gy, (int)smem, stream);
  else if (L == 1)
    sl_go<false, 8, 0>(p, (int)ns, gy, (int)smem, stream);
  else if (nw == 16)
    sl_go<true, 16, 1>(p, (int)ns, gy, (int)smem, stream);
  else
    sl_go<true, 8, 0>(p, (int)ns, gy, (int)smem, stream);
  TORCH_CHECK(ncl <= 32 * sl::MG_MAXP, "SL: too many clusters per request for sl_merge");
  if (ncl > 1) {  // merge the clusters' partials (programmatic dependent launch: overlaps sl_kernel's tail)
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((unsigned)(B * L * 16), 1, 1);
    cfg.blockDim = dim3(256, 1, 1);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, sl::sl_merge, p, (int)(L == 1 ? 16 : 128)));
  }
}
