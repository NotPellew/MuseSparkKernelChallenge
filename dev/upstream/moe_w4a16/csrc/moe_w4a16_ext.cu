// moe_w4a16_ext.cu - the instantiated kernels, their launchers and the pybind module (built by muse_moe/build.py with load_inline).
//
// The kernel instances below are exactly the configurations the board file's dispatch table (and its two safety fallbacks)
// launches; muse_moe/dispatch.py maps batch sizes to them. Everything the kernels need to know about a variant at launch time
// (shared-memory footprint, threads) is computed here from the same parameters the kernel is instantiated with.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <vector>

#include "moe_w4a16.cuh"

namespace moe {

typedef void (*GemmFn)(GemmArgs);

// One row per instantiated gemm_kernel. Columns after the name repeat the template arguments (the launcher needs them for the
// shared-memory size and the Python side for the dispatch table / reporting).
//   gemm_kernel<KS, RB, NT8, DSS, GATED, MINB, SFGEN, ADAPT, XR, PW, DFL>
struct Variant {
  const char* name;
  GemmFn fn;
  int ks, rb, nt8, dss, gated, minb, sfgen, adapt, xr, pw, dfl;
};
#define MOE_VARIANT(name, KS, RB, NT8, DSS, GATED, MINB, SFGEN, ADAPT, XR, PW, DFL)                                              \
  {name, (GemmFn)gemm_kernel<KS, RB, NT8, DSS, GATED, MINB, SFGEN, ADAPT, XR, PW, DFL>, KS, RB, NT8, DSS, GATED, MINB, SFGEN, ADAPT, XR, PW, DFL}

static const Variant VARIANTS[] = {
    // ---- K1 (grouped W13 GEMM + SwiGLU). "dfl" = releases per-expert counters; "aN" = adaptive tile width up to N*8 tokens
    MOE_VARIANT("k1_ks8_rb2_nt1",      8, 2, 1, 1, true, 2, false, false, 2, false, false),   //  0  bs 1 (no dataflow)
    MOE_VARIANT("k1_ks4_rb2_nt1_dfl",  4, 2, 1, 1, true, 2, false, false, 2, false, true),    //  1  bs 3-5, 12-22
    MOE_VARIANT("k1_ks2_rb2_nt1_dfl",  2, 2, 1, 1, true, 2, false, false, 2, false, true),    //  2  bs 6-11
    MOE_VARIANT("k1_ks2_rb2_a2_dfl",   2, 2, 2, 1, true, 2, false, true,  2, false, true),    //  3  bs 23-181 (16-token tiles)
    MOE_VARIANT("k1_ks2_rb2_a4_dfl",   2, 2, 4, 1, true, 1, false, true,  2, false, true),    //  4  bs >= 182 (dequant-once, 32-token tiles)
    MOE_VARIANT("k1_portable",         4, 1, 1, 1, true, 3, false, false, 0, false, false),   //  5  fits any shared memory (x in registers)
    MOE_VARIANT("k1_genscale",         2, 1, 2, 2, true, 2, true,  false, 0, false, false),   //  6  any E4M3 scale byte (LUT)
    // ---- K2 (grouped W2 GEMM, y in FP32)
    MOE_VARIANT("k2_ks4_rb1_nt1",      4, 1, 1, 1, false, 3, false, false, 2, true, false),   //  7  bs 1
    MOE_VARIANT("k2_ks4_rb2_nt1_dfl",  4, 2, 1, 1, false, 2, false, false, 2, true, true),    //  8  bs 3-11
    MOE_VARIANT("k2_ks2_rb2_nt1_dfl",  2, 2, 1, 1, false, 2, false, false, 2, true, true),    //  9  bs 12-22
    MOE_VARIANT("k2_ks2_rb2_a2_dfl",   2, 2, 2, 1, false, 2, false, true,  2, true, true),    // 10  bs 23-181
    MOE_VARIANT("k2_ks2_rb2_nt2_dfl",  2, 2, 2, 1, false, 2, false, false, 2, true, true),    // 11  bs >= 182
    MOE_VARIANT("k2_portable",         4, 1, 1, 1, false, 3, false, false, 0, false, false),  // 12
    MOE_VARIANT("k2_genscale",         2, 1, 2, 2, false, 2, true,  false, 0, false, false),  // 13
};
static const int NVAR = sizeof(VARIANTS) / sizeof(VARIANTS[0]);

// Dynamic shared memory of a variant at batch size bs (mirrors the carve-up at the top of gemm_kernel; bs <= 1024).
static size_t smem_bytes(const Variant& v, int bs) {
  const int rbg = NW / v.ks;
  const size_t red = v.ks > 1 ? (size_t)(v.ks - 1) * rbg * v.rb * v.nt8 * 4 * 32 * 4 : 0;   // k-slice reduction, double buffered below
  const int mw = (bs + 31) / 32;
  size_t b = SI_N * 4 + (v.sfgen ? 1024 : 0) + 2 * red + 32 * (size_t)mw * 4 + (size_t)((bs * 8 + 7) & ~7) * 2 + (size_t)bs * 8;
  b = ((b + 15) & ~(size_t)15) + (size_t)(NW * 32 + 4) * 4 + (size_t)(NW * 8 + 8) * 4;   // DFL flush table + scratch
  if (v.xr) b = ((b + 15) & ~(size_t)15) + (size_t)v.ks * 2 * v.nt8 * 4096;               // x ring: 2 slots per k-slice group
  return (b + 15) & ~(size_t)15;
}

static void launch(const void* fn, int grid, int block, size_t smem, bool pdl, cudaStream_t st, void** args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid);
  cfg.blockDim = dim3(block);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = st;
  cudaLaunchAttribute attr[1];
  int na = 0;
  if (pdl) {
    attr[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[na].val.programmaticStreamSerializationAllowed = 1;
    na++;
  }
  cfg.attrs = attr;
  cfg.numAttrs = na;
  C10_CUDA_CHECK(cudaLaunchKernelExC(&cfg, fn, args));
}

}  // namespace moe

int num_variants() { return moe::NVAR; }

// (name, ks, rb, nt8, dss, gated, minb, sfgen, adapt, xr, pw, dfl) as a string + ints, plus the compiled resource usage
std::vector<std::string> variant_names() {
  std::vector<std::string> r;
  for (int i = 0; i < moe::NVAR; i++) r.push_back(moe::VARIANTS[i].name);
  return r;
}

std::vector<int64_t> variant_info(int64_t i) {
  const moe::Variant& v = moe::VARIANTS[i];
  cudaFuncAttributes at;
  C10_CUDA_CHECK(cudaFuncGetAttributes(&at, (const void*)v.fn));
  return {v.ks, v.rb, v.nt8, v.dss, v.gated, v.minb, v.sfgen, v.adapt, v.xr, v.pw, v.dfl,
          at.numRegs, (int64_t)at.localSizeBytes, at.maxThreadsPerBlock};
}

int64_t variant_smem(int64_t i, int64_t bs) { return (int64_t)moe::smem_bytes(moe::VARIANTS[i], (int)bs); }

void set_max_smem(int64_t i, int64_t bytes) {
  C10_CUDA_CHECK(cudaFuncSetAttribute((const void*)moe::VARIANTS[i].fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes));
}

int64_t max_blocks_per_sm(int64_t i, int64_t bs) {
  const moe::Variant& v = moe::VARIANTS[i];
  int nb = 0;
  C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, (const void*)v.fn, moe::NW * 32, moe::smem_bytes(v, (int)bs)));
  return nb;
}

// K1. Always launched WITHOUT the programmatic-stream-serialization attribute (a.pdl = 0): it starts when the preceding stream work is
// done. (The kernels carry a PDL wait for a PDL-launched K1, but they read `ids` for the routing BEFORE it, so a K1 PDL-launched behind a
// kernel that writes ids would race: not offered.)
// rdy/dflow/dfl: DFL builds only (release counters, lazy-flush window); ignored by the other variants.
void k1(int64_t vi, int64_t grid, torch::Tensor ids, torch::Tensor wq, torch::Tensor wsf, torch::Tensor gsc, torch::Tensor x,
        torch::Tensor inter, torch::Tensor zrow, int64_t lstart, int64_t lcount, int64_t nrb, torch::Tensor rdy,
        int64_t dflow, int64_t dfl) {
  const moe::Variant& v = moe::VARIANTS[vi];
  TORCH_CHECK(v.gated, "k1: not a K1 variant");
  moe::GemmArgs a = {};
  a.ids = ids.data_ptr<int>();
  a.wq = reinterpret_cast<const uint4*>(wq.data_ptr());
  a.wsf = reinterpret_cast<const uint4*>(wsf.data_ptr());
  a.gsc = gsc.data_ptr<float>();
  a.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  a.out = inter.data_ptr();
  a.zrow = reinterpret_cast<const __nv_bfloat16*>(zrow.data_ptr());
  a.bs = (int)ids.size(0);
  a.lstart = (int)lstart;
  a.lcount = (int)lcount;
  a.nrb = (int)nrb;
  a.pdl = 0;
  a.rdy = dflow ? rdy.data_ptr<int>() : nullptr;
  a.dflow = (int)dflow;
  a.dfl = (int)dfl;
  void* args[] = {&a};
  moe::launch((const void*)v.fn, (int)grid, moe::NW * 32, moe::smem_bytes(v, a.bs), false, at::cuda::getCurrentCUDAStream(), args);
}

// K2. PDL-launched behind K1. dflow != 0 (DFL builds): no griddepcontrol.wait, per-expert acquire polls on rdy; k1nt8 / k1adapt /
// k1nrbg describe K1's tiling (how many releases each expert gets). pfd: see GemmArgs (0 in every shipped table entry).
void k2(int64_t vi, int64_t grid, torch::Tensor ids, torch::Tensor wq, torch::Tensor wsf, torch::Tensor gsc, torch::Tensor inter,
        torch::Tensor y, torch::Tensor zrow, int64_t lstart, int64_t lcount, int64_t nrb, bool pdl, torch::Tensor rdy,
        int64_t dflow, int64_t k1nt8, int64_t k1adapt, int64_t k1nrbg, int64_t pfd) {
  const moe::Variant& v = moe::VARIANTS[vi];
  TORCH_CHECK(!v.gated, "k2: not a K2 variant");
  moe::GemmArgs a = {};
  a.ids = ids.data_ptr<int>();
  a.wq = reinterpret_cast<const uint4*>(wq.data_ptr());
  a.wsf = reinterpret_cast<const uint4*>(wsf.data_ptr());
  a.gsc = gsc.data_ptr<float>();
  a.x = reinterpret_cast<const __nv_bfloat16*>(inter.data_ptr());
  a.out = y.data_ptr();
  a.zrow = reinterpret_cast<const __nv_bfloat16*>(zrow.data_ptr());
  a.bs = (int)ids.size(0);
  a.lstart = (int)lstart;
  a.lcount = (int)lcount;
  a.nrb = (int)nrb;
  a.pdl = pdl ? 1 : 0;
  a.pfd = (int)pfd;
  a.rdy = dflow ? rdy.data_ptr<int>() : nullptr;
  a.dflow = (int)dflow;
  a.k1nt8 = (int)k1nt8;
  a.k1adapt = (int)k1adapt;
  a.k1nrbg = (int)k1nrbg;
  void* args[] = {&a};
  moe::launch((const void*)v.fn, (int)grid, moe::NW * 32, moe::smem_bytes(v, a.bs), pdl, at::cuda::getCurrentCUDAStream(), args);
}

// K3. Always PDL-launched behind K2. rdy: the DFL counters to zero (None for chains without dataflow).
void k3(torch::Tensor ids, torch::Tensor topw, torch::Tensor y, torch::Tensor nw, torch::Tensor out, int64_t lstart,
        int64_t lcount, c10::optional<torch::Tensor> rdy) {
  const int* ip = ids.data_ptr<int>();
  const float* tp = topw.data_ptr<float>();
  const float* yp = y.data_ptr<float>();
  TORCH_CHECK(nw.scalar_type() == at::kBFloat16, "k3: post_norm_w must be bf16");
  const __nv_bfloat16* np_ = reinterpret_cast<const __nv_bfloat16*>(nw.data_ptr());
  __nv_bfloat16* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  int ls = (int)lstart, lc = (int)lcount;
  int* rp = rdy.has_value() ? rdy->data_ptr<int>() : nullptr;
  void* args[] = {(void*)&ip, (void*)&tp, (void*)&yp, (void*)&np_, (void*)&op, &ls, &lc, (void*)&rp};
  moe::launch((const void*)moe::combine_kernel, (int)ids.size(0), 512, 0, true, at::cuda::getCurrentCUDAStream(), args);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("num_variants", &num_variants);
  m.def("variant_names", &variant_names);
  m.def("variant_info", &variant_info);
  m.def("variant_smem", &variant_smem);
  m.def("set_max_smem", &set_max_smem);
  m.def("max_blocks_per_sm", &max_blocks_per_sm);
  m.def("k1", &k1);
  m.def("k2", &k2);
  m.def("k3", &k3);
}
