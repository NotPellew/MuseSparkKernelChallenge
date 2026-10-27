# ---- r20b streaming microbenchmarks (lab only): which global -> SM path reaches ~4.3 TB/s on the H200?
# Every kernel streams a contiguous per-CTA chunk of one 512 MB buffer (> L2) exactly once; TB/s = bytes / median time.
#  ldg<U, NT>             : NT threads, U independent ld.global.nc.v4 per thread in flight (rental dram_cuda: 4.4 TB/s)
#  tma<OPB, NL, S>        : one warp; ring of S slots of NL x OPB bytes; lane l < NL issues one 1D bulk copy of OPB
#                           bytes per slot; on full[slot] the warp re-issues the slot (no consumers)
#  tmac<OPB, NL, S, NCW>  : same ring + NCW consumer warps (wait full, one arrive per warp on empty; producer waits empty)
#  cpa<S, R>              : 128 threads, cp.async.cg 16 B x R per thread per stage, wait_group<S-1> ring
#  rows<NR>               : one warp, 2D tensor-map row copies (box {64 bf16, 1 row} = 128 B, 128B swizzle) from a 32 MB
#                           L2-resident buffer, NR rows per slot, 4 slots: ns per row copy per SM
_SMB_CUDA = r"""
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cuda.h>
#include <stdint.h>
namespace smb {
#define KDEV __device__ __forceinline__
KDEV void mbar_init(uint32_t a, uint32_t c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(a), "r"(c) : "memory"); }
KDEV void mbar_expect_tx(uint32_t a, uint32_t b) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(a), "r"(b) : "memory"); }
KDEV void mbar_arrive(uint32_t a) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(a) : "memory"); }
KDEV bool mbar_try(uint32_t a, uint32_t p) {
  uint32_t ok;
  asm volatile("{\n.reg .pred q;\nmbarrier.try_wait.parity.shared::cta.b64 q, [%1], %2;\nselp.u32 %0, 1, 0, q;\n}" : "=r"(ok) : "r"(a), "r"(p) : "memory");
  return ok != 0u;
}
KDEV void mbar_wait(uint32_t a, uint32_t p) {
  uint32_t n = 0;
  while (!mbar_try(a, p)) { if (++n > (1u << 26)) __trap(); }
}
KDEV void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
KDEV void tma_row(uint32_t dst, uint64_t tmap, int k, int row, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               ::"r"(dst), "l"(tmap), "r"(k), "r"(row), "r"(bar) : "memory");
}
KDEV void cp_async16(uint32_t s, const void* g) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(s), "l"(g) : "memory"); }
KDEV void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> KDEV void cp_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }
KDEV uint4 ldg_nc(const uint4* p) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
KDEV uint32_t sbase(uint8_t* sm) { return ((uint32_t)__cvta_generic_to_shared(sm) + 1023u) & ~1023u; }

template <int U, int NT>
__global__ void __launch_bounds__(NT) k_ldg(const uint4* __restrict__ buf, long long n16, int* sink) {
  const uint4* p = buf + (size_t)blockIdx.x * (size_t)n16 + threadIdx.x;
  uint32_t acc = 0;
  for (long long i = 0; i < n16; i += (long long)NT * U) {
    uint4 v[U];
#pragma unroll
    for (int u = 0; u < U; u++) v[u] = ldg_nc(p + i + u * NT);
#pragma unroll
    for (int u = 0; u < U; u++) acc ^= v[u].x ^ v[u].y ^ v[u].z ^ v[u].w;
  }
  if (acc == 0x9E3779B9u) sink[blockIdx.x] = (int)acc;
}

// producer-only TMA ring (one warp)
template <int OPB, int NL, int S>
__global__ void __launch_bounds__(32) k_tma(const uint8_t* __restrict__ buf, long long chunk, int* sink) {
  extern __shared__ uint8_t sm[];
  constexpr uint32_t SB = (uint32_t)OPB * NL;
  const uint32_t base = sbase(sm), bars = base + S * SB;
  const int lane = threadIdx.x;
  if (lane == 0) {
    for (int i = 0; i < S; i++) mbar_init(bars + 8u * i, 1u);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncwarp();
  const uint8_t* src = buf + (size_t)blockIdx.x * (size_t)chunk;
  const long long nst = chunk / SB;
  auto issue = [&](long long u, int slot) {
    const uint32_t full = bars + 8u * slot;
    if (lane == 0) mbar_expect_tx(full, SB);
    __syncwarp();
    if (lane < NL) bulk_g2s(base + slot * SB + lane * OPB, src + u * SB + lane * OPB, OPB, full);
  };
  for (int s = 0; s < S && s < nst; s++) issue(s, s);
  for (long long u = 0; u < nst; u++) {
    const int slot = (int)(u % S);
    mbar_wait(bars + 8u * slot, (uint32_t)((u / S) & 1));
    if (u + S < nst) issue(u + S, slot);
  }
  if (lane == 0 && nst == -1) sink[0] = 1;
}

// TMA ring with NCW consumer warps (wait full -> arrive empty), producer waits empty before refilling a slot
template <int OPB, int NL, int S, int NCW>
__global__ void __launch_bounds__(32 * (NCW + 1)) k_tmac(const uint8_t* __restrict__ buf, long long chunk, int* sink) {
  extern __shared__ uint8_t sm[];
  constexpr uint32_t SB = (uint32_t)OPB * NL;
  const uint32_t base = sbase(sm), bars = base + S * SB;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  if (threadIdx.x == 0) {
    for (int i = 0; i < S; i++) { mbar_init(bars + 8u * i, 1u); mbar_init(bars + 8u * (S + i), (uint32_t)NCW); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  const uint8_t* src = buf + (size_t)blockIdx.x * (size_t)chunk;
  const long long nst = chunk / SB;
  uint32_t acc = 0;
  if (warp == 0) {
    for (long long u = 0; u < nst; u++) {
      const int slot = (int)(u % S);
      if (u >= S) mbar_wait(bars + 8u * (S + slot), (uint32_t)(((u / S) - 1) & 1));
      const uint32_t full = bars + 8u * slot;
      if (lane == 0) mbar_expect_tx(full, SB);
      __syncwarp();
      if (lane < NL) bulk_g2s(base + slot * SB + lane * OPB, src + u * SB + lane * OPB, OPB, full);
    }
  } else {
    for (long long u = 0; u < nst; u++) {
      const int slot = (int)(u % S);
      mbar_wait(bars + 8u * slot, (uint32_t)((u / S) & 1));
      uint32_t v;
      asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(base + slot * SB + (uint32_t)((warp * 32 + lane) * 16) % SB) : "memory");
      acc ^= v;
      __syncwarp();
      if (lane == 0) mbar_arrive(bars + 8u * (S + slot));
    }
  }
  if (acc == 0x9E3779B9u) sink[blockIdx.x] = (int)acc;
}

// cp.async ring: 128 threads, stage = 128 x 16 B x R
template <int S, int R>
__global__ void __launch_bounds__(128) k_cpa(const uint8_t* __restrict__ buf, long long chunk, int* sink) {
  extern __shared__ uint8_t sm[];
  constexpr uint32_t SB = 128u * 16u * R;
  const uint32_t base = sbase(sm);
  const uint8_t* src = buf + (size_t)blockIdx.x * (size_t)chunk;
  const long long nst = chunk / SB;
  const int t = threadIdx.x;
  auto issue = [&](long long u, int slot) {
#pragma unroll
    for (int r = 0; r < R; r++) cp_async16(base + slot * SB + (r * 128 + t) * 16, src + u * SB + (r * 128 + t) * 16);
  };
  for (int s = 0; s < S - 1; s++) { if (s < nst) issue(s, s); cp_commit(); }
  for (long long u = 0; u < nst; u++) {
    if (u + S - 1 < nst) issue(u + S - 1, (int)((u + S - 1) % S));
    cp_commit();
    cp_wait<S - 1>();
  }
  cp_wait<0>();
  if (nst == -1) sink[0] = 1;
}

struct __align__(64) RArgs { CUtensorMap tm; int nrow; int nst; };
// row-TMA cost: one warp, 4 slots of NR rows x 128 B; rows pseudo-random in [0, nrow), k = 64 * (u & 63)
template <int NR>
__global__ void __launch_bounds__(32) k_rows(const __grid_constant__ RArgs a, int* sink) {
  extern __shared__ uint8_t sm[];
  constexpr int S = 4;
  constexpr uint32_t SB = (uint32_t)NR * 128u;
  const uint32_t base = sbase(sm), bars = base + S * ((SB + 1023u) & ~1023u);
  constexpr uint32_t SBA = (SB + 1023u) & ~1023u;
  const int lane = threadIdx.x;
  const uint64_t tmap = reinterpret_cast<uint64_t>(&a.tm);
  if (lane == 0) {
    for (int i = 0; i < S; i++) mbar_init(bars + 8u * i, 1u);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncwarp();
  auto issue = [&](int u, int slot) {
    const uint32_t full = bars + 8u * slot;
    if (lane == 0) mbar_expect_tx(full, SB);
    __syncwarp();
    for (int r = lane; r < NR; r += 32) {
      const int row = (int)(((uint32_t)(blockIdx.x * 7919 + u * 131 + r * 977)) % (uint32_t)a.nrow);
      tma_row(base + slot * SBA + r * 128, tmap, 64 * (u & 63), row, full);
    }
  };
  for (int s = 0; s < S; s++) issue(s, s);
  for (int u = 0; u < a.nst; u++) {
    const int slot = u % S;
    mbar_wait(bars + 8u * slot, (uint32_t)((u / S) & 1));
    if (u + S < a.nst) issue(u + S, slot);
  }
  if (a.nst == -1) sink[0] = 1;
}
}  // namespace smb

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <vector>
#include <string>

typedef CUresult (*SmbEncodeFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
                                const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
                                CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
struct SmbK { const void* fn; int kind; int threads; int smem; int a0, a1, a2, a3; const char* name; };
static const SmbK SMB_K[] = {
@@SMB_K@@
};
static const int SMB_N = sizeof(SMB_K) / sizeof(SMB_K[0]);
int smb_num() { return SMB_N; }
std::string smb_name(int64_t i) { return std::string(SMB_K[i].name); }
std::vector<int64_t> smb_info(int64_t i) {
  cudaFuncAttributes at;
  C10_CUDA_CHECK(cudaFuncGetAttributes(&at, SMB_K[i].fn));
  return {(int64_t)SMB_K[i].kind, (int64_t)SMB_K[i].threads, (int64_t)SMB_K[i].smem, (int64_t)at.numRegs};
}
int64_t smb_occ(int64_t i) {
  const SmbK& k = SMB_K[i];
  if (k.smem > 0 && cudaFuncSetAttribute(k.fn, cudaFuncAttributeMaxDynamicSharedMemorySize, k.smem) != cudaSuccess) {
    cudaGetLastError();
    return 0;
  }
  int nb = 0;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, k.fn, k.threads, (size_t)k.smem) != cudaSuccess) {
    cudaGetLastError();
    return 0;
  }
  return nb;
}
// stream buf (bytes) with grid CTAs; returns nothing (timed by the caller around a graph replay)
void smb_run(int64_t i, int64_t grid, torch::Tensor buf, torch::Tensor sink, torch::Tensor rowsbuf, int64_t nst) {
  const SmbK& k = SMB_K[i];
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  int* sk = sink.data_ptr<int>();
  if (k.kind == 4) {
    static SmbEncodeFn fn = nullptr;
    if (fn == nullptr) {
      void* p = nullptr;
      cudaDriverEntryPointQueryResult q = cudaDriverEntryPointSymbolNotFound;
      C10_CUDA_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q));
      TORCH_CHECK(q == cudaDriverEntryPointSuccess && p != nullptr, "smb: no cuTensorMapEncodeTiled");
      fn = (SmbEncodeFn)p;
    }
    smb::RArgs a;
    memset(&a, 0, sizeof(a));
    const int64_t nrow = rowsbuf.numel() / 4096;
    const cuuint64_t gdim[2] = {(cuuint64_t)4096, (cuuint64_t)nrow};
    const cuuint64_t gstr[1] = {(cuuint64_t)8192};
    const cuuint32_t box[2] = {(cuuint32_t)64, (cuuint32_t)1};
    const cuuint32_t es[2] = {(cuuint32_t)1, (cuuint32_t)1};
    TORCH_CHECK(fn(&a.tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, rowsbuf.data_ptr(), gdim, gstr, box, es,
                   CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                   CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS, "smb: encode");
    a.nrow = (int)nrow;
    a.nst = (int)nst;
    void* args[] = {(void*)&a, (void*)&sk};
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((unsigned)grid);
    cfg.blockDim = dim3((unsigned)k.threads);
    cfg.dynamicSmemBytes = (size_t)k.smem;
    cfg.stream = st;
    C10_CUDA_CHECK(cudaLaunchKernelExC(&cfg, k.fn, args));
    return;
  }
  const long long bytes = (long long)buf.numel();
  long long chunk = bytes / grid;
  const long long gran = 65536;   // every stage size used divides 64 KB
  chunk = (chunk / gran) * gran;
  const void* bp = buf.data_ptr();
  long long n16 = chunk / 16;
  void* args3[] = {(void*)&bp, (void*)(k.kind == 0 ? (void*)&n16 : (void*)&chunk), (void*)&sk};
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)grid);
  cfg.blockDim = dim3((unsigned)k.threads);
  cfg.dynamicSmemBytes = (size_t)k.smem;
  cfg.stream = st;
  C10_CUDA_CHECK(cudaLaunchKernelExC(&cfg, k.fn, args3));
}
"""
_SMB_PYBIND = r"""
m.def("smb_num", &smb_num);
m.def("smb_name", &smb_name);
m.def("smb_info", &smb_info);
m.def("smb_occ", &smb_occ);
m.def("smb_run", &smb_run);
"""
# (kind, a0, a1, a2, a3): 0 ldg (U, NT); 1 tma (OPB, NL, S); 2 tmac (OPB, NL, S, NCW); 3 cpa (S, R); 4 rows (NR)
SMB_KERNELS = [
    (0, 4, 256, 0, 0), (0, 8, 256, 0, 0), (0, 4, 512, 0, 0),
    (1, 2048, 1, 32, 0), (1, 2048, 1, 64, 0), (1, 2048, 8, 8, 0), (1, 8192, 1, 8, 0), (1, 8192, 1, 16, 0),
    (1, 8192, 4, 4, 0), (1, 32768, 1, 2, 0), (1, 32768, 1, 4, 0), (1, 32768, 1, 6, 0), (1, 16384, 4, 3, 0),
    (1, 4096, 1, 24, 0), (1, 4096, 1, 48, 0),
    (2, 8192, 1, 16, 4), (2, 32768, 1, 6, 4), (2, 4096, 4, 10, 16), (2, 2048, 4, 12, 16),
    (3, 4, 8, 0, 0), (3, 8, 8, 0, 0), (3, 6, 16, 0, 0),
    (4, 8, 0, 0, 0), (4, 32, 0, 0, 0), (4, 64, 0, 0, 0),
]
# per kernel: CTAs per SM to test (capped by occupancy)
SMB_CPS = {0: (4,), 1: (1, 2, 4), 2: (1,), 3: (1, 2, 4), 4: (1,)}


def _smb_smem(k):
    kind, a0, a1, a2, a3 = k
    if kind == 1:
        return 1024 + a0 * a1 * a2 + 8 * a2
    if kind == 2:
        return 1024 + a0 * a1 * a2 + 16 * a2
    if kind == 3:
        return 1024 + a0 * 128 * 16 * a1
    if kind == 4:
        return 1024 + 4 * (((a0 * 128) + 1023) // 1024 * 1024) + 64
    return 0


def _smb_source():
    lines = []
    for k in SMB_KERNELS:
        kind, a0, a1, a2, a3 = k
        if kind == 0:
            fn, thr, nm = f"smb::k_ldg<{a0},{a1}>", a1, f"ldg U{a0} T{a1}"
        elif kind == 1:
            fn, thr, nm = f"smb::k_tma<{a0},{a1},{a2}>", 32, f"tma op{a0 // 1024}K x{a1} S{a2} ({a0 * a1 * a2 // 1024}K)"
        elif kind == 2:
            fn, thr, nm = f"smb::k_tmac<{a0},{a1},{a2},{a3}>", 32 * (a3 + 1), f"tmac op{a0 // 1024}K x{a1} S{a2} c{a3} ({a0 * a1 * a2 // 1024}K)"
        elif kind == 3:
            fn, thr, nm = f"smb::k_cpa<{a0},{a1}>", 128, f"cpa S{a0} R{a1} ({a0 * a1 * 2}K)"
        else:
            fn, thr, nm = f"smb::k_rows<{a0}>", 32, f"rows NR{a0}"
        lines.append(f'  {{(const void*){fn}, {kind}, {thr}, {_smb_smem(k)}, {a0}, {a1}, {a2}, {a3}, "{nm}"}},')
    return _SMB_CUDA.replace("@@SMB_K@@", "\n".join(lines))


def _smb_build():
    from torch.utils.cpp_extension import load_inline
    major, minor = torch.cuda.get_device_capability()
    garch = f"{major}{minor}" + ("a" if major == 9 else "")
    src = _smb_source()
    h = hashlib.sha1((src + garch).encode()).hexdigest()[:12]
    saved = os.environ.get("TORCH_CUDA_ARCH_LIST")
    os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"
    import tempfile
    bdir = os.path.join(tempfile.gettempdir(), f"moe_smb_{h}")
    os.makedirs(bdir, exist_ok=True)
    t0 = time.time()
    try:
        ext = load_inline(name=f"moe_smb_{h}", build_directory=bdir, cpp_sources="",
                          cuda_sources=src + "\nPYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {\n" + _SMB_PYBIND + "\n}\n",
                          extra_cuda_cflags=["-O3", "-std=c++20", f"-gencode=arch=compute_{garch},code=sm_{garch}",
                                             "--expt-relaxed-constexpr"],
                          extra_cflags=["-O3"], verbose=False)
    finally:
        if saved is None:
            os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
        else:
            os.environ["TORCH_CUDA_ARCH_LIST"] = saved
    print(f"[smb] build {time.time() - t0:.1f}s sm_{garch} kernels={len(SMB_KERNELS)}", flush=True)
    return ext


def _smb_time(fn, reps=7):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(reps)]
    for a, b in ev:
        a.record()
        g.replay()
        b.record()
    torch.cuda.synchronize()
    del g
    return sorted(a.elapsed_time(b) * 1e3 for a, b in ev)[reps // 2]


def _smb_lab(mb=512, rows_nst=4096):
    t0 = time.time()
    ext = _smb_build()
    dev = torch.device("cuda")
    buf = torch.empty(mb * 2**20, dtype=torch.uint8, device=dev)
    buf.random_(0, 255)
    rows = torch.randn(4096 * 4096, device=dev).to(torch.bfloat16)   # 32 MB, L2-resident after the first pass
    sink = torch.zeros(4096, dtype=torch.int32, device=dev)
    nsm = _num_sms()
    res = []
    for i in range(ext.smb_num()):
        info = ext.smb_info(i)
        kind = info[0]
        occ = int(ext.smb_occ(i))
        for cps in SMB_CPS[kind]:
            if cps > occ:
                continue
            grid = nsm * cps
            try:
                if kind == 4:
                    fn = lambda: ext.smb_run(i, grid, buf, sink, rows, rows_nst)
                    ext.smb_run(i, grid, buf, sink, rows, rows_nst)
                    torch.cuda.synchronize()
                    us = _smb_time(fn)
                    nr = SMB_KERNELS[i][1]
                    res.append(f"{ext.smb_name(i)} cps{cps}: {us:.1f}us = {us * 1e3 / (rows_nst * nr / 1.0):.1f} ns/row/CTA"
                               f" ({grid * rows_nst * nr * 128 / us / 1e6:.2f} TB/s L2)")
                else:
                    fn = lambda: ext.smb_run(i, grid, buf, sink, rows, 0)
                    fn()
                    torch.cuda.synchronize()
                    us = _smb_time(fn)
                    chunk = (buf.numel() // grid) // 65536 * 65536
                    res.append(f"{ext.smb_name(i)} cps{cps}: {us:.1f}us {grid * chunk / us / 1e6:.2f} TB/s")
            except Exception as e:  # noqa: BLE001
                torch.cuda.synchronize()
                res.append(f"{ext.smb_name(i)} cps{cps}: FAILED {type(e).__name__}: {str(e)[:120]}")
            print("[smb] " + res[-1] + f" regs{info[3]} occ{occ}", flush=True)
    del buf, rows
    torch.cuda.synchronize()
    print(f"[smb] done {time.time() - t0:.1f}s", flush=True)


_prepare_r20b = prepare


def prepare(weights):
    state = _prepare_r20b(weights)
    try:
        _smb_lab()
    except Exception as e:  # noqa: BLE001
        torch.cuda.synchronize()
        print(f"[smb] failed: {type(e).__name__}: {str(e)[:300]}", flush=True)
    return state
