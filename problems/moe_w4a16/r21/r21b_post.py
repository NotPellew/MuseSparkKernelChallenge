# ---- r21b lab (check only): cand_r21b_lab.py = cand_r20_fc.py + r21/fsk_post.py + r21/r21a_post.py + this post.
# Timed = r20_fc's path. In prepare, per size (first item, orchestrator 10-27 / dev/kl_probe/moe_feed_2026-10-27.md):
# consumer-free stream probes over EXACTLY the touched experts' bytes (fsk's FA + FB copies of every touched expert),
# 1 CTA/SM TMA rings (1D cp.async.bulk, mbarrier) with contiguous-per-CTA vs block-interleaved order and 36 / 64 KB ops,
# plus ld.global.nc.v4 streams (4 CTA/SM x 256 thr, unroll 8) in both orders; once per run the same on a fresh 512 MB
# buffer (node calibration vs r20b's 4.4 TB/s). Then r21a's fsk A/B (B vs F FULL, main-alone Fm, loads-only Pm).
# Rates = bytes / (graph time - empty graph).
_SMB_CUDA = r"""
#include <cuda_runtime.h>
#include <stdint.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
namespace smb {
struct Piece { long long p, beg, len; };
__device__ __forceinline__ void mbar_init(uint32_t a, uint32_t c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(a), "r"(c) : "memory"); }
__device__ __forceinline__ void mbar_expect_tx(uint32_t a, uint32_t b) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(a), "r"(b) : "memory"); }
__device__ __forceinline__ void mbar_wait(uint32_t a, uint32_t ph) {
  asm volatile("{\n.reg .pred p;\nW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W_%=;\n}" ::"r"(a), "r"(ph) : "memory");
}
__device__ __forceinline__ void bulk(uint32_t dst, const void* src, uint32_t n, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               ::"r"(dst), "l"(src), "r"(n), "r"(bar), "l"(pol) : "memory");
}
__global__ void tma_stream(const Piece* __restrict__ pc, int npc, long long total, int opb, int S, int inter) {
  extern __shared__ __align__(128) uint8_t smem[];
  if (threadIdx.x != 0) return;
  const uint32_t ring = (uint32_t)__cvta_generic_to_shared(smem), bars = ring + (uint32_t)(S * opb);
  for (int s = 0; s < S; s++) mbar_init(bars + 8 * s, 1u);
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  const long long G = gridDim.x, b = blockIdx.x, nblk = (total + opb - 1) / opb;
  long long k0, ks, ke;
  if (inter) { k0 = b; ks = G; ke = nblk; } else { k0 = nblk * b / G; ks = 1; ke = nblk * (b + 1) / G; }
  uint32_t i = 0;
  int pi = 0;
  for (long long k = k0; k < ke; k += ks, i++) {
    const int slot = i % S;
    if (i >= (uint32_t)S) mbar_wait(bars + 8 * slot, ((i / S) - 1) & 1);
    long long off = k * opb, len = total - off < opb ? total - off : opb;
    mbar_expect_tx(bars + 8 * slot, (uint32_t)len);
    uint32_t dst = ring + (uint32_t)(slot * opb);
    while (pi > 0 && pc[pi].beg > off) pi--;
    while (len > 0) {
      while (pi + 1 < npc && pc[pi + 1].beg <= off) pi++;
      const long long in = off - pc[pi].beg, n = len < pc[pi].len - in ? len : pc[pi].len - in;
      bulk(dst, reinterpret_cast<const uint8_t*>(pc[pi].p) + in, (uint32_t)n, bars + 8 * slot, pol);
      dst += (uint32_t)n; off += n; len -= n;
    }
  }
  for (uint32_t j = i > (uint32_t)S ? i - S : 0; j < i; j++) mbar_wait(bars + 8 * (j % S), (j / S) & 1);
}
__device__ __forceinline__ uint4 ldnc(const uint4* p) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
__device__ __forceinline__ uint32_t stream_range(const Piece* pc, int npc, long long a, long long b) {
  uint32_t x = 0;
  for (int pi = 0; pi < npc; pi++) {
    long long lo = a > pc[pi].beg ? a : pc[pi].beg, hi = b < pc[pi].beg + pc[pi].len ? b : pc[pi].beg + pc[pi].len;
    if (lo >= hi) continue;
    const uint4* base = reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(pc[pi].p) + (lo - pc[pi].beg));
    const long long n = (hi - lo) >> 4;
    long long i = threadIdx.x;
    for (; i + 7 * 256 < n; i += 8 * 256) {
      uint4 v[8];
#pragma unroll
      for (int u = 0; u < 8; u++) v[u] = ldnc(base + i + u * 256);
#pragma unroll
      for (int u = 0; u < 8; u++) x ^= v[u].x ^ v[u].y ^ v[u].z ^ v[u].w;
    }
    for (; i < n; i += 256) { const uint4 v = ldnc(base + i); x ^= v.x ^ v.y ^ v.z ^ v.w; }
  }
  return x;
}
__global__ void __launch_bounds__(256) ldg_stream(const Piece* __restrict__ pc, int npc, long long total, int blk, int inter, int* sink) {
  uint32_t x = 0;
  const long long G = gridDim.x, b = blockIdx.x;
  if (inter) {
    for (long long k = b; k * blk < total; k += G) x ^= stream_range(pc, npc, k * blk, (k + 1) * blk < total ? (k + 1) * blk : total);
  } else {
    const long long n16 = total >> 4;
    x = stream_range(pc, npc, (n16 * b / G) << 4, (n16 * (b + 1) / G) << 4);
  }
  if (x == 0x9e3779b9u) sink[0] = (int)x;
}
}  // namespace smb
static void smb_tma(torch::Tensor pieces, int64_t total, int64_t opb, int64_t S, int64_t inter, int64_t grid) {
  const int smem = (int)(S * opb + 64);
  TORCH_CHECK(cudaFuncSetAttribute(smb::tma_stream, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess, "smb smem");
  smb::tma_stream<<<(unsigned)grid, 32, smem, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const smb::Piece*>(pieces.data_ptr<int64_t>()), (int)pieces.size(0), total, (int)opb, (int)S, (int)inter);
}
static void smb_ldg(torch::Tensor pieces, int64_t total, int64_t blk, int64_t inter, int64_t grid, torch::Tensor sink) {
  smb::ldg_stream<<<(unsigned)grid, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const smb::Piece*>(pieces.data_ptr<int64_t>()), (int)pieces.size(0), total, (int)blk, (int)inter, sink.data_ptr<int>());
}
"""
_SMB_PYBIND = r"""
  m.def("smb_tma", &smb_tma);
  m.def("smb_ldg", &smb_ldg);
"""
_SMB = {}
LAB_STREAMS = (("T37c", "tma", 36864, 4, 0), ("T64c", "tma", 65536, 3, 0), ("T37i", "tma", 36864, 4, 1),
               ("Lc", "ldg", 0, 0, 0), ("Li", "ldg", 65536, 0, 1))
LAB_STREAM_SIZES = (16, 1, 8, 32)
LAB_SIZES = (16, 8, 1, 32, "16s", 12, 4, 24, 48)


def _smb_build():
    if "ext" not in _SMB:
        from torch.utils.cpp_extension import load_inline
        major, minor = torch.cuda.get_device_capability()
        arch = f"{major}{minor}"
        h = hashlib.sha1((_SMB_CUDA + arch).encode()).hexdigest()[:12]
        import tempfile
        bdir = os.path.join(tempfile.gettempdir(), f"moe_smb_{h}")
        os.makedirs(bdir, exist_ok=True)
        saved = os.environ.get("TORCH_CUDA_ARCH_LIST")
        os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"
        try:
            _SMB["ext"] = load_inline(name=f"moe_smb_{h}", build_directory=bdir, cpp_sources="",
                                      cuda_sources=_SMB_CUDA + "\nPYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {\n" + _SMB_PYBIND + "\n}\n",
                                      extra_cuda_cflags=["-O3", "-std=c++20", f"-gencode=arch=compute_{arch},code=sm_{arch}"],
                                      extra_cflags=["-O3"], verbose=False)
        finally:
            if saved is None:
                os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
            else:
                os.environ["TORCH_CUDA_ARCH_LIST"] = saved
    return _SMB["ext"]


def _smb_pieces(state, experts, dev):
    fa, fb = state["fsk_fa"], state["fsk_fb"]
    fae, fbe = fa.numel() // NLOCAL, fb.numel() // NLOCAL
    rows, beg = [], 0
    for e in experts:
        for base, n in ((fa.data_ptr() + e * fae, fae), (fb.data_ptr() + e * fbe, fbe)):
            rows.append((base, beg, n))
            beg += n
    return torch.tensor(rows, dtype=torch.int64, device=dev), beg


def _smb_times(state, pieces, total, flush, empty, smax, sink):
    ext = _smb_build()
    G = _num_sms()
    out = {}
    for rnd in range(2):
        for name, kind, opb, S, inter in (LAB_STREAMS if rnd == 0 else LAB_STREAMS[::-1]):
            if kind == "tma":
                while S > 1 and S * opb + 64 > smax:
                    S -= 1
                fn = lambda: ext.smb_tma(pieces, total, opb, S, inter, G)
            else:
                fn = lambda: ext.smb_ldg(pieces, total, opb, inter, 4 * G, sink)
            out.setdefault(name, []).append(_lab_graph_time(fn, flush, reps=9))
    return " ".join(f"{n}={statistics.mean(v) - empty:.1f}us({total / ((statistics.mean(v) - empty) * 1e-6) / 1e12:.2f})"
                    for n, v in out.items())


_lab21_r21a = _lab21


def _lab21(state, weights):
    dev = weights["w13"].device
    t0 = time.time()
    try:
        flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=dev)
        tiny = torch.zeros(1, device=dev)
        empty = _lab_graph_time(lambda: tiny.add_(1), flush)
        smax = int(getattr(torch.cuda.get_device_properties(dev), "shared_memory_per_block_optin", 227 * 1024))
        sink = torch.zeros(4, dtype=torch.int32, device=dev)
        cal = torch.ones(512 * 2**20 // 4, dtype=torch.float32, device=dev)
        pc = torch.tensor([(cal.data_ptr(), 0, cal.numel() * 4)], dtype=torch.int64, device=dev)
        print(f"[smb] cal 512MB empty={empty:.2f} " + _smb_times(state, pc, cal.numel() * 4, flush, empty, smax, sink),
              flush=True)
        del cal
        for bs in LAB_STREAM_SIZES:
            for sd in LAB_SEEDS[:2]:
                d = _synth(bs, sd * 1000 + bs, "normal", dev)
                ids = d["topk_ids"]
                ex = sorted(set(int(e) for e in ids[(ids >= 0) & (ids < 32)].flatten().tolist()))
                pcs, total = _smb_pieces(state, ex, dev)
                print(f"[smb] bs{bs} seed{sd} {len(ex)}e {total / 1e6:.0f}MB "
                      + _smb_times(state, pcs, total, flush, empty, smax, sink), flush=True)
        del flush
    except Exception as e:  # noqa: BLE001
        torch.cuda.synchronize()
        print(f"[smb] failed: {type(e).__name__}: {str(e)[:300]}", flush=True)
    print(f"[smb] done {time.time() - t0:.1f}s", flush=True)
    return _lab21_r21a(state, weights)
# prepare-time budget on the judge (cold builds: board ~58 s, mkw ~48 s, wsk ~51 s, fsk 3 variants ~40 s, smb ~15 s):
# the lab's timed score is irrelevant (check only), so wsk / mkw stay off (B at bs <= 90 = the r19 board path, unchanged)
WS_TABLE = {}
KW_TABLE = {}
