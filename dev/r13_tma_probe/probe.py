# okc: dev probe (not a submission) -- dev/r13_tma_probe/probe.py
"""Does a TMA 1D bulk stream beat plain ld.global.nc on OUR 12-bit packed bf16 weight planes, and how much of
that feed can a decompressing consumer keep?

Question this answers (dev/research/BF16_GAP_vs_public_2026-10-27.md, E0/E2): at m <= 32 our lzk/lsk kernels
stream the losslessly packed 12-bit weights straight into registers with ld.global.nc v4 and reach 57-71% of
the 4.8 TB/s floor where the public rows reach 65-79%. A MoE lane measured, on the same judge, TMA 1D bulk
reads at 3.7-4.05 TB/s vs LDG at 3.17-3.55 on real weight bytes (problems/moe_w4a16/r21/r21b_post.py [smb]).
This probe asks whether that holds for the 12-bit planes and what a decode-only consumer costs.

Per (layer, m) case, over EXACTLY the packed bytes our board kernel reads (cand_r12_a._lzk_encode):
  a   our board kernel for that shape (cand_r12_a LZK_TABLE row), verified against the judge reference
  Lp  ld.global.nc stream at OUR kernel's access pattern (same grid, 8 warps/CTA, 3 x 16 B per lane per
      (16-row block, 64-wide chunk), L1::no_allocate), loads only, no decode, no MMA
  Lc  best-effort LDG: 4 CTA/SM x 256 threads, unroll 8, one contiguous range per CTA
  Li  best-effort LDG, 64 KB block interleaved across CTAs
  T32c/T36c/T64c   TMA 1D bulk ring (cp.async.bulk + mbarrier), 32/36/64 KB ops, 4/4/3 stages, 1 CTA/SM,
                   1 warp (the [smb] geometry: directly comparable to the MoE numbers), contiguous per CTA
  T36i             same at 36 KB, block-interleaved
  T64w             same at 64 KB / 3 stages with 8 warps (the feed baseline the decode variant uses)
  d64w/d32w/d32i   TMA feed + 12-bit -> bf16 decode of every record from smem (dec8, the exact lzk decode),
                   no MMA, no store: does unpacking keep up with the feed?

Timing is the judge's: CUDA-graph replay, a 256 MB read flush before each replay, >= 50 replays per variant
(2 interleaved rounds of --reps, forward then reverse), median, minus an empty-graph baseline. TB/s is on the
packed bytes. The last line, [bf16tma], puts the best TMA feed and the best TMA+decode next to (a); keep = c/d is
the fraction of the feed a decompressing consumer retains. % columns are against --peak (default 4.8 TB/s, H200).

usage:
  python dev/r13_tma_probe/probe.py                 # all cases, H200, ~5 min
  python dev/r13_tma_probe/probe.py --smoke         # 2 cases, 6 replays: exercises every path (sm_120 ok,
                                                    # timings meaningless on the shared 5070 Ti)
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import statistics
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

FLUSH_MB = 256          # "a 256 MB cold-L2 flush between replays" (H200 L2 = 50 MB)
FLUSH_CAL_MB = 512      # node calibration buffer (same as r21b's [smb] cal)

# (layer, m): every case is one the board routes to lzk, i.e. whose weight bytes are the 12-bit planes.
CASES = (("pooler", 1), ("pooler", 8), ("pooler", 16), ("pooler", 32),
         ("qkv_gate", 1), ("qkv_gate", 8), ("unpooler", 16), ("unpooler", 32))
SMOKE_CASES = (("pooler", 1), ("qkv_gate", 8))

# name, kind, args
#   ldg:  "pattern" (our kernel's W access pattern) | "seq" (best effort, contiguous per CTA) | "seq64" (64 KB
#         block interleaved)
#   tma:  (opb, stages, interleaved, threads)   -- feed only
#   dec:  (opb, stages, interleaved, threads)   -- feed + decode from smem; opb must be a multiple of
#                                                  1536 B = one 12-bit record
STREAMS = (
    ("Lp", "ldg", "pattern"),
    ("Lc", "ldg", "seq"),
    ("Li", "ldg", "seq64"),
    ("T32c", "tma", (32768, 4, 0, 32)),
    ("T36c", "tma", (36864, 4, 0, 32)),
    ("T64c", "tma", (65536, 3, 0, 32)),
    ("T36i", "tma", (36864, 4, 1, 32)),
    ("T64w", "tma", (65536, 3, 0, 256)),
    ("d64w", "dec", (64512, 3, 0, 256)),
    ("d32w", "dec", (32256, 4, 0, 256)),
    ("d32i", "dec", (32256, 4, 1, 256)),
)

# ================================================================ kernels
# The TMA ring is r21b_post.py's [smb] tma_stream (same mbarrier protocol, same 32/36/64 KB ops, 1 CTA/SM,
# contiguous-vs-interleaved order); the decode variant adds the lzk consumer (dec8 from smem, no MMA). The LDG
# pattern kernel is lzk_kernel's W loads with the MMA removed.
_CUDA = r"""
#include <cuda_runtime.h>
#include <stdint.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

namespace bfp {

constexpr int RECB = 96 * 16;  // bytes of one lzk record: 16 rows x 64 weights = 2 x 32 low-byte uint4 + 32 code uint4

__device__ __forceinline__ void mbar_init(uint32_t a, uint32_t c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(a), "r"(c) : "memory"); }
__device__ __forceinline__ void mbar_expect_tx(uint32_t a, uint32_t b) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(a), "r"(b) : "memory"); }
__device__ __forceinline__ void mbar_wait(uint32_t a, uint32_t ph) {
  asm volatile("{\n.reg .pred p;\nW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W_%=;\n}" ::"r"(a), "r"(ph) : "memory");
}
__device__ __forceinline__ void bulk(uint32_t dst, const void* src, uint32_t n, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               ::"r"(dst), "l"(src), "r"(n), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ uint4 ldnc(const uint4* p) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
  return d;
}
// lzk_core.py's decode: 8 weights of one k16 block from two low-byte words and one code word
__device__ __forceinline__ void dec8(uint32_t sw0, uint32_t sw1, uint32_t c, uint32_t q4, uint32_t (&a)[4]) {
  const uint32_t ra = ((c << 4) & 0x80808080u) | ((c & 0x07070707u) + q4);
  const uint32_t rb = (c & 0x80808080u) | (((c >> 4) & 0x07070707u) + q4);
  a[0] = prmt(sw0, ra, 0x5140);
  a[1] = prmt(sw0, ra, 0x7362);
  a[2] = prmt(sw1, rb, 0x5140);
  a[3] = prmt(sw1, rb, 0x7362);
}

// DEC = 1: decode every record of the stage from smem (warp w takes the records whose chunk index is warp mod
// nwarps, exactly the chunk-per-warp split of lzk_kernel); DEC = 0: feed only.
template <int DEC>
__global__ void tma_kernel(const uint4* __restrict__ wz, long long total, int opb, int S, int inter, uint32_t q4,
                           int* sink) {
  extern __shared__ __align__(128) uint8_t smem[];
  const int nw = (int)blockDim.x >> 5;
  const uint32_t ring = (uint32_t)__cvta_generic_to_shared(smem), bars = ring + (uint32_t)(S * opb);
  if (threadIdx.x == 0) {
    for (int s = 0; s < S; s++) mbar_init(bars + 8 * s, 1u);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  const long long G = gridDim.x, b = blockIdx.x, nblk = (total + opb - 1) / opb;
  long long k0, ks, ke;
  if (inter) { k0 = b; ks = G; ke = nblk; } else { k0 = nblk * b / G; ks = 1; ke = nblk * (b + 1) / G; }
  const long long nb = ks == 1 ? ke - k0 : (ke - k0 + ks - 1) / ks;
  if (nb <= 0) return;
  auto issue = [&](long long i) {
    const int slot = (int)(i % S);
    const long long off = (k0 + i * ks) * (long long)opb;
    const uint32_t len = (uint32_t)(total - off < (long long)opb ? total - off : (long long)opb);
    mbar_expect_tx(bars + 8 * slot, len);
    bulk(ring + (uint32_t)(slot * opb), reinterpret_cast<const uint8_t*>(wz) + off, len, bars + 8 * slot, pol);
  };
  if (threadIdx.x == 0) { const long long n0 = nb < S ? nb : S; for (long long i = 0; i < n0; i++) issue(i); }
  uint32_t acc = 0;
  const int lane = (int)threadIdx.x & 31, warp = (int)threadIdx.x >> 5;
  for (long long i = 0; i < nb; i++) {
    const int slot = (int)(i % S);
    if (threadIdx.x == 0) mbar_wait(bars + 8 * slot, (uint32_t)((i / S) & 1));
    __syncthreads();  // stage i complete and visible to the whole CTA
    if (DEC) {
      const int R = opb / RECB;                       // records per stage
      const long long gr0 = (k0 + i * ks) * (long long)R;
      const uint8_t* st = smem + (size_t)slot * opb;
      const int first = (int)((warp - (gr0 % nw) + 8 * nw) % nw);  // this warp's records: (gr0 + rr) % nw == warp
      for (int rr = first; rr < R; rr += nw) {
        const uint4* p = reinterpret_cast<const uint4*>(st + (size_t)rr * RECB) + lane;
        const uint4 s0 = p[0], s1 = p[32], cc = p[64];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          const uint4& s = u < 2 ? s0 : s1;
          const uint32_t c = u == 0 ? cc.x : u == 1 ? cc.y : u == 2 ? cc.z : cc.w;
          uint32_t a[4];
          dec8((u & 1) ? s.z : s.x, (u & 1) ? s.w : s.y, c, q4, a);
          acc ^= a[0] ^ a[1] ^ a[2] ^ a[3];
        }
      }
    }
    __syncthreads();  // every thread is done with this slot before it is refilled
    if (threadIdx.x == 0 && i + S < nb) issue(i + S);
  }
  if (DEC && acc == 0x9e3779b9u) sink[0] = (int)acc;
}

// OUR kernel's W access pattern with the decode and the MMA removed: CTA = one 16-row block, warp = chunks
// warp, warp + 8, ...; per (block, chunk) each lane reads 3 x 16 B (2 low-byte + 1 code word), L1::no_allocate.
__global__ void __launch_bounds__(256) ldg_pattern(const uint4* __restrict__ wz, int nrb, int nch, int chu, int* sink) {
  const int lane = (int)threadIdx.x & 31, warp = (int)threadIdx.x >> 5;
  const uint4* wb = wz + (size_t)blockIdx.x * nch * chu + lane;
  uint32_t x = 0;
  for (int c = warp; c < nch; c += 8) {
#pragma unroll
    for (int q = 0; q < 3; ++q) {
      const uint4 v = ldnc(wb + (size_t)c * chu + q * 32);
      x ^= v.x ^ v.y ^ v.z ^ v.w;
    }
  }
  if (x == 0x9e3779b9u) sink[0] = (int)x;
}

// best-effort LDG stream (r21b's ldg_stream): 256 threads, unroll 8, contiguous per CTA (inter = 0) or 64 KB
// blocks round-robin across CTAs (inter = 1).
__device__ __forceinline__ uint32_t seq_span(const uint4* base, long long n) {
  uint32_t x = 0;
  long long i = threadIdx.x;
  for (; i + 7 * 256 < n; i += 8 * 256) {
    uint4 v[8];
#pragma unroll
    for (int u = 0; u < 8; u++) v[u] = ldnc(base + i + u * 256);
#pragma unroll
    for (int u = 0; u < 8; u++) x ^= v[u].x ^ v[u].y ^ v[u].z ^ v[u].w;
  }
  for (; i < n; i += 256) { const uint4 v = ldnc(base + i); x ^= v.x ^ v.y ^ v.z ^ v.w; }
  return x;
}
__global__ void __launch_bounds__(256) ldg_seq(const uint4* __restrict__ wz, long long total, int blk, int inter,
                                               int* sink) {
  uint32_t x = 0;
  const long long G = gridDim.x, b = blockIdx.x;
  if (inter) {
    for (long long k = b; k * blk < total; k += G) {
      const long long lo = k * blk, hi = (k + 1) * blk < total ? (k + 1) * blk : total;
      x ^= seq_span(reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(wz) + lo), (hi - lo) >> 4);
    }
  } else {
    const long long n16 = total >> 4;
    const long long lo = n16 * b / G, hi = n16 * (b + 1) / G;
    x ^= seq_span(reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(wz) + (lo << 4)), hi - lo);
  }
  if (x == 0x9e3779b9u) sink[0] = (int)x;
}

}  // namespace bfp

static int64_t smem_max() { return (int64_t)at::cuda::getCurrentDeviceProperties()->sharedMemPerBlockOptin; }

static void tma_run(torch::Tensor wz, int64_t total, int64_t opb, int64_t S, int64_t inter, int64_t grid,
                    int64_t threads, int64_t dec, int64_t q4, torch::Tensor sink) {
  const int smem = (int)(S * opb + 64);
  auto stream = at::cuda::getCurrentCUDAStream();
  const uint4* p = reinterpret_cast<const uint4*>(wz.data_ptr());
  if (dec) {
    TORCH_CHECK(cudaFuncSetAttribute(bfp::tma_kernel<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess, "smem dec");
    bfp::tma_kernel<1><<<(unsigned)grid, (unsigned)threads, smem, stream>>>(p, total, (int)opb, (int)S, (int)inter,
                                                                          (uint32_t)q4, sink.data_ptr<int>());
  } else {
    TORCH_CHECK(cudaFuncSetAttribute(bfp::tma_kernel<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess, "smem feed");
    bfp::tma_kernel<0><<<(unsigned)grid, (unsigned)threads, smem, stream>>>(p, total, (int)opb, (int)S, (int)inter,
                                                                           (uint32_t)q4, sink.data_ptr<int>());
  }
  cudaError_t e = cudaGetLastError();
  TORCH_CHECK(e == cudaSuccess, "tma launch: ", cudaGetErrorString(e));
}

static void ldg_pattern_run(torch::Tensor wz, int64_t nrb, int64_t nch, int64_t chu, torch::Tensor sink) {
  bfp::ldg_pattern<<<(unsigned)nrb, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const uint4*>(wz.data_ptr()), (int)nrb, (int)nch, (int)chu, sink.data_ptr<int>());
  cudaError_t e = cudaGetLastError();
  TORCH_CHECK(e == cudaSuccess, "ldg_pattern launch: ", cudaGetErrorString(e));
}

static void ldg_seq_run(torch::Tensor wz, int64_t total, int64_t blk, int64_t inter, int64_t grid, torch::Tensor sink) {
  bfp::ldg_seq<<<(unsigned)grid, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const uint4*>(wz.data_ptr()), total, (int)blk, (int)inter, sink.data_ptr<int>());
  cudaError_t e = cudaGetLastError();
  TORCH_CHECK(e == cudaSuccess, "ldg_seq launch: ", cudaGetErrorString(e));
}
"""

_PYBIND = r"""
  m.def("tma_run", &tma_run);
  m.def("ldg_pattern_run", &ldg_pattern_run);
  m.def("ldg_seq_run", &ldg_seq_run);
  m.def("smem_max", &smem_max);
"""

_EXT = {}


def _build_ext():
    """Build (once) the probe's CUDA extension; cached in TMPDIR by a hash of the source + arch."""
    if "ext" in _EXT:
        return _EXT["ext"]
    import hashlib
    import tempfile

    from torch.utils.cpp_extension import load_inline

    t0 = time.time()
    major, minor = torch.cuda.get_device_capability()
    arch = f"{major}{minor}" + ("a" if major >= 9 else "")
    tag = hashlib.md5((_CUDA + arch).encode()).hexdigest()[:10]
    bdir = os.path.join(tempfile.gettempdir(), f"bf16_tma_{arch}_{tag}")
    os.makedirs(bdir, exist_ok=True)
    _EXT["ext"] = load_inline(
        name=f"bf16_tma_{arch}_{tag}", cpp_sources="",
        cuda_sources=_CUDA + "\nPYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {\n" + _PYBIND + "\n}\n",
        extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}"], build_directory=bdir,
        verbose=False)
    print(f"[probe] stream extension built in {time.time() - t0:.1f}s for sm_{arch}", flush=True)
    return _EXT["ext"]


# ================================================================ timing (judge-like)
def _capture(fn):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn()
        fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()
    return g


def _samples(g, flush, reps):
    ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(reps)]
    for a, b in ev:
        flush.sum()  # cold L2: read 256 MB (> 50 MB L2) before every replay, as the judge does
        a.record()
        g.replay()
        b.record()
    torch.cuda.synchronize()
    return sorted(a.elapsed_time(b) * 1e3 for a, b in ev)


def _median_over_rounds(graphs, flush, reps, names):
    samples = {n: [] for n in names}
    for order in (names, names[::-1]):  # interleaved: forward round, then reverse
        for n in order:
            samples[n] += _samples(graphs[n], flush, reps)
    return {n: statistics.median(v) for n, v in samples.items() if v}


def _load_mod(name, rel):
    path = os.path.join(ROOT, rel)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# ================================================================ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="2 cases, few replays: exercise every path")
    ap.add_argument("--reps", type=int, default=28, help="replays per round (2 rounds -> 2x this per variant)")
    ap.add_argument("--cases", default=None, help="layer:m,layer:m,... (default: all)")
    ap.add_argument("--no-cal", action="store_true", help="skip the 512 MB node calibration")
    ap.add_argument("--peak", type=float, default=4.8, help="reference bandwidth in TB/s for the % columns")
    args = ap.parse_args()

    reps = 3 if args.smoke else args.reps
    cases = SMOKE_CASES if args.smoke else CASES
    if args.cases:
        cases = tuple((c.split(":")[0], int(c.split(":")[1])) for c in args.cases.split(","))

    dev = torch.device("cuda")
    props = torch.cuda.get_device_properties(0)
    sms = props.multi_processor_count
    print(f"[probe] {torch.cuda.get_device_name(0)} sm_{props.major}{props.minor} sms={sms} "
          f"L2={props.L2_cache_size / 2**20:.0f}MB torch={torch.__version__} "
          f"reps={2 * reps}/variant flush={FLUSH_MB}MB", flush=True)
    if not args.smoke and props.major != 9:
        print("[probe] WARNING: not an H200 (sm_90); these timings are not judge-relevant", flush=True)

    ext = _build_ext()
    peak = args.peak * 1e12  # H200 SXM floor, the number the gap report and the board are quoted against
    print(f"[probe] percentages are of {args.peak:.2f} TB/s (--peak to change)", flush=True)
    smax = int(ext.smem_max())
    print(f"[probe] smem/block optin = {smax / 1024:.0f} KB", flush=True)

    cand = _load_mod("cand_r12_a", "dev/r12/cand_r12_a.py")
    ref = _load_mod("reference", "reference.py")
    cand._lzk_build()
    if cand._LZK is None:
        print(f"[probe] lzk BUILD FAILED: {cand._LZK_ERR}", flush=True)
        return 1

    # the judge's weight generator (reference.py: seed 5151, normal / sqrt(k), bf16; router fp32)
    ref_weights = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda")
    flush = torch.ones(FLUSH_MB * 2**20 // 4, dtype=torch.float32, device=dev)
    sink = torch.zeros(4, dtype=torch.int32, device=dev)
    tiny = torch.zeros(1, device=dev)
    empty_us = statistics.median(_samples(_capture(lambda: tiny.add_(1.0)), flush, max(8, reps)))
    print(f"[probe] empty graph = {empty_us:.2f} us (subtracted from every row, as r21b does)", flush=True)

    if not args.no_cal:
        cal = torch.ones(FLUSH_CAL_MB * 2**20 // 4, dtype=torch.float32, device=dev)
        cal_bytes = cal.numel() * 4
        names = ["Lc", "Li", "T36c", "T64c"]
        graphs = {}
        for nm in names:
            body = dict((s[0], s[2]) for s in STREAMS)[nm]
            if body == "seq":
                fn = lambda: ext.ldg_seq_run(cal, cal_bytes, 0, 0, 4 * sms, sink)
            elif body == "seq64":
                fn = lambda: ext.ldg_seq_run(cal, cal_bytes, 65536, 1, 4 * sms, sink)
            else:
                opb, S, inter, thr = body
                while S > 1 and S * opb + 64 > smax:
                    S -= 1
                fn = lambda: ext.tma_run(cal, cal_bytes, opb, S, inter, sms, thr, 0, 0, sink)
            graphs[nm] = _capture(fn)
        med = _median_over_rounds(graphs, flush, reps, names)
        print("[cal] 512MB fresh buffer " + " ".join(
            f"{n}={med[n] - empty_us:.1f}us({cal_bytes / ((med[n] - empty_us) * 1e-6) / 1e12:.2f}TB/s)"
            for n in names), flush=True)
        del graphs, cal, med
        torch.cuda.empty_cache()

    summary = []
    for layer, m in cases:
        n = ref.out_features(layer, m)
        w = ref_weights[layer][:n].contiguous()
        enc, why = cand._lzk_encode(w)
        if enc is None:
            print(f"[case] {layer} m={m}: does not compress ({why}) - skipped", flush=True)
            continue
        nbytes = enc["wz"].numel() * 4
        nrb, nch = n // 16, w.shape[1] // 64
        bucket = next(b for b in cand.M_BUCKETS if m <= b)
        entry = cand.LZK_TABLE.get((layer, bucket))
        data = ref.generate_input(m, layer, seed=1000 + m, device="cuda")

        # (a) the board kernel for this shape, with the judge's own correctness check
        a_us, a_name, a_msg = None, None, ""
        if entry is None or entry[0] != "lzk":
            a_msg = f"no lzk row for ({layer}, {bucket}) -> {entry}; (a) n/a"
        else:
            cfg = entry[1]
            a_name = cand._lzk_fmt(entry)
            try:
                out = cand._lzk_run(cfg, data["x"], enc, n)
                ok, a_msg = ref.check_implementation(data, out, ref_weights)
                pack_ok = cand._lzk_verify(w, enc)
                a_msg = f"ref={'PASS' if ok else 'FAIL'} ({a_msg}); pack={pack_ok or 'bit-exact'}"
                g = _capture(lambda: cand._lzk_run(cfg, data["x"], enc, n))
                a_us = statistics.median(_samples(g, flush, reps))
                del g
            except Exception as e:  # noqa: BLE001
                a_us, a_msg = None, f"FAILED {type(e).__name__}: {str(e)[:200]}"

        # (b)-(d) streams over exactly these packed bytes
        graphs, names = {}, []
        for nm, kind, body in STREAMS:
            try:
                if kind == "ldg":
                    if body == "pattern":
                        fn = lambda: ext.ldg_pattern_run(enc["wz"], nrb, nch, 96, sink)
                    elif body == "seq":
                        fn = lambda: ext.ldg_seq_run(enc["wz"], nbytes, 0, 0, 4 * sms, sink)
                    else:
                        fn = lambda: ext.ldg_seq_run(enc["wz"], nbytes, 65536, 1, 4 * sms, sink)
                else:
                    opb, S, inter, thr = body
                    while S > 1 and S * opb + 64 > smax:
                        S -= 1
                    if kind == "dec":
                        fn = lambda: ext.tma_run(enc["wz"], nbytes, opb, S, inter, sms, thr, 1, enc["q4"], sink)
                    else:
                        fn = lambda: ext.tma_run(enc["wz"], nbytes, opb, S, inter, sms, thr, 0, 0, sink)
                graphs[nm] = _capture(fn)
                names.append(nm)
            except Exception as e:  # noqa: BLE001
                print(f"[case] {layer} m={m} {nm} unavailable: {type(e).__name__}: {str(e)[:160]}", flush=True)
                torch.cuda.synchronize()
        med = _median_over_rounds(graphs, flush, reps, names)
        del graphs

        def tbs(us):
            return nbytes / ((us - empty_us) * 1e-6) / 1e12

        def pc(us):
            return 100 * nbytes / ((us - empty_us) * 1e-6) / peak

        print(f"\n[case] {layer} m={m} n={n} k={w.shape[1]} packed={nbytes / 1e6:.1f}MB "
              f"records={nrb * nch} lzk_row={a_name}", flush=True)
        if a_us is not None:
            print(f"  a   {a_name:<24} {a_us:7.2f}us net={a_us - empty_us:6.2f} {tbs(a_us):5.2f} TB/s "
                  f"({100 * nbytes / ((a_us - empty_us) * 1e-6) / peak:3.0f}% of {args.peak:.1f})  [{a_msg}]", flush=True)
        else:
            print(f"  a   {'n/a':<24} {'':7} {'':28}  [{a_msg}]", flush=True)
        desc = dict((s[0], s[2]) for s in STREAMS)
        for nm in names:
            d = desc[nm]
            d = f"{d[0]}K S{d[1]} {'i' if d[2] else 'c'} {d[3]}thr" if isinstance(d, tuple) else d
            print(f"  {nm:<4} {d:<24} {med[nm]:7.2f}us net={med[nm] - empty_us:6.2f} {tbs(med[nm]):5.2f} TB/s "
                  f"({pc(med[nm]):3.0f}% of {args.peak:.1f})", flush=True)

        feed = [k for k in names if k.startswith("T")]
        dec = [k for k in names if k.startswith("d")]
        ldg = [k for k in names if k.startswith("L")]
        bc = min(feed, key=lambda k: med[k]) if feed else None
        bd = min(dec, key=lambda k: med[k]) if dec else None
        bl = min(ldg, key=lambda k: med[k]) if ldg else None
        summary.append((layer, m, nbytes, a_us, bl, med.get(bl), bc, med.get(bc), bd, med.get(bd)))

    print("\n[bf16tma] layer m packedMB a_us b(best LDG) c(best TMA feed) d(TMA+decode) ; ratio = variant/a, keep = c/d",
          flush=True)
    for layer, m, nbytes, a_us, bl, bl_us, bc, bc_us, bd, bd_us in summary:
        def f(nm, us):
            return f"{nm}/{us:.2f}us({us / a_us:.2f})" if (us is not None and a_us) else f"{nm}/n/a"
        keep = (f"keep={bc_us / bd_us:.2f}" if (bc_us and bd_us) else "keep=n/a")
        print(f"[bf16tma] {layer:<9} m={m:<3} {nbytes / 1e6:6.1f} "
              f"a={('%.2f' % a_us) if a_us else 'n/a':>6} "
              f"b={f(bl, bl_us)} c={f(bc, bc_us)} d={f(bd, bd_us)} {keep}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
