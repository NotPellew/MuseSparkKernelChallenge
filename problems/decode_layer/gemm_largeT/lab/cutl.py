"""CUTLASS 3.x (4.5.0, from the judge image's flashinfer tree; BSD-3-Clause, Copyright (c) 2017-2025 NVIDIA CORPORATION &
AFFILIATES) sm90 TMA warp-specialized GEMM variants for out[T, N] = x[T, K] @ W[N, K]^T, as a torch extension.

Each variant is one instantiation of cutlass::gemm::kernel::GemmUniversal built with the sm90 collective builders.
  swap = 1: A = W [N, K] (GEMM M = weight rows), B = x [T, K] (GEMM N = tokens), D = out^T column-major.
  swap = 0: A = x, B = W, D = out row-major.
Runtime knobs (no recompile): decomposition (0 heuristic, 1 data-parallel, 2 split-K, 3 stream-K), splits, raster
(0 heuristic, 1 along M, 2 along N), max swizzle, SM count, reduction (0 deterministic, 1 nondeterministic).
"""
import os

# (id, swap, tile M, tile N, tile K, cluster M, cluster N, schedule) ; schedule: coop (stream-K capable) / pp (pingpong)
VARIANTS = [
    (0, 1, 128, 256, 64, 1, 1, "coop"),
    (1, 1, 128, 256, 64, 2, 1, "coop"),
    (2, 1, 128, 128, 64, 1, 1, "coop"),
    (3, 1, 128, 128, 64, 2, 1, "coop"),
    (4, 1, 256, 128, 64, 1, 1, "coop"),
    (5, 1, 128, 256, 64, 4, 1, "coop"),
    (6, 1, 64, 256, 64, 2, 1, "pp"),
    (7, 1, 64, 128, 64, 2, 1, "pp"),
    (8, 0, 128, 256, 64, 2, 1, "coop"),
    (9, 0, 128, 128, 64, 2, 1, "coop"),
    (10, 1, 128, 128, 64, 1, 2, "coop"),
    (11, 1, 128, 128, 64, 2, 1, "pp"),
    (12, 1, 256, 128, 64, 1, 2, "coop"),
    (13, 1, 64, 256, 64, 1, 1, "pp"),
]
DTYPES = {"f32": "float", "bf16": "cutlass::bfloat16_t"}

HEAD = r'''
#include <cuda_runtime.h>
#include "cutlass/cutlass.h"
#include "cute/tensor.hpp"
#include "cutlass/numeric_types.h"
#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/gemm/kernel/tile_scheduler.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/util/packed_stride.hpp"
using namespace cute;

struct RunOpts { int decomp, splits, raster, swizzle, sms, reduction; };

template <int Swap, int TM, int TN, int TK, int CM, int CN, bool Coop, class ElementD>
struct GltGemm {
  using EA = cutlass::bfloat16_t;
  using LayoutA = cutlass::layout::RowMajor;      // A [M, K], K contiguous
  using LayoutB = cutlass::layout::ColumnMajor;   // B [N, K], K contiguous
  using LayoutD = std::conditional_t<Swap == 1, cutlass::layout::ColumnMajor, cutlass::layout::RowMajor>;
  static constexpr int AlignD = 16 / sizeof(ElementD);
  using TileShape = Shape<Int<TM>, Int<TN>, Int<TK>>;
  using ClusterShape = Shape<Int<CM>, Int<CN>, _1>;
  using KSched = std::conditional_t<Coop, cutlass::gemm::KernelTmaWarpSpecializedCooperative,
                                    cutlass::gemm::KernelTmaWarpSpecializedPingpong>;
  using ESched = std::conditional_t<Coop, cutlass::epilogue::TmaWarpSpecializedCooperative,
                                    cutlass::epilogue::TmaWarpSpecialized>;
  using TSched = std::conditional_t<Coop, cutlass::gemm::StreamKScheduler, cutlass::gemm::PersistentScheduler>;
  using CollectiveEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
      cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp, TileShape, ClusterShape,
      cutlass::epilogue::collective::EpilogueTileAuto, float, float,
      void, LayoutD, AlignD, ElementD, LayoutD, AlignD, ESched>::CollectiveOp;
  using CollectiveMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
      cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp, EA, LayoutA, 8, EA, LayoutB, 8, float,
      TileShape, ClusterShape,
      cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(sizeof(typename CollectiveEpilogue::SharedStorage))>,
      KSched>::CollectiveOp;
  using Kernel = cutlass::gemm::kernel::GemmUniversal<Shape<int, int, int, int>, CollectiveMainloop, CollectiveEpilogue, TSched>;
  using Gemm = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;

  static typename Gemm::Arguments args(const void* x, const void* w, void* out, int T, int N, int K, RunOpts o) {
    int M = Swap ? N : T, NN = Swap ? T : N;
    const EA* pa = reinterpret_cast<const EA*>(Swap ? w : x);
    const EA* pb = reinterpret_cast<const EA*>(Swap ? x : w);
    auto sa = cutlass::make_cute_packed_stride(typename Kernel::StrideA{}, cute::make_shape(M, K, 1));
    auto sb = cutlass::make_cute_packed_stride(typename Kernel::StrideB{}, cute::make_shape(NN, K, 1));
    auto sd = cutlass::make_cute_packed_stride(typename Kernel::StrideD{}, cute::make_shape(M, NN, 1));
    cutlass::KernelHardwareInfo hw;
    hw.device_id = 0;
    hw.sm_count = o.sms;
    typename Gemm::Arguments a{cutlass::gemm::GemmUniversalMode::kGemm, {M, NN, K, 1},
                               {pa, sa, pb, sb},
                               {{}, nullptr, sd, reinterpret_cast<ElementD*>(out), sd}, hw};
    a.epilogue.thread.alpha = 1.0f;
    a.epilogue.thread.beta = 0.0f;
    if constexpr (Coop) {
      using TS = typename Kernel::TileScheduler;
      using DM = typename TS::DecompositionMode;
      using RM = typename TS::ReductionMode;
      using RO = typename TS::RasterOrderOptions;
      a.scheduler.splits = o.splits;
      a.scheduler.max_swizzle_size = o.swizzle;
      a.scheduler.raster_order = o.raster == 1 ? RO::AlongM : (o.raster == 2 ? RO::AlongN : RO::Heuristic);
      a.scheduler.reduction_mode = o.reduction ? RM::Nondeterministic : RM::Deterministic;
      a.scheduler.decomposition_mode = o.decomp == 1 ? DM::DataParallel : o.decomp == 2 ? DM::SplitK :
                                       o.decomp == 3 ? DM::StreamK : DM::Heuristic;
    } else {
      using RO = typename Kernel::TileScheduler::RasterOrderOptions;
      a.scheduler.max_swizzle_size = o.swizzle;
      a.scheduler.raster_order = o.raster == 1 ? RO::AlongM : (o.raster == 2 ? RO::AlongN : RO::Heuristic);
    }
    return a;
  }
  static int64_t ws(int T, int N, int K, RunOpts o) {
    auto a = args(nullptr, nullptr, nullptr, T, N, K, o);
    return (int64_t)Gemm::get_workspace_size(a);
  }
  static int run(const void* x, const void* w, void* out, int T, int N, int K, RunOpts o, void* ws, cudaStream_t s) {
    auto a = args(x, w, out, T, N, K, o);
    Gemm g;
    if (g.can_implement(a) != cutlass::Status::kSuccess) return 1;
    if (g.initialize(a, ws, s) != cutlass::Status::kSuccess) return 2;
    if (g.run(s) != cutlass::Status::kSuccess) return 3;
    return 0;
  }
};
'''


def variant_src(v, dts=None):
    vid, swap, tm, tn, tk, cm, cn, sch = v
    coop = "true" if sch == "coop" else "false"
    out = [HEAD]
    for dn, dt in DTYPES.items():
        if dts is not None and dn not in dts:
            continue
        g = f"GltGemm<{swap}, {tm}, {tn}, {tk}, {cm}, {cn}, {coop}, {dt}>"
        out.append(f'''
int64_t glt_ws_{vid}_{dn}(int T, int N, int K, RunOpts o) {{ return {g}::ws(T, N, K, o); }}
int glt_run_{vid}_{dn}(const void* x, const void* w, void* out, int T, int N, int K, RunOpts o, void* ws, cudaStream_t s) {{
  return {g}::run(x, w, out, T, N, K, o, ws, s);
}}''')
    return "\n".join(out)


def binding_src(vs=None, need=None):
    decl, ws_case, run_case = [], [], []
    for v in (vs or VARIANTS):
        vid = v[0]
        for dn in DTYPES:
            if need is not None and dn not in need[vid]:
                continue
            decl.append(f"int64_t glt_ws_{vid}_{dn}(int, int, int, RunOpts);")
            decl.append(f"int glt_run_{vid}_{dn}(const void*, const void*, void*, int, int, int, RunOpts, void*, cudaStream_t);")
            f32 = "true" if dn == "f32" else "false"
            ws_case.append(f"  if (vid == {vid} && f32 == {f32}) return glt_ws_{vid}_{dn}(T, N, K, o);")
            run_case.append(f"  if (vid == {vid} && f32 == {f32}) return glt_run_{vid}_{dn}(x.data_ptr(), w.data_ptr(), "
                            f"out.data_ptr(), T, N, K, o, ws.numel() ? ws.data_ptr() : nullptr, s);")
    return (r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
struct RunOpts { int decomp, splits, raster, swizzle, sms, reduction; };
''' + "\n".join(decl) + r'''
int64_t glt_ws(int vid, bool f32, int T, int N, int K, int decomp, int splits, int raster, int swizzle, int sms, int red) {
  RunOpts o{decomp, splits, raster, swizzle, sms, red};
''' + "\n".join(ws_case) + r'''
  return -1;
}
int glt_run(int vid, torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor ws,
            int decomp, int splits, int raster, int swizzle, int sms, int red) {
  RunOpts o{decomp, splits, raster, swizzle, sms, red};
  int T = x.size(0), K = x.size(1), N = w.size(0);
  bool f32 = out.scalar_type() == at::kFloat;
  cudaStream_t s = at::cuda::getCurrentCUDAStream();
''' + "\n".join(run_case) + r'''
  return -1;
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("ws", &glt_ws); m.def("run", &glt_run); }
''')


def cutlass_inc():
    try:
        import flashinfer
        root = os.path.join(os.path.dirname(flashinfer.__file__), "data", "cutlass")
    except Exception:  # noqa: BLE001
        root = "/opt/sglang/lib/python3.12/site-packages/flashinfer/data/cutlass"
    return [os.path.join(root, "include"), os.path.join(root, "tools", "util", "include")]


def build(name="glt_cutl_lab_v1", variants=None):
    """Like load_inline, but one .cu per variant (parallel nvcc under ninja / MAX_JOBS); sources live in the build dir."""
    from torch.utils.cpp_extension import _get_build_directory, load
    vs = variants or VARIANTS
    d = _get_build_directory(name, False)
    os.makedirs(d, exist_ok=True)
    files = [("main.cpp", binding_src(vs))] + [(f"v{v[0]}.cu", variant_src(v)) for v in vs]
    paths = []
    for fn, txt in files:
        p = os.path.join(d, fn)
        if not os.path.exists(p) or open(p).read() != txt:
            with open(p, "w") as f:
                f.write(txt)
        paths.append(p)
    return load(
        name=name, sources=paths, extra_include_paths=cutlass_inc(),
        extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--expt-relaxed-constexpr",
                           "-DNDEBUG", "-DCUTLASS_ENABLE_TENSOR_CORE_MMA=1", "-Xcompiler=-fno-strict-aliasing"],
        extra_cflags=["-O3"], verbose=bool(os.environ.get("GLT_VERBOSE")))


if __name__ == "__main__":
    import sys
    import time
    t0 = time.time()
    build()
    print(f"CUTL BUILD OK {time.time() - t0:.0f}s", flush=True)
