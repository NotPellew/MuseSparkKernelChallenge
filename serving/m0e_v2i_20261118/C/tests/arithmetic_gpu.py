"""Execute both production WGS epilogues on SM120. Check B2’s grouped reduction against A’s split-K order.

Uses real-length BF16 row products with losslessly representable NVFP4 values.
Real SM90 WGMMA accumulator behavior and speed are measured by the H200 batch.
"""
import argparse
import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pins import PKG, REPO

sys.path.insert(0, str(REPO / "serving/m0e_v2g_20261116/tests"))
from regroup_cpu import load_runner


def build_epilogue(tree):
    cs = tree / PKG / "csrc"
    pipeline = (cs / "wgs_pipeline.cuh").read_text()
    common = (cs / "wgs_common.cuh").read_text()
    stores = common[common.index("__device__ __forceinline__ void st_keep_bf16"):common.index("constexpr int HD")]
    first = pipeline[pipeline.index("__device__ __forceinline__ float stock_first_round"):pipeline.index("// Fixed-order")]
    grouped = (cs / "wgs_grouped.cu").read_text()
    sched = grouped[grouped.index("__device__ __forceinline__ int grouped_stage_owner"):grouped.index("template <bool PB>")]
    fold = pipeline[pipeline.index("__device__ __forceinline__ float grouped_fold"):pipeline.index("// one segment (stages")]
    det = pipeline[pipeline.index("__device__ __forceinline__ float det_add"):pipeline.index("// k16 steps per wgmma")]
    phase_constants = ["WGS_CA[8]", "WGS_CB[8]", "WGS_UNIT_COST_A"]
    constants = "\n".join(next(line for line in pipeline.splitlines() if line.startswith("constexpr int " + name))
                          for name in phase_constants)
    store_code = pipeline[pipeline.index("    if constexpr (GROUPED) {\n      if (!(first_piece"):
                          pipeline.index("    wgs_epi_tile<PB>(p, S, j, r16, nt, d[nt]);",
                                         pipeline.index("    if constexpr (GROUPED) {\n      if (!(first_piece"))]
    epi = pipeline[pipeline.index("template <bool PB>\n__device__ __forceinline__ void wgs_epi_tile"):
                   pipeline.index("template <bool PB>\n__device__ __forceinline__ void wgs_flush")]
    root = Path(os.environ["DEV_JOB_SCRATCH"])
    src, lib = root / "b_epi_test.cu", root / "b_epi_test.so"
    # Match the public WGS fragment map. Supply the FP32 GEMM results from a
    # separate reference reduction, then execute the unmodified epilogue.
    src.write_text("""#include <cuda_runtime.h>
#include <cuda_bf16.h>
constexpr int HD = 4096;
constexpr float TWO62 = 0x1p62f;
struct Params {
    const float *gsA, *gsB;
    const __nv_bfloat16 *normw;
    __nv_bfloat16 *xB;
    float *ybuf;
};
struct Smem { int jC[1], jS[1], jE[1], jrow[1]; };
""" + stores + first + epi + constants + "\nconstexpr int MMAX=384, FT_T=64, NT=512;\n" + sched + det + fold + """
// GPU schedule and scalar FP32 fragment model. The BF16-pair dot products of
// each k16 instruction come from an independent FP64 matrix product.
__global__ void modeled_kernel(const double* fragments, const int* native_unit, float* result,
                               int width, int units, int jobs, int job, int grid, int planted) {
    int i=blockIdx.x*blockDim.x+threadIdx.x, size=64*width;
    if (i>=size) return;
    unsigned cuts = 1;
    if (planted) cuts |= (1u<<4)|(1u<<10);
    else {
        int old = -1;
        for (int stage=0;stage<16;++stage) {
            int owner=grouped_stage_owner(jobs,job,native_unit[i%width],units,grid,stage);
            if (owner!=old) cuts |= 1u<<stage;
            old=owner;
        }
    }
    float merged=0.f;
    for (unsigned remaining=cuts;remaining;) {
        bool first_piece=remaining==cuts;
        int k0=grouped_piece_start(cuts,remaining), k1=grouped_piece_end(cuts,k0);
        remaining &= ~(1u<<k0);
        float d=0.f;
        for(int frag=k0*16;frag<k1*16;++frag) {
            double v = fragments[frag*size+i] * 0x1p-62;
            d = __double2float_rn(__dadd_rn(double(d),v));
        }
        merged = first_piece && !remaining ? d : grouped_fold(merged,d,first_piece);
    }
    result[i] = merged * 0x1p62f;
}
extern "C" int model(const double* fragments, const int* native_unit,float* result,int width,
                     int units,int jobs,int job,int grid,int planted,cudaStream_t stream) {
    modeled_kernel<<<(64*width+127)/128,128,0,stream>>>(fragments,native_unit,result,width,units,jobs,job,grid,planted);
    return int(cudaGetLastError());
}
// Execute the exact grouped partial load/fold/store block from wgs_seg, with
// 512 consumer lanes, all 8 n-tiles and four accumulator registers per lane.
template<bool GROUPED>
__global__ void fragment_store(const float* values, float* result, unsigned cuts) {
    extern __shared__ __align__(16) float partial[];
    int tid=threadIdx.x;
    for(unsigned remaining=cuts;remaining;) {
        bool first_piece=remaining==cuts;
        int k0=grouped_piece_start(cuts,remaining);
        remaining &= ~(1u<<k0);
        bool final_piece=remaining==0;
        float d[8][4];
        for(int nt=0;nt<8;++nt) for(int z=0;z<4;++z)
            d[nt][z]=values[(k0*8*512+nt*512+tid)*4+z];
        for(int nt=0;nt<8;++nt) {
""" + store_code + """
            for(int z=0;z<4;++z) result[(nt*512+tid)*4+z]=d[nt][z];
        }
    }
}
extern "C" int store(const float* values,float* result,float* partial,unsigned cuts,cudaStream_t stream) {
    cudaError_t rc = cudaFuncSetAttribute(fragment_store<true>,cudaFuncAttributeMaxDynamicSharedMemorySize,65536);
    if (rc != cudaSuccess) return int(rc);
    fragment_store<true><<<1,512,65536,stream>>>(values,result,cuts);
    return int(cudaGetLastError());
}

template<bool PB>
__global__ void invoke(Params p, const float* bank_acc, int expert, int tile) {
    const int r16 = blockIdx.x;
    const int nt = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int base = r16 * 16 + lane / 4;
    const int tok = nt * 8 + 2 * (lane % 4);
    const int cols = PB ? HD : 2 * HD;
    float f[4];
    for (int i = 0; i < 4; ++i) f[i] = bank_acc[(tok + (i % 2)) * cols + base + 8 * (i / 2)] * 0x1p-62f;
    Smem s{{64}, {tile * 64}, {expert}, {tile * 64}};
    wgs_epi_tile<PB>(p, s, 0, r16, nt, f);
}
extern "C" int run(int down, int expert, int tile, const float* raw, const float* scales,
                   const __nv_bfloat16* norm, void* out, cudaStream_t stream) {
    Params p{scales, scales, norm, reinterpret_cast<__nv_bfloat16*>(out), reinterpret_cast<float*>(out)};
    if (down) invoke<true><<<256, 256, 0, stream>>>(p, raw, expert, tile);
    else invoke<false><<<512, 256, 0, stream>>>(p, raw, expert, tile);
    return static_cast<int>(cudaGetLastError());
}
""")
    assert int(next(t for t in Path("/proc/meminfo").read_text().splitlines()
                    if t.startswith("MemAvailable:")).split()[1]) >= 10 * 1024**2
    assert os.environ["MAX_JOBS"] == "1"
    subprocess.run(["/usr/local/cuda/bin/nvcc", "-O3", "-arch=sm_120", "--shared",
                    "-Xcompiler=-fPIC", "-o", str(lib), str(src)], check=True)
    library = ctypes.CDLL(str(lib))
    func = library.run
    func.argtypes = [ctypes.c_int] * 3 + [ctypes.c_void_p] * 5
    func.restype = ctypes.c_int
    model = library.model
    model.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 6 + [ctypes.c_void_p]
    model.restype = ctypes.c_int
    store = library.store
    store.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_uint,ctypes.c_void_p]
    store.restype = ctypes.c_int
    return func, model, store


def full_launch_splits(down, packing):
    # A's wgs_prefix/wgs_range formulas with six full 64-row jobs, 132 SMs.
    # Every job's 256-channel units have the same pattern at this size.
    units, stage_cost, unit_cost = (16, 174, 70) if down else (32, 207, 80)
    per_unit = 16 * stage_cost + unit_cost
    boundaries = []
    for cta in range(1, 132):
        unit, rem = divmod(6 * units * per_unit * cta // 132, per_unit)
        boundaries.append(16 * unit + max(0, min(15, (rem - unit_cost) // stage_cost)))
    patterns = [tuple(s % 16 for s in boundaries if unit * 16 < s < (unit + 1) * 16)
                for unit in range(6 * units)]
    assert all(patterns[:units] == patterns[j*units:(j+1)*units] for j in range(6))
    assert max(map(len, patterns)) <= 2
    plan = torch.zeros(256 * units, 16, dtype=torch.bool)
    for unit, cuts in enumerate(patterns[:units]):
        for cut in cuts:
            plan[unit*256:(unit+1)*256, cut] = True
    if not down:
        plan = plan.index_select(0, packing._gate_up_order(torch.device("cpu")).argsort())
    return plan.cuda().contiguous()


def fp32_products(x, weights, order, cuts, model, unit, units, production_split):
    # Approximate both parent and candidate FP32 reduction orders. Each k16
    # dot uses the exact double product of 16 BF16 pairs. Running sums round
    # to FP32. Boundaries split at 256-K stages; no device claim for this model.
    u = x.reshape(64, 16, 256).index_select(-1, order).reshape(64, 4096).double()
    v = weights.reshape(-1, 16, 256).index_select(-1, order).reshape(-1, 4096).double()
    oracle = u @ v.T
    full = torch.zeros_like(oracle, dtype=torch.float32)
    fragments = torch.empty((256, *full.shape), dtype=torch.float64, device=x.device)
    first, middle, last = (torch.zeros_like(full) for _ in range(3))
    started = torch.zeros((weights.shape[0],), dtype=torch.bool, device=x.device)
    for k in range(0, 4096, 16):
        frag = u[:, k:k+16] @ v[:, k:k+16].T
        fragments[k//16].copy_(frag)
        if k and k % 256 == 0:
            cut = cuts[:, k // 256]
            first = torch.where(cut & ~started, last, first)
            middle = torch.where(cut & started, last, middle)
            last = torch.where(cut, 0., last)
            started |= cut
        last = (last + frag).float()
    # Parent's fixed merger sums first + last before middle.
    status = model(fragments.data_ptr(), unit.data_ptr(), full.data_ptr(), weights.shape[0],
                   units, 6, 0, 132, int(not production_split), torch.cuda.current_stream().cuda_stream)
    assert status == 0
    return full, (first + last) + middle, oracle


def projected(x, channels, order, plan, model, physical_unit, production_split):
    vals = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6],
                        device="cuda", dtype=torch.float32)
    outputs = [[], [], []]
    for offset in range(0, channels, 128):
        # Positive normal E4M3 scales across real exponent bins; these and
        # their products with E2M1 codes are exactly representable in BF16.
        scale = torch.randint(8, 120, (128, 256), dtype=torch.uint8, device="cuda").view(torch.float8_e4m3fn).float()
        codes = torch.randint(16, (128, 4096), device="cuda")
        w = (vals[codes].view(128, 256, 16) * scale[:, :, None]).view(128, 4096).bfloat16()
        for bucket, part in zip(outputs, fp32_products(x, w, order, plan[offset:offset+128],model,physical_unit[offset:offset+128],
                                                     channels//256, production_split)):
            bucket.append(part)
    return [torch.cat(part, 1) for part in outputs]


def first(v):
    return torch.where(v.abs() < 2**-7, (v * 16384).round() / 16384, v.bfloat16().double())


def run_case(func, model, down, x, packing, production_split):
    perm = packing._kperm_src().cuda()
    channels = 4096 if down else 8192
    if production_split:
        plan = full_launch_splits(down, packing)
    else:
        plan = torch.zeros(channels, 16, dtype=torch.bool, device=x.device)
        plan[:, [4, 10]] = True
    if down:
        native_unit = torch.arange(channels, device=x.device, dtype=torch.int32) // 256
    else:
        native_unit = (packing._gate_up_order(x.device).argsort() // 256).int()
    candidate, ancestor, exact = projected(x, channels, perm, plan, model, native_unit, production_split)
    assert torch.equal(candidate.view(torch.int32), ancestor.view(torch.int32)), (
        "B2 raw modeled accumulator differs from A", int((candidate != ancestor).sum()))
    norm = (torch.randn(4096, device="cuda") * .12).bfloat16()
    gs = (torch.arange(32, device="cuda", dtype=torch.float32) + 16) * (2**-16)
    expert, tile = 13, 1
    gain = (1 + norm.float()).bfloat16().double()
    def run(acc):
        if not down:
            acc = acc.index_select(1, packing._gate_up_order(x.device))
        dtype = torch.float32 if down else torch.bfloat16
        buf = torch.full((3, 64, 4096), float("nan"), device="cuda", dtype=dtype)
        status = func(int(down), expert, tile, acc.contiguous().data_ptr(), gs.data_ptr(),
                      norm.data_ptr(), buf.data_ptr(), torch.cuda.current_stream().cuda_stream)
        assert status == 0, status
        assert torch.isnan(buf[[0, 2]]).all() and torch.isfinite(buf[1]).all()
        if down:
            return buf[1].double()
        # Undo the packed 8-row x 8-column core layout, then undo the K
        # permutation of the next projection, independently from its writer.
        y = buf[1].view(16, 8, 32, 8, 8).permute(1, 3, 0, 2, 4).contiguous().view(64, 16, 256)
        return y.index_select(-1, perm.argsort()).reshape(64, 4096).double()
    a, b = run(ancestor), run(candidate)
    scaled = first(exact) * gs[expert].double()
    if down:
        target = exact * gs[expert].double() * gain
        qa, qb = (v / gain for v in (a, b))
        ideal_rounded = scaled.bfloat16().double() * gain
    else:
        g, u = scaled.bfloat16().double().chunk(2, dim=1)
        target = g.sigmoid() * g * u
        qa, qb = a, b
        ideal_rounded = target.bfloat16().double()
    diff = qa != qb
    def ordered(t):
        raw = t.bfloat16().view(torch.int16).int()
        return torch.where(raw < 0, -32768 - raw, raw)
    # Compare the real epilogue output directly to the separately indexed
    # FP64 activation program, starting at the same raw accumulator. A shared
    # store/column-map error cannot pass merely by giving A and B the same error.
    from_same_acc = (first(candidate.double()) * gs[expert].double()).bfloat16().double()
    if down:
        assert torch.equal(b, from_same_acc * gain)
        exact_epi_ulp = 0
    else:
        denom, up = from_same_acc.chunk(2, 1)
        expected_epi = (denom.sigmoid() * denom * up).bfloat16().double()
        exact_epi_ulp = int((ordered(b) - ordered(expected_epi)).abs().max())
        assert exact_epi_ulp <= 1, ("gate/up epilogue mapping", exact_epi_ulp)
    ulp = (ordered(qa) - ordered(qb)).abs()
    large = (target.abs() >= 1e-3 * target.square().mean(1, keepdim=True).sqrt())
    bad_ulp = int(((ulp > 1) & large).sum())
    err_a = float(torch.linalg.vector_norm(a - target))
    err_b = float(torch.linalg.vector_norm(b - target))
    result = dict(phase="down" if down else "gate/up", elements=qa.numel(),
                  fraction_different=float(diff.double().mean()), over_one_ulp=bad_ulp,
                  epilogue_vs_same_acc_max_ulp=exact_epi_ulp,
                  fp64_error_ratio=err_b / max(err_a, 1e-30),
                  oracle_rounded_mismatches=int((b != ideal_rounded).sum()))
    # The inherited T3 comparison is on the linear projection. Distinguish
    # the first rounding and the post-scale BF16 result from the nonlinear
    # output before deciding which stage amplified any error.
    def linear_metrics(av, bv, ref):
        mask = ref.abs() >= 1e-3 * ref.square().mean(1, keepdim=True).sqrt()
        step = (ordered(av) - ordered(bv)).abs()
        norm_a = torch.linalg.vector_norm(av.double() - ref).item()
        norm_b = torch.linalg.vector_norm(bv.double() - ref).item()
        return dict(over_one_ulp=int(((step > 1) & mask).sum()), max_ulp=int(step[mask].max()),
                    fraction_different=float((av != bv).double().mean()),
                    fp64_error_ratio=norm_b / max(norm_a, 1e-30))
    result["linear_first_round"] = linear_metrics(first(ancestor.double()), first(candidate.double()), exact)
    result["linear_scaled_bf16"] = linear_metrics(
        (first(ancestor.double()) * gs[expert]).bfloat16(), (first(candidate.double()) * gs[expert]).bfloat16(),
        exact * gs[expert].double())
    if bad_ulp and not down:
        rr, cc = ((ulp > 1) & large).nonzero()[0].tolist()
        def stages(raw):
            gateup = (first(raw.double()) * gs[expert].double()).bfloat16().double()
            return dict(gate=float(gateup[rr, cc]), up=float(gateup[rr, 4096+cc]))
        result["amplified_case"] = dict(token=rr, channel=cc, A=stages(ancestor), B=stages(candidate),
                                        after_A=float(qa[rr, cc]), after_B=float(qb[rr, cc]), ulps=int(ulp[rr, cc]))
    result["nonlinear_max_ulp"] = int(ulp[large].max())
    result["passes_original_gate"] = err_b <= 1.25 * err_a and result["fraction_different"] <= .01 and bad_ulp == 0
    print(result, flush=True)
    # For the down phase the input is the actual preceding BF16 SwiGLU.
    return result, (b.bfloat16() if not down else None)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("tree", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--production-split", action="store_true",
                    help="also diagnose the actual 132-SM 384-padded-row full-launch partitions")
    args = ap.parse_args()
    r, _ = load_runner(args.tree)
    from sglang.srt.layers.moe.muse_spark_wgs import packing
    func, model, store = build_epilogue(args.tree)
    # Independently provide first, last and ascending middle partials. Losing
    # a low term between two large opposite operands exposes the fold order.
    z = torch.arange(8 * 512 * 4, dtype=torch.float32, device="cuda")
    vals = torch.stack([torch.sin(z + k).float() for k in range(16)])
    vals[0] = 2.**30
    vals[15] = -2.**30
    scratch = torch.empty_like(z)
    for starts in ((0,), (0,3), (0,3,7,15), tuple(range(16))):
        got = torch.full_like(z, float("nan"))
        status = store(vals.data_ptr(), got.data_ptr(), scratch.data_ptr(), sum(1 << j for j in starts),
                       torch.cuda.current_stream().cuda_stream)
        assert status == 0
        want = vals[0].clone()
        if len(starts)>1:
            want = want + vals[starts[-1]]
            for j in starts[1:-1]:
                want = want + vals[j]
        assert torch.equal(got.view(torch.int32), want.view(torch.int32)), ("fragment store", starts)

    torch.manual_seed(1969)
    x = torch.randn(64, 4096, dtype=torch.bfloat16, device="cuda")
    gu, a = run_case(func, model, False, x, packing, args.production_split)
    down, _ = run_case(func, model, True, a, packing, args.production_split)
    args.out.write_text(json.dumps({"device": torch.cuda.get_device_name(), "gate_up": gu, "down": down,
                                   "split": "A 384 rows, 132 SMs" if args.production_split else "planted 3-way split",
                                   "scope": "production cut, fold, partial stores and epilogues; modeled FP32 k16 fragments"}, indent=2) + "\n")
    # Preserve every original bound and the failing process status. Emit both
    # phases before returning so the retained evidence covers the down step.
    assert gu["passes_original_gate"] and down["passes_original_gate"], "B_ARITHMETIC_FAIL (see per-phase diagnostics)"
    print("B_ARITHMETIC_PASS")
