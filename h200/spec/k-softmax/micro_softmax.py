#!/usr/bin/env python3
"""K-01 (narrowed) / K-17 -- exp throughput on the H200: ex2.approx.ftz vs FA4-style FMA polynomial vs fewer rescales.

Measurements only. The end-to-end polynomial variant is NOT re-run here: it is a measured negative twice over
(`dev/research/ideas/SECOND_crosscut_2026-10-27.md:405` "+3/+6 % slower" in wv8; the vjeux kernel's own
`OKC_EXPPOLY` comment "measured slower: issue-bound"; `problems/attention_decode/NOTES.md:1806` PEXP). What is
still open is the *instruction-throughput floor*: the decode consumer is issue-bound by other instructions, so its
result does not say whether an exp-heavy, MUFU-bound kernel (prefill attention on the long shapes, reported ~60 % of
the MUFU bound in `dev/research/hypotheses_prefill_layer.md:13`) could use the FMA offload.

This microbench keeps the tile loop shaped like the vjeux consumer (8 scores per thread per tile, 7 max ops, one
rescale per tile, `fmaf(s, scale, -d)` before the exp) and measures, per variant:

  * throughput: ns per exp element, and ns per 8-element tile;
  * accuracy: max abs / max rel error against 2**x in float64 over x in [-127, 0] (the judge's exp range).

Variants: identity (floor), ex2.approx.ftz, __expf (log2e multiply not folded), polynomial 100/25/50 % on the FMA
pipe at the same rescale rate, and ex2 with a per-element (rather than per-tile) rescale -- the K-17 question.

Legality: FP32 throughout, epilogue stays FP32, no precision reduction, nothing outside the timed replay, no
cross-call state. The polynomial is reproduced from `h200/vjeux_cmp/vjeux/muse_attention_decode.py` (okc-2026
@3fa2f6b, Apache-2.0) and from FlashAttention's `ex2_emulation`.

usage (repo root, okc_dev):  python3 h200/spec/k-softmax/micro_softmax.py --out h200/results/spec/k-softmax
local smoke (sm_120):        OKC_GPU_MAX_S=300 dev/gpurun .venv-judge/bin/python <this> --quick --out /tmp/ksm
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "h200"))

CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>

// ---- exp flavours --------------------------------------------------------------------------------------------
__device__ __forceinline__ float ex2_ftz(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

// FA4-style 2^x on the FMA pipe: floor, deg-3 minimax on [0,1), exponent added into the bits. Reproduced from
// h200/vjeux_cmp/vjeux/muse_attention_decode.py `ex2_poly` (okc-2026 @3fa2f6b, Apache-2.0); same polynomial as
// FlashAttention's ex2_emulation. rel err ~9e-5.
//
// k-softmax fix: the published clamp is -127.f, and at exactly x = -127 the minimax returns p = 0.9999893 < 1 whose
// biased exponent is 126, so `bits(p) + (j << 23)` with j = -127 borrows into the sign bit and yields NaN
// (0xFFFFFF4C). Masked scores sit far below the row max, so that edge is reachable in a real kernel. Clamping at
// -126.f keeps the same instruction count and can never underflow: at x = -126 the result is 0.9999893 * 2^-126
// (a finite denormal ~1.2e-38), and everything below is floored to that value instead of NaN.
__device__ __forceinline__ float ex2_poly(float x) {
  x = fmaxf(x, -126.f);
  const float j = floorf(x);
  const float f = x - j;
  float p = fmaf(f, 0.0790209f, 0.2249424f);
  p = fmaf(f, p, 0.6960656f);
  p = fmaf(f, p, 0.9999893f);
  return __int_as_float(__float_as_int(p) + ((int)j << 23));
}

// VAR: 0 identity (floor) | 1 ex2 | 2 __expf | 3 poly 100% | 4 poly 25% | 5 poly 50% | 6 ex2, per-element rescale
template <int VAR>
__device__ __forceinline__ float exp_one(float x, int i) {
  if (VAR == 0) return x;
  if (VAR == 1 || VAR == 2 || VAR == 6) return ex2_ftz(x);
  if (VAR == 3) return ex2_poly(x);
  if (VAR == 4) return (i == 0) ? ex2_poly(x) : ex2_ftz(x);          // 1 of every 4
  return (i == 0 || i == 1) ? ex2_poly(x) : ex2_ftz(x);              // 2 of every 4
}

// One tile = 8 scores per thread, exactly the shape of the vjeux consumer's PV softmax: 7 fmax for the tile max,
// one rescale of the running max per tile, `fmaf(s, ssc, -d)` before the exponential.
template <int VAR>
__global__ void __launch_bounds__(256) tile_kernel(int iters, float ssc, float* __restrict__ sink) {
  const int tid = threadIdx.x;
  float acc[8], sv[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    acc[i] = 0.f;
    sv[i] = -0.125f - 0.0137f * (float)((tid + 3 * i) & 31);   // per-thread score seed (in [-0.55, -0.125])
  }
  float m = -1e30f;
  for (int t = 0; t < iters; ++t) {
    float s[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) s[i] = fmaf(sv[i], ssc, -(float)t);   // scores: independent of acc, no RAW chain
    if (VAR == 6) {
      // per-element rescale: 8 fmax + 8 extra ex2 per tile (the naive schedule K-17 asks about)
      float mm = m, al[8], pv[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        mm = fmaxf(mm, s[i]);
        al[i] = ex2_ftz(m - mm);
        pv[i] = ex2_ftz(fmaf(s[i], 1.f, -mm)) * al[i];
      }
      m = mm;
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[i] = fmaf(acc[i], al[i], pv[i]);
    } else {
      float mx = s[0];
#pragma unroll
      for (int i = 1; i < 8; ++i) mx = fmaxf(mx, s[i]);
      const float mn = fmaxf(m, mx);
      const float al = (VAR == 2) ? __expf(m - mn) : ex2_ftz(m - mn);
      m = mn;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float x = (VAR == 2) ? __expf(s[i] - mn)
                                   : exp_one<VAR>(fmaf(s[i], 1.f, -mn), i);
        acc[i] = fmaf(acc[i], al, x);   // the real softmax recurrence: rescale the running sum, add the weight
      }
    }
  }
  float sum = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) sum += acc[i];
  if (threadIdx.x == 0 && blockIdx.x == 0 && sum == 1234.5678f) sink[0] = sum;   // never true
}

void run_tile(int64_t variant, int64_t grid, int64_t iters, double ssc, torch::Tensor sink) {
  auto st = at::cuda::getCurrentCUDAStream();
  float* p = sink.data_ptr<float>();
  switch (variant) {
    case 0: tile_kernel<0><<<(int)grid, 256, 0, st>>>((int)iters, (float)ssc, p); break;
    case 1: tile_kernel<1><<<(int)grid, 256, 0, st>>>((int)iters, (float)ssc, p); break;
    case 2: tile_kernel<2><<<(int)grid, 256, 0, st>>>((int)iters, (float)ssc, p); break;
    case 3: tile_kernel<3><<<(int)grid, 256, 0, st>>>((int)iters, (float)ssc, p); break;
    case 4: tile_kernel<4><<<(int)grid, 256, 0, st>>>((int)iters, (float)ssc, p); break;
    case 5: tile_kernel<5><<<(int)grid, 256, 0, st>>>((int)iters, (float)ssc, p); break;
    default: tile_kernel<6><<<(int)grid, 256, 0, st>>>((int)iters, (float)ssc, p); break;
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ---- accuracy: the same exp_one on a dense sweep ---------------------------------------------------------------
template <int VAR>
__global__ void eval_kernel(const float* __restrict__ x, float* __restrict__ y, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = exp_one<VAR>(x[i], 1);
}

void eval_variant(int64_t variant, torch::Tensor x, torch::Tensor y) {
  auto st = at::cuda::getCurrentCUDAStream();
  const int n = (int)x.numel();
  const int b = 256, g = (n + b - 1) / b;
  const float* xp = x.data_ptr<float>();
  float* yp = y.data_ptr<float>();
  switch (variant) {
    case 1: eval_kernel<1><<<g, b, 0, st>>>(xp, yp, n); break;
    case 2: eval_kernel<2><<<g, b, 0, st>>>(xp, yp, n); break;
    case 3: eval_kernel<3><<<g, b, 0, st>>>(xp, yp, n); break;
    case 4: eval_kernel<4><<<g, b, 0, st>>>(xp, yp, n); break;
    case 5: eval_kernel<5><<<g, b, 0, st>>>(xp, yp, n); break;
    case 6: eval_kernel<6><<<g, b, 0, st>>>(xp, yp, n); break;
    default: break;
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
"""

CPP_SRC = ("void run_tile(int64_t variant, int64_t grid, int64_t iters, double ssc, torch::Tensor sink);\n"
           "void eval_variant(int64_t variant, torch::Tensor x, torch::Tensor y);\n")

VARIANTS = [
    (0, "identity (no exp)", "floor: max ops + FMA only"),
    (1, "ex2.approx.ftz", "1 MUFU per element, the current vjeux path"),
    (2, "__expf", "ex2 with the log2(e) multiply not folded into the FMA"),
    (3, "poly 100% (FMA pipe)", "9 FMA/ALU ops per element, no MUFU"),
    (4, "poly 25% + ex2 75%", "1 of every 4 elements offloaded"),
    (5, "poly 50% + ex2 50%", "2 of every 4 elements offloaded"),
    (6, "ex2 + per-element rescale", "K-17: 8 extra ex2 + 8 extra fmax per tile"),
]


def build(verbose=False):
    import torch
    from torch.utils.cpp_extension import load_inline
    major, minor = torch.cuda.get_device_capability()
    arch = f"{major}{minor}" + ("a" if major >= 9 else "")
    return load_inline(
        name=f"okc_spec_softmax_{arch}",
        cpp_sources=CPP_SRC,
        cuda_sources=CUDA_SRC,
        functions=["run_tile", "eval_variant"],
        extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}", "--expt-relaxed-constexpr"],
        verbose=verbose,
    )


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(REPO / "h200/results/spec/k-softmax"))
    ap.add_argument("--reps", type=int, default=40)
    ap.add_argument("--iters", type=int, default=256)
    ap.add_argument("--ctas-per-sm", type=int, default=4)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--budget-s", type=float, default=420.0)
    args = ap.parse_args(argv)

    import torch
    import replica_core as rc

    t0 = time.time()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ext = build()
    props = torch.cuda.get_device_properties(0)
    sms = props.multi_processor_count
    grid = sms * args.ctas_per_sm
    iters = 64 if args.quick else args.iters
    reps = 12 if args.quick else args.reps
    elems = grid * 256 * iters * 8
    print(f"[k-softmax] gpu={torch.cuda.get_device_name(0)} sms={sms} grid={grid} iters={iters} "
          f"elements/launch={elems / 1e6:.1f}M", flush=True)

    sink = torch.zeros(4, dtype=torch.float32, device="cuda")
    timer = rc.Timer(flush_mb=256, gate_us=300.0)
    # no flush inside the timed region beyond Timer's first call: the kernel reads nothing from DRAM, so a 256 MB
    # flush would only add 70 us of unrelated time. Time one graph replay per sample with the gate only.
    # Variants are replayed INTERLEAVED (order reversed on odd reps) and variant 1 is captured a second time as an
    # A/A control, so thermal/clock drift and the graph's position in the loop cannot favour one flavour.
    cases = list(VARIANTS) + [(1, "ex2.approx.ftz (A/A repeat)", "second graph of variant 1: timing noise floor")]
    graphs = {}
    for ci, (vid, _label, _note) in enumerate(cases):
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            ext.run_tile(vid, grid, iters, 4.0, sink)
        g.replay()
        torch.cuda.synchronize()
        graphs[ci] = g
    runs = {ci: [] for ci in range(len(cases))}
    for rep in range(reps):
        if time.time() - t0 > args.budget_s:
            print("[k-softmax] budget reached", flush=True)
            break
        order = range(len(cases)) if rep % 2 == 0 else reversed(range(len(cases)))
        for ci in order:
            runs[ci].append(timer.time_graph(graphs[ci], flush=False))

    rows = []
    for ci, (vid, label, note) in enumerate(cases):
        rr = runs[ci]
        if not rr:
            break
        us = statistics.median(rr) / 1e3
        ns_per_elem = us * 1e3 / elems
        rows.append({"variant": vid, "label": label, "note": note, "aa": ci == len(cases) - 1, "us": round(us, 3),
                     "ps_per_element": round(ns_per_elem * 1e3, 2), "ns_per_kilo_elem": round(ns_per_elem * 1000, 3),
                     "geexp_per_s": round(elems / (us * 1e3), 1),
                     "sd_us": round(statistics.stdev(rr) / 1e3, 4) if len(rr) > 1 else 0.0})
        print(f"  [{ci}] {label:<28} {us:8.3f} us  {ns_per_elem * 1e3:6.2f} ps/elem  "
              f"{elems / (us * 1e3):6.0f} Gexp/s", flush=True)
    del graphs

    # accuracy vs 2**x in float64 over the judge's exp range, plus the mask edges. The clamped polynomial returns a
    # finite denormal <= 2^-126 for every x <= -126; the assertion below is the guard that the NaN is really gone.
    acc_rows = []
    n = 1 << 20
    xs = torch.linspace(-126.9, 0.0, n, dtype=torch.float32, device="cuda")
    ref = torch.pow(torch.tensor(2.0, dtype=torch.float64), xs.double())
    edges = torch.tensor([-126.0, -126.5, -127.0, -130.0, -200.0, float("-inf")], dtype=torch.float32, device="cuda")
    for vid, label, _ in VARIANTS:
        if vid == 0:
            continue
        y = torch.empty_like(xs)
        ext.eval_variant(vid, xs, y)
        ye = torch.empty_like(edges)
        ext.eval_variant(vid, edges, ye)
        torch.cuda.synchronize()
        d = (y.double() - ref).abs()
        keep = xs > -30.0      # the judge sums in FP32: anything below 2^-30 of the row max is far under 1 ulp
        rel = (d / ref)[keep]
        nan = bool(torch.isnan(ye).any())
        assert not nan, f"variant {vid}: NaN at the mask edge {edges.tolist()} -> {ye.tolist()}"
        assert bool((ye >= 0).all()), f"variant {vid}: negative exp2 at the mask edge"
        assert float(ye.max()) <= 2.0 ** -125, f"variant {vid}: mask edge not floored"
        acc_rows.append({"variant": vid, "label": label, "max_abs_err": float(d.max()),
                         "max_rel_err": float(rel.max()),
                         "max_rel_err_x_gt_-30": float(rel.max()),
                         "edge_x": [float(v) for v in edges.tolist()],
                         "edge_y": [float(v) for v in ye.tolist()],
                         "edge_any_nan": nan, "edge_max": float(ye.max())})
        print(f"  [{vid}] {label:<28} max abs {float(d.max()):.3e}  max rel {float(rel.max()):.3e}  "
              f"x<=-126 -> {float(ye.max()):.3e} (no NaN)", flush=True)

    base = next((r for r in rows if r["variant"] == 0), None)
    for r in rows:
        if base and base["ps_per_element"]:
            r["vs_identity"] = round(r["ps_per_element"] / base["ps_per_element"], 3)
    aa = next((r for r in rows if r.get("aa")), None)
    ex2 = next((r for r in rows if r["variant"] == 1), None)
    doc = {"experiment": "k-softmax",
           "what": "exp2 flavours in a vjeux-shaped 8-score tile loop: throughput + accuracy on H200",
           "gpu": {"name": props.name, "cc": list(torch.cuda.get_device_capability()), "sms": sms,
                   "torch": torch.__version__},
           "shape": {"grid": grid, "block": 256, "iters": iters, "elements_per_launch": elems,
                     "reps": reps, "note": "no L2 flush inside the timed region (no DRAM traffic); gate only"},
           "rows": rows, "accuracy": acc_rows, "quick": bool(args.quick),
           "aa": {"us": aa["us"], "ratio_vs_ex2": round(aa["us"] / ex2["us"], 4)} if (aa and ex2) else None,
           "total_s": round(time.time() - t0, 1)}
    (out / "softmax.json").write_text(json.dumps(doc, indent=1))
    (out / "softmax.md").write_text(md(doc))
    print(f"[k-softmax] wrote {out}/softmax.json/.md in {doc['total_s']:.0f}s", flush=True)
    return 0


def md(doc: dict) -> str:
    g, s = doc["gpu"], doc["shape"]
    L = ["# K-01 (narrowed) / K-17 - exp throughput in a vjeux-shaped tile loop", "",
         f"{g['name']} ({g['sms']} SMs, cc {g['cc']}, torch {g['torch']}) · grid {s['grid']}x256, "
         f"{s['iters']} tiles/thread, {s['elements_per_launch'] / 1e6:.1f}M exp elements per launch · "
         f"{s['reps']} replays, median · FP32 · no DRAM traffic (gate only, no flush)"
         + (" · **QUICK**" if doc["quick"] else ""), "",
         "| variant | what | us/launch | ps/element | ns per 1000 elements | Gexp/s | vs identity | sd us |",
         "|---|---|---|---|---|---|---|---|"]
    for r in doc["rows"]:
        L.append(f"| {r['variant']} {r['label']} | {r['note']} | {r['us']:.3f} | {r['ps_per_element']:.2f} | "
                 f"{r['ns_per_kilo_elem']:.3f} | {r['geexp_per_s']:.2f} | {r.get('vs_identity', '-')} | "
                 f"{r.get('sd_us', '-')} |")
    L.append("")
    if doc.get("aa"):
        L.append(f"`7` is the A/A control: variant 1 captured a second time and replayed in the same interleaved "
                 f"loop (order reversed on odd reps). Its ratio to variant 1 is **{doc['aa']['ratio_vs_ex2']:.4f}**; "
                 f"only a difference clearly outside that is real.")
        L.append("")
    L.append("## Accuracy vs 2**x in float64 (x in [-126.9, 0], 1M points) plus the mask edges")
    L.append("")
    L.append("| variant | max abs err | max rel err, x in (-30, 0] | max over x in {-126, -126.5, -127, -130, -200, -inf} | NaN |")
    L.append("|---|---|---|---|---|")
    for r in doc["accuracy"]:
        L.append(f"| {r['variant']} {r['label']} | {r['max_abs_err']:.3e} | {r['max_rel_err_x_gt_-30']:.3e} | "
                 f"{r['edge_max']:.3e} | {'**YES**' if r['edge_any_nan'] else 'no'} |")
    L.append("")
    L.append("The published polynomial clamps at -127 and returns NaN at exactly x = -127 (p = 0.9999893 < 1 gives "
             "biased exponent 126, and `bits(p) + (-127 << 23)` borrows into the sign bit). The lab clamps at -126: "
             "same instruction count, and every x <= -126 returns the finite floor 1.175e-38 (the assertions above "
             "fail the run if any edge is NaN or negative).")
    L.append("")
    L.append("Reading: a variant only helps a MUFU-bound consumer if its ns/element is within a few % of `ex2` "
             "(the polynomial is ~9 ALU ops, so it competes for issue slots). `poly 25/50%` bounds the gain of the "
             "FA4-style offload at the given issue mix; `ex2 + per-element rescale` bounds what K-17 can win.")
    L.append("")
    L.append(f"Total {doc['total_s']:.0f}s.")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    sys.exit(main())
